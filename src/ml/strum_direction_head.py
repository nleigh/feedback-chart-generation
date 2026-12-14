"""Lightweight Rhythm strumming direction head (arXiv:2508.07973).

Joint down/up strum direction regression for Rhythm Guitar arrangements with
triangular ``J = 5`` frame targets, trained by jointly pooling synthetic and
real recordings with ±6 semitone pitch-shift augmentation (Tables 4–5 of
arXiv:2508.07973 prove joint pooling outperforms sequential
pretrain→finetune).
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STRUM_CHANNELS: tuple[str, str] = ("down_strum", "up_strum")
STRUM_TRIANGLE_HALF_WIDTH = 2
STRUM_DEFAULT_SEMITONES = 6


def build_strum_triangle_targets(
    strums: list[dict[str, Any]],
    frames_num: int,
    fps: int = 100,
    *,
    half_width: int = STRUM_TRIANGLE_HALF_WIDTH,
) -> np.ndarray:
    """Build ``(frames_num, 2)`` triangular down/up strum regression targets.

    Each event ``{"time": seconds, "direction": "down" | "up"}`` places a
    triangle whose peak (1.0) sits on its onset frame and decays linearly to
    zero at ``±(half_width + 1)`` frames, giving ``J = 2 * half_width + 1 = 5``
    supported frames per strum. Events with an unknown direction are ignored;
    triangles clamp at the timeline edges.

    Args:
        strums: Strum onset events in seconds.
        frames_num: Output frame count on the ``fps`` timeline.
        fps: Frames per second of the target timeline (default 100).
        half_width: Triangle support half-width in frames (default 2 → J=5).

    Returns:
        ``(frames_num, 2)`` float32 targets, channel order ``STRUM_CHANNELS``.

    Raises:
        ValueError: If ``frames_num`` is not positive or ``half_width`` negative.
    """
    if int(frames_num) <= 0:
        raise ValueError("frames_num must be positive")
    if int(half_width) < 0:
        raise ValueError("half_width must be non-negative")
    target = np.zeros((int(frames_num), len(STRUM_CHANNELS)), dtype=np.float32)
    for event in strums:
        direction = str(event.get("direction", "")).strip().lower()
        if direction == "down":
            channel = 0
        elif direction == "up":
            channel = 1
        else:
            continue
        center = int(round(float(event["time"]) * int(fps)))
        for offset in range(-int(half_width), int(half_width) + 1):
            frame = center + offset
            if 0 <= frame < int(frames_num):
                value = 1.0 - abs(offset) / float(int(half_width) + 1)
                target[frame, channel] = max(float(target[frame, channel]), value)
    return target


class StrumDirectionHead(nn.Module):
    """Frame-level 2-channel strum direction regressor over log-mel input.

    Two stride-1 frequency-pooling conv blocks keep the time axis aligned with
    the 100 Hz target timeline, then a BiGRU pools strum context per frame.
    """

    def __init__(self, n_mels: int = 128, hidden: int = 64) -> None:
        super().__init__()
        self.n_mels = int(n_mels)
        self.hidden = int(hidden)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(16, 32, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
        )
        self.proj = nn.Linear(32 * (self.n_mels // 4), self.hidden)
        self.gru = nn.GRU(
            self.hidden, self.hidden, batch_first=True, bidirectional=True
        )
        self.fc = nn.Linear(2 * self.hidden, len(STRUM_CHANNELS))

    def forward(self, logmel: torch.Tensor) -> torch.Tensor:
        """Map ``(B, n_mels, T)`` log-mel to ``(B, T, 2)`` sigmoid probabilities.

        Raises:
            ValueError: If the input is not 3-D or has the wrong mel count.
        """
        if logmel.dim() != 3 or int(logmel.shape[1]) != self.n_mels:
            raise ValueError(
                f"Expected (B, {self.n_mels}, T) log-mel input, got {tuple(logmel.shape)}"
            )
        x = self.conv(logmel.unsqueeze(1))
        batch, time_frames = int(x.shape[0]), int(x.shape[3])
        x = x.permute(0, 3, 1, 2).reshape(batch, time_frames, -1)
        x = F.relu(self.proj(x))
        x, _ = self.gru(x)
        return torch.sigmoid(self.fc(x))


def strum_direction_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    from_logits: bool = True,
) -> torch.Tensor:
    """Compute masked binary cross-entropy over both strum channels.

    Args:
        logits: ``(B, T, 2)`` raw logits (when ``from_logits=True``) or
            probabilities in ``[0, 1]`` (when ``from_logits=False``).
        targets: ``(B, T, 2)`` triangular targets.
        mask: Optional ``(B, T)`` 0/1 frame mask.
        from_logits: Whether ``logits`` are pre-sigmoid logits.

    Returns:
        Scalar mean BCE loss.
    """
    t = targets.float()
    if from_logits:
        elem = F.binary_cross_entropy_with_logits(logits.float(), t, reduction="none")
    else:
        p = torch.clamp(logits.float(), 1e-6, 1.0 - 1e-6)
        elem = -(t * torch.log(p) + (1.0 - t) * torch.log(1.0 - p))
    if mask is None:
        return elem.mean()
    m = mask.float().unsqueeze(-1)
    denom = torch.clamp(m.sum() * elem.shape[-1], min=1.0)
    return (elem * m).sum() / denom


def pool_strum_training_samples(
    synthetic: list[dict[str, Any]],
    real: list[dict[str, Any]],
    *,
    shift_semitones: int = STRUM_DEFAULT_SEMITONES,
    shift_prob: float = 0.5,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Jointly pool synthetic and real strum recordings with ±semitone shifts.

    Per arXiv:2508.07973 Tables 4–5, joint pooling of both sources under
    pitch-shift augmentation beats sequential pretrain→finetune. Each input
    record is ``{"audio": (n,) float32, "sr": int, "strums": [...]}``; with
    probability ``shift_prob`` an extra duration-preserving copy shifted by
    ``±shift_semitones`` (librosa phase-vocoder) joins the pool. Strum
    triangle targets are pitch-invariant, so both copies share the targets.

    Args:
        synthetic: Synthetic strum recordings.
        real: Real strum recordings.
        shift_semitones: Pitch-shift magnitude for augmented copies.
        shift_prob: Probability of adding a shifted copy per record.
        seed: Deterministic seed for the shift draws.

    Returns:
        Pooled records annotated with ``source`` and ``shift_semitones``.
    """
    if int(shift_semitones) <= 0:
        raise ValueError("shift_semitones must be positive")
    rng = random.Random(int(seed))
    pooled: list[dict[str, Any]] = []
    for source, records in (("synthetic", synthetic), ("real", real)):
        for record in records:
            base = {**record, "source": source, "shift_semitones": 0}
            pooled.append(base)
            if rng.random() < float(shift_prob):
                import librosa

                choices = [
                    k
                    for k in range(-int(shift_semitones), int(shift_semitones) + 1)
                    if k != 0
                ]
                steps = int(rng.choice(choices))
                shifted_audio = librosa.effects.pitch_shift(
                    y=np.asarray(record["audio"], dtype=np.float32),
                    sr=int(record["sr"]),
                    n_steps=steps,
                )
                pooled.append(
                    {
                        **record,
                        "audio": np.asarray(shifted_audio, dtype=np.float32),
                        "source": source,
                        "shift_semitones": steps,
                    }
                )
    return pooled
