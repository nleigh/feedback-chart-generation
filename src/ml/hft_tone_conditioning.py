"""SimCLR amp-tone conditioning for the hFT Stage-1 backbone (T-R26-7).

Implements the ``TIT`` tone-and-content contract from Chen et al.
(``arXiv:2504.07406``) for advancing ``src/ml/stage1_hft.py`` on high-gain
rock/metal:

- :func:`normalize_to_dbfs` normalizes input segments to ``-12 dBFS`` peak
  (``2504.07406`` §III).
- :class:`ToneConditionEncoder` maps a ``3-5 s`` audio crop to a ``128-D``
  L2-normalized SimCLR embedding. It trains with
  :func:`supervised_amp_contrastive_loss` so same-amp passages attract across
  different riffs; :func:`validate_amp_rig_coverage` enforces the ``>= 64``
  diverse amp-rig requirement (``<= 4`` presets overfit worse than clean DI).
- :class:`ToneCrossAttention` injects tone embeddings via cross-attention
  strictly into Stage-1 frequency/pitch-axis Transformer blocks. Its output
  projection is zero-initialized so conditioning starts as exact identity and
  Sony ``strict=True`` checkpoint parity is preserved until adapters are
  attached via ``enable_tone_conditioning()``.

Rare articulations with ``< 200`` clean real examples are augmented offline
with controllable Tab→Audio synthesis; the split-isolation contract lives in
:mod:`src.training.synthetic_augmentation_guard` (synthetic audio is
never validation/holdout ground truth).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

TARGET_DBFS = -12.0
MIN_TONE_WINDOW_SEC = 3.0
MAX_TONE_WINDOW_SEC = 5.0
TONE_EMBEDDING_DIM = 128
MIN_AMP_RIGS = 64
DEFAULT_CONTRASTIVE_TEMPERATURE = 0.2


def normalize_to_dbfs(
    waveform: torch.Tensor,
    target_dbfs: float = TARGET_DBFS,
    *,
    min_peak: float = 1e-4,
) -> torch.Tensor:
    """Peak-normalize each waveform row to ``target_dbfs`` (default -12 dBFS).

    Silent or near-silent rows whose peak is below ``min_peak`` (default
    ``1e-4``, i.e. ``-80 dBFS``) are returned unchanged so rest/dither frames
    are never amplified into full-scale hallucinations.
    """
    if waveform.ndim > 2:
        raise ValueError("waveform must be (n,) or (B, n)")
    if waveform.shape[-1] == 0:
        raise ValueError("waveform must not be empty")
    if not math.isfinite(float(target_dbfs)):
        raise ValueError("target_dbfs must be finite")
    scale_target = 10.0 ** (float(target_dbfs) / 20.0)
    peaks = waveform.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(
        peaks >= float(min_peak),
        scale_target / peaks.clamp(min=float(min_peak)),
        torch.ones_like(peaks),
    )
    return waveform * scale


def crop_tone_window(
    waveform: torch.Tensor,
    sample_rate: int,
    *,
    min_sec: float = MIN_TONE_WINDOW_SEC,
    max_sec: float = MAX_TONE_WINDOW_SEC,
    offset_sec: float | None = None,
) -> torch.Tensor:
    """Crop/pad a waveform to the ``3-5 s`` SimCLR tone window.

    Inputs longer than ``max_sec`` are cropped (centered by default, or at
    ``offset_sec``); inputs shorter than ``min_sec`` are zero-padded on the
    right so the encoder always sees a deterministic window length.

    Args:
        waveform: ``(n,)`` or ``(B, n)`` float samples.
        sample_rate: Sample rate in Hz.
        min_sec: Minimum tolerated window in seconds.
        max_sec: Maximum tolerated window in seconds.
        offset_sec: Optional explicit crop offset in seconds for over-long
            inputs; clipped to valid range.

    Returns:
        ``(n_win,)`` or ``(B, n_win)`` float tensor with
        ``n_win = min(max(n, n_min), n_max)`` samples.

    Raises:
        ValueError: If ``sample_rate``/``min_sec`` are not positive or
            ``max_sec < min_sec``.
    """
    if int(sample_rate) <= 0:
        raise ValueError("sample_rate must be positive")
    if float(min_sec) <= 0:
        raise ValueError("min_sec must be positive")
    if float(max_sec) < float(min_sec):
        raise ValueError("max_sec must be >= min_sec")
    n_min = max(1, int(round(float(min_sec) * float(sample_rate))))
    n_max = max(1, int(round(float(max_sec) * float(sample_rate))))
    n = int(waveform.shape[-1])
    if n > n_max:
        if offset_sec is None:
            start = (n - n_max) // 2
        else:
            start = int(round(float(offset_sec) * float(sample_rate)))
        start = max(0, min(start, n - n_max))
        return waveform[..., start : start + n_max]
    if n < n_min:
        pad = torch.zeros(
            (*waveform.shape[:-1], n_min - n),
            dtype=waveform.dtype,
            device=waveform.device,
        )
        return torch.cat([waveform, pad], dim=-1)
    return waveform


def validate_amp_rig_coverage(
    amp_ids: Sequence[Any],
    *,
    min_rigs: int = MIN_AMP_RIGS,
) -> int:
    """Enforce the ``>= 64`` diverse amp-rig SimCLR training requirement.

    Args:
        amp_ids: Per-passage amp rig identifiers (hashable).
        min_rigs: Minimum distinct rigs (default 64 per ``2504.07406``).

    Returns:
        The number of distinct amp rigs found.

    Raises:
        ValueError: If fewer than ``min_rigs`` distinct rigs are present.
    """
    rigs = set(amp_ids)
    if len(rigs) < int(min_rigs):
        raise ValueError(
            f"SimCLR amp-tone training requires at least {int(min_rigs)} diverse "
            f"amp rigs, got {len(rigs)}; <= 4 presets overfit worse than clean DI"
        )
    return len(rigs)


def supervised_amp_contrastive_loss(
    embeddings: torch.Tensor,
    amp_ids: Sequence[Any],
    *,
    temperature: float = DEFAULT_CONTRASTIVE_TEMPERATURE,
) -> torch.Tensor:
    """Supervised contrastive (NT-Xent family) loss attracting same-amp passages.

    For every anchor with at least one same-amp positive and one different-amp
    negative in the batch, the loss averages
    ``-log(exp(s_ip / tau) / sum_a exp(s_ia / tau))`` over its positives, so
    same-amp passages attract across different riffs while different rigs
    repel. Anchors lacking either class are masked out; an all-single-amp
    batch yields a zero loss with gradient connectivity.

    Args:
        embeddings: ``(B, D)`` tone embeddings (L2-normalized internally).
        amp_ids: Per-row amp rig identifiers (hashable).
        temperature: Softmax temperature in ``(0, 1]``.

    Returns:
        Scalar differentiable loss tensor.

    Raises:
        ValueError: If ``temperature`` is not positive or ``amp_ids`` length
            disagrees with the batch size.
    """
    if not (0.0 < float(temperature) <= 1.0):
        raise ValueError("temperature must be in (0, 1]")
    batch = int(embeddings.shape[0])
    if len(amp_ids) != batch:
        raise ValueError("amp_ids length must match the embedding batch size")
    if batch < 2:
        return embeddings.sum() * 0.0
    z = F.normalize(embeddings.float(), dim=-1)
    unique_amps: dict[Any, int] = {}
    labels = torch.tensor(
        [unique_amps.setdefault(a, len(unique_amps)) for a in amp_ids],
        dtype=torch.long,
        device=z.device,
    )
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    eye = torch.eye(batch, dtype=torch.bool, device=z.device)
    pos_mask = same & ~eye
    neg_mask = ~same & ~eye
    valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if not bool(valid.any()):
        return embeddings.sum() * 0.0
    sim = (z @ z.transpose(0, 1)) / float(temperature)
    denominator = torch.logsumexp(
        sim.masked_fill(~(pos_mask | neg_mask), -math.inf), dim=1
    )
    per_positive = denominator.unsqueeze(1) - sim
    pos_counts = pos_mask.sum(dim=1).clamp(min=1).float()
    per_anchor = (per_positive * pos_mask.float()).sum(dim=1) / pos_counts
    return per_anchor[valid].mean()


class ToneConditionEncoder(nn.Module):
    """Map a ``3-5 s`` guitar crop to a ``128-D`` L2-normalized tone embedding.

    Compact log-mel convolutional encoder trained with
    :func:`supervised_amp_contrastive_loss` over ``>= 64`` diverse amp rigs
    (``arXiv:2504.07406``). The embedding captures amp/cab/pedal tone rather
    than riff content, so same-amp passages attract across different riffs.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 128,
        embed_dim: int = TONE_EMBEDDING_DIM,
        n_fft: int = 1024,
        hop_length: int = 256,
    ) -> None:
        """Initialize the mel front-end, conv stack, and projection head.

        Args:
            sample_rate: Expected waveform sample rate in Hz.
            n_mels: Mel bin count for the front-end.
            embed_dim: Output embedding dimension (128 per spec).
            n_fft: Mel front-end FFT size.
            hop_length: Mel front-end hop.

        Raises:
            ValueError: If ``n_mels``, ``embed_dim``, ``n_fft``, or
                ``hop_length`` is not positive.
        """
        super().__init__()
        if min(int(n_mels), int(embed_dim), int(n_fft), int(hop_length)) <= 0:
            raise ValueError(
                "n_mels, embed_dim, n_fft, and hop_length must be positive"
            )
        self.sample_rate = int(sample_rate)
        self.embed_dim = int(embed_dim)
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=int(sample_rate),
            n_fft=int(n_fft),
            win_length=int(n_fft),
            hop_length=int(hop_length),
            pad_mode="constant",
            n_mels=int(n_mels),
            norm="slaney",
        )
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.projection = nn.Linear(128, self.embed_dim)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, n)`` waveforms into ``(B, embed_dim)`` unit embeddings.

        Args:
            waveform: ``(n,)`` or ``(B, n)`` float samples at
                :attr:`sample_rate`.

        Returns:
            ``(B, embed_dim)`` L2-normalized float32 embeddings.

        Raises:
            ValueError: If the input has more than two dimensions or is empty.
        """
        if waveform.ndim > 2:
            raise ValueError("waveform must be (n,) or (B, n)")
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.shape[-1] == 0:
            raise ValueError("waveform must not be empty")
        mel = self.mel_spec(waveform.float())
        feats = torch.log(mel + 1e-8).unsqueeze(1)
        pooled = F.adaptive_avg_pool2d(self.conv(feats), (1, 1)).flatten(1)
        return F.normalize(self.projection(pooled), dim=-1)


class ToneCrossAttention(nn.Module):
    """Zero-initialized cross-attention adapter injecting tone into hidden states.

    Queries come from the Stage-1 frequency/pitch-axis hidden states; keys and
    values are projected from the ``(B, tone_dim)`` SimCLR tone embedding (a
    single conditioning token). The output projection starts at exact zeros,
    so the adapter is identity at initialization and Sony ``strict=True``
    checkpoint parity is preserved until the adapter is trained.

    Args are shaped for the hFT flattened batches: ``x`` is ``(B, N, D)``
    (e.g. ``(B * n_frames, n_bin, hid_dim)`` in the encoder) and ``tone`` is
    ``(B, tone_dim)`` with matching leading batch dimension.
    """

    def __init__(
        self,
        hid_dim: int,
        tone_dim: int = TONE_EMBEDDING_DIM,
        n_heads: int = 4,
        dropout: float = 0.1,
        n_tone_tokens: int = 4,
    ) -> None:
        """Initialize multi-slot projections with a zeroed output projection.

        Projects the ``(B, tone_dim)`` embedding into ``n_tone_tokens`` (default
        4) distinct key/value slots so frequency/pitch queries attend
        selectively with non-zero ``fc_q`` and ``fc_k`` gradients.
        """
        super().__init__()
        if min(int(hid_dim), int(tone_dim), int(n_heads), int(n_tone_tokens)) <= 0:
            raise ValueError(
                "hid_dim, tone_dim, n_heads, and n_tone_tokens must be positive"
            )
        if int(hid_dim) % int(n_heads) != 0:
            raise ValueError("hid_dim must be divisible by n_heads")
        self.hid_dim = int(hid_dim)
        self.tone_dim = int(tone_dim)
        self.n_heads = int(n_heads)
        self.n_tone_tokens = int(n_tone_tokens)
        self.head_dim = self.hid_dim // self.n_heads
        self.fc_q = nn.Linear(self.hid_dim, self.hid_dim)
        self.fc_k = nn.Linear(self.tone_dim, self.n_tone_tokens * self.hid_dim)
        self.fc_v = nn.Linear(self.tone_dim, self.n_tone_tokens * self.hid_dim)
        self.fc_o = nn.Linear(self.hid_dim, self.hid_dim)
        nn.init.zeros_(self.fc_o.weight)
        nn.init.zeros_(self.fc_o.bias)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor, tone: torch.Tensor) -> torch.Tensor:
        """Add tone cross-attention to ``(B, N, D)`` hidden states."""
        if x.ndim != 3 or tone.ndim != 2:
            raise ValueError("x must be (B, N, D) and tone must be (B, tone_dim)")
        if x.shape[0] != tone.shape[0]:
            raise ValueError("x and tone batch dimensions must match")
        if tone.shape[1] != self.tone_dim:
            raise ValueError(
                f"tone dim {tone.shape[1]} does not match adapter tone_dim "
                f"{self.tone_dim}"
            )
        batch = x.shape[0]
        q = self.fc_q(x).view(batch, -1, self.n_heads, self.head_dim).transpose(1, 2)
        k = (
            self.fc_k(tone)
            .view(batch, self.n_tone_tokens, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.fc_v(tone)
            .view(batch, self.n_tone_tokens, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        drop_p = self.dropout.p if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        attn = attn.transpose(1, 2).contiguous().view(batch, -1, self.hid_dim)
        return x + self.dropout(self.fc_o(attn))
