"""Temporal Conv1D-BiGRU multi-label guitar technique head (TART v2, arXiv:2609.11904).

The head consumes the ``(T_max, 92)`` per-note frame sequences produced by
:func:`src.ml.tab_note_acoustics.extract_note_temporal_sequence` and emits
independent sigmoid probabilities for every class in ``TECHNIQUE_CLASSES_V2`` so
compound articulations (``bend + vibrato``, ``palm_mute + hammer_on``) can
co-activate, which the single-label softmax of the paper cannot represent.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.config import resolve_models_dir
from src.ml.neural_guitar_heads import TECHNIQUE_CLASSES_V2
from src.ml.tab_note_acoustics import (
    TEMPORAL_FRAME_DIM,
    TEMPORAL_STATIC_DIM,
)

logger = logging.getLogger(__name__)

TEMPORAL_TECHNIQUE_HEAD_VERSION = "temporal-conv1d-bigrus-multilabel-v1"
TEMPORAL_POS_WEIGHT_CAP = 12.0
MUSCRIPTOR_LATENT_DIM = 1024
MUSCRIPTOR_LATENT_PROJ_DIM = 256
DEFAULT_TEMPORAL_TECHNIQUE_HEAD_PATH = (
    resolve_models_dir() / "tart-finetuned" / "technique_head.pt"
)
_TEMPORAL_SUFFIXES = {".pt", ".safetensors"}


def temporal_checkpoint_count_parameters(head: torch.nn.Module) -> int:
    """Return the trainable parameter count of a temporal technique head."""
    return int(sum(p.numel() for p in head.parameters()))


def select_muscriptor_latent_window(
    onset_sec: float,
    offset_sec: float,
    *,
    frame_rate: int = 100,
    pre_pad_sec: float = 0.05,
    post_pad_sec: float = 0.05,
    n_frames: int | None = None,
) -> tuple[int, int]:
    """Map a note span to 100 Hz Layer-19 frame indices ``[onset-pad, offset+pad]``.

    Args:
        onset_sec: Note onset in seconds.
        offset_sec: Note offset (end) in seconds.
        frame_rate: Layer-19 timeline rate in Hz (default 100).
        pre_pad_sec: Context added before the onset (default 0.05 s).
        post_pad_sec: Context added after the offset (default 0.05 s).
        n_frames: Total available frames; clamps the end index when given.

    Returns:
        Half-open ``(start, end)`` frame index pair with ``start >= 0`` and
        ``end >= start`` (an empty window is reported as ``(0, 0)``).
    """
    start = int(np.floor((float(onset_sec) - float(pre_pad_sec)) * int(frame_rate)))
    end = int(np.ceil((float(offset_sec) + float(post_pad_sec)) * int(frame_rate)))
    start = max(0, start)
    if n_frames is not None:
        end = min(int(n_frames), end)
    end = max(start, end)
    if end == start:
        return 0, 0
    return start, end


class TemporalGuitarTechniqueHead(nn.Module):
    """Conv1D-BiGRU multi-label technique classifier over per-note frame windows.

    Architecture (TART v2 Table 2 scaled to multi-label output):
    ``Conv1d(92→64) + masked BatchNorm + GELU`` → ``Conv1d(64→128) + masked
    BatchNorm + GELU`` → packed bidirectional ``GRU(128→64)`` → masked attention
    pooling concatenated with the static pitch/interval context →
    ``Linear(·→128) + GELU + Dropout(0.2) + Linear(128→n_classes)``.

    Padding never leaks: BatchNorm statistics are computed over active frames
    only, padded timesteps are zeroed before packing, the GRU runs on a packed
    sequence, and attention pooling masks padded positions.
    """

    def __init__(
        self,
        *,
        n_classes: int = len(TECHNIQUE_CLASSES_V2),
        frame_dim: int = TEMPORAL_FRAME_DIM,
        static_dim: int = TEMPORAL_STATIC_DIM,
        conv_widths: tuple[int, int] = (64, 128),
        gru_hidden: int = 64,
        dropout: float = 0.2,
        latent_dim: int | None = None,
        latent_proj_dim: int = MUSCRIPTOR_LATENT_PROJ_DIM,
        thresholds: dict[str, float] | None = None,
        classes: tuple[str, ...] | list[str] | None = None,
        version: str = TEMPORAL_TECHNIQUE_HEAD_VERSION,
    ) -> None:
        """Build the conv-BiGRU-attention-classifier stack.

        Args:
            n_classes: Multi-label output width.
            frame_dim: Per-note frame feature width (92).
            static_dim: Static conditioning width (4).
            conv_widths: Two Conv1d output widths.
            gru_hidden: Per-direction GRU hidden size.
            dropout: Classifier dropout probability.
            latent_dim: When set, enables the optional frozen MuScriptor
                Layer-19 fusion branch ``muscriptor_latent_proj`` (T-R26-4);
                ``None`` keeps the exact T-R26-3 architecture.
            latent_proj_dim: Layer-19 projection width (256).
            thresholds: Calibrated per-class decision thresholds.
            classes: Class name tuple (defaults to ``TECHNIQUE_CLASSES_V2``).
            version: Checkpoint format version string.
        """
        super().__init__()
        self.n_classes = int(n_classes)
        self.frame_dim = int(frame_dim)
        self.static_dim = int(static_dim)
        self.latent_dim = int(latent_dim) if latent_dim is not None else None
        self.latent_proj_dim = int(latent_proj_dim)
        self.conv1 = nn.Conv1d(self.frame_dim, conv_widths[0], 3, padding=1)
        self.bn1 = nn.BatchNorm1d(conv_widths[0])
        self.conv2 = nn.Conv1d(conv_widths[0], conv_widths[1], 3, padding=1)
        self.bn2 = nn.BatchNorm1d(conv_widths[1])
        self.act = nn.GELU()
        self.gru = nn.GRU(
            conv_widths[1],
            gru_hidden,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Linear(2 * gru_hidden, 1)
        if self.latent_dim is not None:
            self.muscriptor_latent_proj = nn.Linear(
                self.latent_dim, self.latent_proj_dim
            )
            self.latent_attention = nn.Linear(self.latent_proj_dim, 1)
        pooled_dim = 2 * latent_proj_dim if self.latent_dim is not None else 0
        self.classifier = nn.Sequential(
            nn.Linear(2 * gru_hidden + self.static_dim + pooled_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, self.n_classes),
        )
        self.classes: tuple[str, ...] = tuple(
            classes
            if classes is not None
            else (
                TECHNIQUE_CLASSES_V2
                if self.n_classes == len(TECHNIQUE_CLASSES_V2)
                else tuple(f"technique_{i}" for i in range(self.n_classes))
            )
        )
        self.thresholds: dict[str, float] = dict(
            thresholds if thresholds is not None else {c: 0.55 for c in self.classes}
        )
        self.version = version

    def _masked_batchnorm(
        self, x: torch.Tensor, mask: torch.Tensor, layer: nn.BatchNorm1d
    ) -> torch.Tensor:
        """Normalize only active frames of a ``(B, C, T)`` conv map in place."""
        batch, channels, steps = x.shape
        flat = x.transpose(1, 2).reshape(batch * steps, channels)
        active = mask.reshape(batch * steps)
        if bool(active.any()) and not (layer.training and int(active.sum()) < 2):
            normalized = flat.clone()
            normalized[active] = layer(flat[active])
            flat = normalized
        return flat.reshape(batch, steps, channels).transpose(1, 2)

    def _pool_latents(
        self, latents: torch.Tensor, latent_mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Project and mean+attention-pool Layer-19 latent frames per note."""
        if self.latent_dim is None:
            raise ValueError(
                "Head was built without muscriptor latent fusion "
                "(latent_dim=None); rebuild with latent_dim=1024"
            )
        if latents.dim() != 3 or int(latents.shape[-1]) != self.latent_dim:
            raise ValueError(
                f"Expected (B, L, {self.latent_dim}) latents, got {tuple(latents.shape)}"
            )
        batch, length = int(latents.shape[0]), int(latents.shape[1])
        if latent_mask is None:
            latent_mask = torch.ones(
                batch, length, dtype=torch.bool, device=latents.device
            )
        latent_mask = latent_mask.bool()
        projected = self.muscriptor_latent_proj(latents)
        projected = projected * latent_mask.unsqueeze(-1).to(projected.dtype)
        counts = latent_mask.sum(dim=1).clamp(min=1).to(projected.dtype).unsqueeze(-1)
        mean_pooled = projected.sum(dim=1) / counts
        scores = self.latent_attention(projected).squeeze(-1)
        lat_fill = (
            float(torch.finfo(scores.dtype).min) if scores.is_floating_point() else -1e9
        )
        scores = scores.masked_fill(~latent_mask, lat_fill)
        weights = torch.softmax(scores, dim=-1) * latent_mask.to(scores.dtype)
        attention_pooled = (projected * weights.unsqueeze(-1)).sum(dim=1)
        return torch.cat([mean_pooled, attention_pooled], dim=-1)

    def forward(
        self,
        frames: torch.Tensor,
        mask: torch.Tensor,
        static: torch.Tensor,
        latents: torch.Tensor | None = None,
        latent_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score a batch of note windows into independent technique logits.

        Args:
            frames: ``(B, T, 92)`` z-normalized per-note frame sequences.
            mask: ``(B, T)`` boolean mask of active (real-audio) frames.
            static: ``(B, 4)`` static pitch/interval/duration conditioning.
            latents: Optional ``(B, L, 1024)`` frozen MuScriptor Layer-19
                frames pooled over ``[onset - 0.05s, offset + 0.05s]``;
                required when the head was built with ``latent_dim``.
            latent_mask: Optional ``(B, L)`` boolean mask for latent frames
                (defaults to all-active).

        Returns:
            ``(B, n_classes)`` pre-sigmoid technique logits.
        """
        mask = mask.bool()
        frames = frames * mask.unsqueeze(-1).to(frames.dtype)
        x = self.conv1(frames.transpose(1, 2))
        x = self.act(self._masked_batchnorm(x, mask, self.bn1))
        x = x * mask.unsqueeze(1).to(x.dtype)
        x = self.conv2(x)
        x = self.act(self._masked_batchnorm(x, mask, self.bn2))
        x = x.transpose(1, 2)
        x = x * mask.unsqueeze(-1).to(x.dtype)
        lengths = mask.sum(dim=1).clamp(min=1).to(torch.long)
        packed = pack_padded_sequence(
            x, lengths.cpu(), enforce_sorted=False, batch_first=True
        )
        recurrent, _ = self.gru(packed)
        outputs, _ = pad_packed_sequence(
            recurrent, batch_first=True, total_length=int(frames.shape[1])
        )
        scores = self.attention(outputs).squeeze(-1)
        fill_val = (
            float(torch.finfo(scores.dtype).min) if scores.is_floating_point() else -1e9
        )
        scores = scores.masked_fill(~mask, fill_val)
        weights = torch.softmax(scores, dim=-1) * mask.to(scores.dtype)
        pooled = (outputs * weights.unsqueeze(-1)).sum(dim=1)
        parts = [pooled, static.to(pooled.dtype)]
        if self.latent_dim is not None:
            if latents is None:
                raise ValueError("Fusion head requires latents for every forward call")
            parts.append(self._pool_latents(latents, latent_mask))
        elif latents is not None:
            raise ValueError("latents supplied to a non-fusion head")
        combined = torch.cat(parts, dim=-1)
        return self.classifier(combined)

    @torch.no_grad()
    def predict_proba(
        self,
        frames: np.ndarray,
        mask: np.ndarray,
        static: np.ndarray,
        latents: np.ndarray | None = None,
        latent_mask: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Return per-technique sigmoid probabilities for one note window."""
        self.eval()
        device = next(self.parameters()).device
        tensors: list[torch.Tensor] = [
            torch.as_tensor(np.asarray(frames), dtype=torch.float32, device=device),
            torch.as_tensor(np.asarray(mask), dtype=torch.bool, device=device),
            torch.as_tensor(np.asarray(static), dtype=torch.float32, device=device),
        ]
        if latents is not None:
            lat_arr = np.asarray(latents)
            tensors.append(torch.as_tensor(lat_arr, dtype=torch.float32, device=device))
            tensors.append(
                torch.as_tensor(
                    np.asarray(latent_mask), dtype=torch.bool, device=device
                )
                if latent_mask is not None
                else torch.ones(
                    tuple(int(d) for d in lat_arr.shape[:-1]),
                    dtype=torch.bool,
                    device=device,
                )
            )
        if tensors[0].dim() == 2:
            tensors = [t.unsqueeze(0) for t in tensors]
        probs = torch.sigmoid(self.forward(*tensors))[0]
        return {name: round(float(probs[i]), 4) for i, name in enumerate(self.classes)}

    def config_dict(self) -> dict[str, Any]:
        """Serialize the architectural contract needed to rebuild the head."""
        return {
            "n_classes": self.n_classes,
            "frame_dim": self.frame_dim,
            "static_dim": self.static_dim,
            "conv_widths": (
                int(self.conv1.out_channels),
                int(self.conv2.out_channels),
            ),
            "gru_hidden": self.gru.hidden_size,
            "latent_dim": self.latent_dim,
            "latent_proj_dim": self.latent_proj_dim,
            "version": self.version,
        }


def _threshold_from_probs(
    probs: np.ndarray, targets: np.ndarray
) -> tuple[float, float]:
    """Sweep decision thresholds for one class and return (best_f1, threshold)."""
    best_f1 = -1.0
    best_th = 0.55
    for th in np.linspace(0.45, 0.80, 15):
        preds = probs >= th
        tp = float(np.sum((preds == 1) & (targets >= 0.5)))
        fp = float(np.sum((preds == 1) & (targets < 0.5)))
        fn = float(np.sum((preds == 0) & (targets >= 0.5)))
        prec = tp / max(1.0, tp + fp)
        rec = tp / max(1.0, tp + fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return max(0.0, best_f1), round(max(0.50, best_th), 4)


def fit_temporal_technique_head(
    frames: np.ndarray,
    masks: np.ndarray,
    statics: np.ndarray,
    labels: np.ndarray,
    *,
    epochs: int = 150,
    batch_size: int = 32,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    seed: int = 2026,
    pos_weight_cap: float = TEMPORAL_POS_WEIGHT_CAP,
    validation: (tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None) = None,
    latents: np.ndarray | None = None,
    latent_masks: np.ndarray | None = None,
    source_kind: str = "isolated_guitar",
) -> tuple[TemporalGuitarTechniqueHead, dict[str, Any]]:
    """Train with class-balanced BCE and omit unknown (NaN) labels from scoring.

    Args:
        frames: ``(N, T, 92)`` float sequence tensors (T may be < 128).
        masks: ``(N, T)`` boolean active-frame masks.
        statics: ``(N, 4)`` static conditioning vectors.
        labels: ``(N, n_classes)`` multi-label 0/1 targets.
        epochs: Full-batch-shuffled training epochs.
        batch_size: Mini-batch size.
        lr: Adam learning rate.
        weight_decay: Adam weight decay.
        seed: Deterministic seed for shuffling and initialization.
        pos_weight_cap: Upper bound for per-class ``pos_weight`` (capped at 12).
        validation: Optional ``(frames, masks, statics, labels)`` used to calibrate
            per-class decision thresholds; training data is used when omitted.
            A six-tuple may append ``(latents, latent_masks)`` for fusion runs;
            zero-filled latents are used for calibration when omitted.
        latents: Optional ``(N, L, 1024)`` frozen MuScriptor Layer-19 frames
            enabling the fusion branch; required when ``latent_dim`` is set.
        latent_masks: Optional ``(N, L)`` boolean masks for ``latents``.
        source_kind: Training provenance; full-mix rhythm-game sources are
            rejected per the ``2610.14955`` negative-transfer guardrail.

    Returns:
        ``(head, metrics)`` with the evaluated head and a training summary whose
        ``class_metrics`` carry per-class F1 and calibrated thresholds.

    Raises:
        ValueError: On shape mismatches, missing fusion latents, or a rejected
            full-mix ``source_kind``.
    """
    from src.ml.muscriptor_transcriber import assert_isolated_training_source

    assert_isolated_training_source(source_kind)
    if not 0.0 < float(pos_weight_cap) <= 12.0:
        raise ValueError("pos_weight_cap must be in (0, 12]")
    seq = torch.as_tensor(np.asarray(frames), dtype=torch.float32)
    msk = torch.as_tensor(np.asarray(masks), dtype=torch.bool)
    stat = torch.as_tensor(np.asarray(statics), dtype=torch.float32)
    targ = torch.as_tensor(np.asarray(labels), dtype=torch.float32)
    if seq.ndim != 3 or seq.shape[0] == 0:
        raise ValueError("Expected a non-empty (N, T, F) frame batch")
    if msk.shape != seq.shape[:2] or stat.shape[0] != seq.shape[0]:
        raise ValueError("Mask/static shapes disagree with the frame batch")
    if targ.shape != (seq.shape[0], len(TECHNIQUE_CLASSES_V2)):
        raise ValueError("Labels must cover every technique class")

    lat = (
        torch.as_tensor(np.asarray(latents), dtype=torch.float32)
        if latents is not None
        else None
    )
    lat_msk = (
        torch.as_tensor(np.asarray(latent_masks), dtype=torch.bool)
        if latent_masks is not None
        else None
    )
    if lat is not None:
        if lat.ndim != 3 or lat.shape[0] != seq.shape[0]:
            raise ValueError("Latents must be an (N, L, D) batch matching frames")
        if lat_msk is not None and lat_msk.shape != lat.shape[:2]:
            raise ValueError("Latent masks disagree with the latent batch")

    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    latent_dim = int(lat.shape[-1]) if lat is not None else None
    head = TemporalGuitarTechniqueHead(
        n_classes=targ.shape[1], latent_dim=latent_dim
    ).to(dtype=torch.float32)
    known = ~torch.isnan(targ)
    if (
        not known.any(dim=1).all()
        or not ((targ[known] == 0) | (targ[known] == 1)).all()
    ):
        raise ValueError("Each training row needs verified binary technique labels")
    targ = targ.nan_to_num()
    pos = targ.sum(dim=0).clamp(min=1.0)
    neg = (known.float() - targ).sum(dim=0).clamp(min=1.0)
    pos_weight = torch.clamp(torch.sqrt(neg / pos), 1.0, float(pos_weight_cap))
    fully_labeled = bool(known.all())
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight, reduction="mean" if fully_labeled else "none"
    )
    optimizer = torch.optim.Adam(
        head.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )

    n_samples = int(seq.shape[0])
    head.train()
    for _ in range(int(epochs)):
        order = rng.permutation(n_samples)
        for start in range(0, n_samples, int(batch_size)):
            idx = torch.as_tensor(order[start : start + int(batch_size)])
            optimizer.zero_grad()
            logits = head(
                seq[idx],
                msk[idx],
                stat[idx],
                lat[idx] if lat is not None else None,
                lat_msk[idx] if lat_msk is not None else None,
            )
            loss = loss_fn(logits, targ[idx])
            if not fully_labeled:
                loss = loss[known[idx]].mean()
            loss.backward()
            optimizer.step()

    eval_pack: tuple[Any, ...] = validation or (
        (frames, masks, statics, labels, latents, latent_masks)
        if latents is not None
        else (frames, masks, statics, labels)
    )
    eval_frames, eval_masks, eval_statics, eval_labels = eval_pack[:4]
    eval_lat: np.ndarray | None = None
    eval_lat_msk: np.ndarray | None = None
    if lat is not None:
        if len(eval_pack) > 4 and eval_pack[4] is not None:
            eval_lat = np.asarray(eval_pack[4], dtype=np.float32)
            eval_lat_msk = (
                np.asarray(eval_pack[5], dtype=bool)
                if len(eval_pack) > 5 and eval_pack[5] is not None
                else None
            )
        else:
            eval_lat = np.zeros(
                (int(eval_labels.shape[0]), int(lat.shape[1]), int(lat.shape[2])),
                dtype=np.float32,
            )
    head.eval()
    with torch.no_grad():
        val_logits = head(
            torch.as_tensor(np.asarray(eval_frames), dtype=torch.float32),
            torch.as_tensor(np.asarray(eval_masks), dtype=torch.bool),
            torch.as_tensor(np.asarray(eval_statics), dtype=torch.float32),
            torch.as_tensor(eval_lat, dtype=torch.float32)
            if eval_lat is not None
            else None,
            torch.as_tensor(eval_lat_msk, dtype=torch.bool)
            if eval_lat_msk is not None
            else None,
        )
    val_probs = torch.sigmoid(val_logits).numpy()
    y_eval = np.asarray(eval_labels, dtype=np.float32)
    if (
        y_eval.shape != val_probs.shape
        or not ((y_eval == 0) | (y_eval == 1) | np.isnan(y_eval)).all()
    ):
        raise ValueError("Expected binary or unknown validation labels")
    thresholds: dict[str, float] = {}
    class_metrics: dict[str, dict[str, Any]] = {}
    for c_i, name in enumerate(head.classes):
        valid = np.isfinite(y_eval[:, c_i])
        f1, th = (
            _threshold_from_probs(val_probs[valid, c_i], y_eval[valid, c_i])
            if valid.any()
            else (0.0, head.thresholds[name])
        )
        thresholds[name] = th
        class_metrics[name] = {
            "f1": round(f1, 4) if valid.any() else None,
            "known": int(valid.sum()),
            "unknown": int((~valid).sum()),
            "threshold": th,
            "positives": int(np.sum(y_eval[:, c_i] >= 0.5)),
        }
    head.thresholds = thresholds
    metrics = {
        "train_notes": n_samples,
        "val_notes": int(y_eval.shape[0]) if validation else 0,
        "parameter_count": temporal_checkpoint_count_parameters(head),
        "class_metrics": class_metrics,
    }
    return head, metrics


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


def save_temporal_technique_head(
    path: Path,
    head: TemporalGuitarTechniqueHead,
    *,
    training_summary: dict[str, Any] | None = None,
) -> Path:
    """Persist the head plus its calibrated thresholds to ``.pt`` or ``.safetensors``.

    Args:
        path: Destination ending in ``.pt`` or ``.safetensors``.
        head: Trained head whose state dict and thresholds are stored.
        training_summary: Optional training metrics recorded in checkpoint metadata.

    Returns:
        The written path.

    Raises:
        ValueError: If the suffix is unsupported.
    """
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix not in _TEMPORAL_SUFFIXES:
        raise ValueError(f"Unsupported temporal technique head suffix: {suffix}")
    metadata = {
        "temporal_head_version": head.version,
        "config": json.dumps(head.config_dict(), allow_nan=False),
        "classes": json.dumps(list(head.classes), allow_nan=False),
        "thresholds": json.dumps(
            {k: round(float(v), 4) for k, v in head.thresholds.items()},
            allow_nan=False,
        ),
        "training_summary": json.dumps(
            _sanitize_json(training_summary or {}), allow_nan=False
        ),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    import os
    import tempfile

    fd, tmp_name = tempfile.mkstemp(dir=target.parent, suffix=suffix)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        if suffix == ".safetensors":
            from safetensors.torch import save_file

            save_file(
                {k: v.detach().cpu() for k, v in head.state_dict().items()},
                str(tmp_path),
                metadata=metadata,
            )
        else:
            torch.save(
                {
                    "state_dict": {
                        k: v.detach().cpu() for k, v in head.state_dict().items()
                    },
                    "metadata": metadata,
                },
                tmp_path,
            )
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_temporal_technique_head(path: Path) -> TemporalGuitarTechniqueHead:
    """Load a ``.pt``/``.safetensors`` temporal head with its calibrated thresholds.

    Args:
        path: Checkpoint location written by :func:`save_temporal_technique_head`.

    Returns:
        The evaluation-mode head with thresholds and classes attached.

    Raises:
        ValueError: If the suffix is unsupported or metadata is incomplete.
        OSError: If the checkpoint cannot be read.
    """
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix not in _TEMPORAL_SUFFIXES:
        raise ValueError(f"Unsupported temporal technique head suffix: {suffix}")
    if suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(target))
        metadata: dict[str, Any] = {}
        try:
            from safetensors import safe_open

            with safe_open(str(target), framework="pt") as handle:
                metadata = dict(handle.metadata() or {})
        except Exception:
            metadata = {}
        payload: dict[str, Any] = {"state_dict": state_dict, "metadata": metadata}
    else:
        payload = torch.load(target, map_location="cpu", weights_only=False)
    meta = payload.get("metadata") or {}
    config = json.loads(meta.get("config", "{}"))
    if not config:
        raise ValueError(
            f"Temporal head checkpoint lacks architecture metadata: {target}"
        )
    head = TemporalGuitarTechniqueHead(
        n_classes=int(config.get("n_classes", len(TECHNIQUE_CLASSES_V2))),
        frame_dim=int(config.get("frame_dim", TEMPORAL_FRAME_DIM)),
        static_dim=int(config.get("static_dim", TEMPORAL_STATIC_DIM)),
        gru_hidden=int(config.get("gru_hidden", 64)),
        latent_dim=(
            int(config["latent_dim"]) if config.get("latent_dim") is not None else None
        ),
        latent_proj_dim=int(config.get("latent_proj_dim", MUSCRIPTOR_LATENT_PROJ_DIM)),
        thresholds=json.loads(meta.get("thresholds", "{}")) or None,
        classes=json.loads(meta.get("classes", "null")),
        version=str(meta.get("temporal_head_version", TEMPORAL_TECHNIQUE_HEAD_VERSION)),
    )
    head.load_state_dict(payload["state_dict"])
    head.eval()
    return head


def load_temporal_technique_head_if_available(
    path: Path,
) -> TemporalGuitarTechniqueHead | None:
    """Load a temporal head when present, returning ``None`` for any failure."""
    target = Path(path)
    if not target.is_file():
        return None
    try:
        return load_temporal_technique_head(target)
    except Exception:
        logger.debug("Could not load temporal technique head at %s", target)
        return None
