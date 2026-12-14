"""Note-activity-conditioned centered dual-guitar separation with PIT + mixture consistency.

Prototype for research task T-R26-6 (arXiv:2507.01172): when Lead and Rhythm
guitars are both panned near center, azimuth separation falls back to
ambiguous shared stems and unconditional two-guitar splitters suffer
"Guitar-2 collapse". This module provides the score-conditioned separator
contract:

- :class:`ScoreConditionedDualGuitarSeparator` injects projected coarse
  note-activity priors ``(P_lead, P_rhythm)`` of shape ``(2, 88, T)`` into a
  spectral + temporal encoder bottleneck (Hybrid Demucs / Mel-Band RoFormer
  style adapter).
- :func:`pit_l1_mixture_loss` implements the training objective
  ``L = 0.8 * min_pi sum_k ||g_pi(k) - g_k||_1 + 0.2 * ||(g_1 + g_2) - x||_1``
  (Permutation-Invariant Training + L1 mixture consistency), with a
  differentiable torch mirror for trainer integration.
- :func:`project_estimates_onto_mixture` offers the exact mixture-consistency
  residual projection option at inference time.
- :func:`separate_dual_guitar_stem` runs inference with a hard fallback that
  preserves caller-supplied fused stems (AGENTS.md invariant), mirroring
  :func:`src.audio.lead_rhythm_separator.separate_lead_rhythm_guitar_stem`.
- :func:`evaluate_dual_guitar_promotion` gates candidate promotion on all
  three T-R26-6 criteria: SIR/SDR gain without Guitar-2 collapse, zero
  register-cutoff artifacts, and ``p-centre`` onset shift below 5 ms via the
  T-R26-1 ``measure_separator_transient_drift`` audit.

Training on the ``GuitarDuets`` corpus (Zenodo ``12802440``) plus synthetic
dual-stem mixes (:func:`build_synthetic_duet_mix`) follows once the archive
size and local free-space headroom are confirmed by the operator.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import resolve_models_dir

PITCH_BIN_COUNT = 88
BEGIN_NOTE_MIDI = 21
DEFAULT_PRIOR_FPS = 100.0
PIT_WEIGHT = 0.8
MIXTURE_CONSISTENCY_WEIGHT = 0.2
MAX_REPORT_SDR_DB = 120.0
MIN_REPORT_SDR_DB = -120.0
DEFAULT_MAX_P_CENTRE_SHIFT_MS = 5.0

DEFAULT_DUAL_GUITAR_CHECKPOINT = (
    resolve_models_dir() / "tart-finetuned" / "dual_guitar_pit_separator.pt"
)


@dataclass(frozen=True)
class DualGuitarSeparationReport:
    """Diagnostic summary returned by the dual-guitar PIT separator."""

    mode_used: str
    lead_wav: str
    rhythm_wav: str | None
    checkpoint: str | None
    priors_used: bool
    bypass_reason: str
    duration_sec: float
    sample_rate: int
    mixture_rms_db: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report into a JSON-compatible dictionary."""
        return asdict(self)


def _rms_db(arr: np.ndarray) -> float:
    """Return the RMS level of ``arr`` in dB, floored for silence."""
    if arr.size == 0:
        return -120.0
    val = float(np.sqrt(np.mean(np.square(arr.astype(np.float64))) + 1e-12))
    return 20.0 * math.log10(val + 1e-12)


def _to_mono(wav: np.ndarray) -> np.ndarray:
    """Average a 1D or 2D waveform down to one mono channel.

    Args:
        wav: ``(n,)`` or ``(n, channels)``/``(channels, n)`` float samples.

    Returns:
        ``(n,)`` float64 mono samples.

    Raises:
        ValueError: If the array has more than two dimensions.
    """
    arr = np.asarray(wav, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.ndim != 2:
        raise ValueError("Waveform must be one- or two-dimensional")
    axis = 1 if arr.shape[1] <= 4 else 0
    return arr.mean(axis=axis)


def render_note_activity_priors(
    lead_notes: Sequence[dict[str, Any]],
    rhythm_notes: Sequence[dict[str, Any]],
    *,
    duration_sec: float,
    fps: float = DEFAULT_PRIOR_FPS,
    n_bins: int = PITCH_BIN_COUNT,
    begin_note_midi: int = BEGIN_NOTE_MIDI,
    attack_sec: float = 0.005,
) -> np.ndarray:
    """Render coarse ``(2, n_bins, T)`` Lead/Rhythm note-activity priors.

    Deterministic dual-pass contour-tracker contract: each note becomes a
    trapezoid (linear attack/release ramps) in its pitch bin over the frame
    grid ``t_i = (i + 0.5) / fps``. MuScriptor Programs ``29``/``26`` can
    replace this renderer with model-scored priors of the identical shape.

    Args:
        lead_notes: Lead note dicts with ``start``/``t``, ``duration``/``d``,
            and ``pitch``/``midi`` entries.
        rhythm_notes: Rhythm note dicts with the same schema.
        duration_sec: Total prior duration in seconds.
        fps: Prior frame rate in Hz (default 100, matching Stage-1).
        n_bins: Pitch-bin count (default 88, MIDI 21..108).
        begin_note_midi: MIDI number of the first pitch bin.
        attack_sec: Linear attack/release ramp length in seconds.

    Returns:
        ``(2, n_bins, T)`` float32 priors with values in ``[0, 1]``.

    Raises:
        ValueError: If ``duration_sec``, ``fps``, or ``n_bins`` is not
            positive.
    """
    if duration_sec <= 0 or fps <= 0 or n_bins <= 0:
        raise ValueError("duration_sec, fps, and n_bins must be positive")
    n_frames = max(1, int(math.ceil(float(duration_sec) * float(fps))))
    grid = (np.arange(n_frames, dtype=np.float64) + 0.5) / float(fps)
    out = np.zeros((2, int(n_bins), n_frames), dtype=np.float32)
    ramp = max(1e-6, float(attack_sec))
    for channel, notes in enumerate((lead_notes, rhythm_notes)):
        for note in notes:
            start = note.get("start", note.get("t"))
            pitch = note.get("pitch", note.get("midi"))
            if start is None or pitch is None:
                continue
            start_f = float(start)
            duration = float(note.get("duration", note.get("d", 0.0)))
            bin_index = int(pitch) - int(begin_note_midi)
            if not 0 <= bin_index < int(n_bins):
                continue
            attack = np.clip((grid - start_f) / ramp, 0.0, 1.0)
            release = np.clip((start_f + duration - grid) / ramp, 0.0, 1.0)
            activity = np.minimum(attack, release)
            row = out[channel, bin_index]
            np.maximum(row, activity.astype(np.float32), out=row)
    return np.clip(out, 0.0, 1.0)


def align_priors_to_frames(priors: np.ndarray, n_frames: int) -> np.ndarray:
    """Linearly resample the prior time axis onto ``n_frames`` frames.

    Args:
        priors: ``(2, n_bins, T)`` activity priors.
        n_frames: Target frame count (e.g. the STFT frame count).

    Returns:
        ``(2, n_bins, n_frames)`` float32 priors.

    Raises:
        ValueError: If the prior shape is invalid or ``n_frames`` is not
            positive.
    """
    arr = np.asarray(priors, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 2:
        raise ValueError("activity priors must have shape (2, n_bins, T)")
    if int(n_frames) <= 0:
        raise ValueError("n_frames must be positive")
    n_prior = int(arr.shape[2])
    if n_prior <= 0:
        raise ValueError("prior time axis must not be empty")
    if n_prior == int(n_frames):
        return arr.copy()
    src = np.linspace(0.0, 1.0, n_prior)
    tgt = np.linspace(0.0, 1.0, int(n_frames))
    flat = arr.reshape(2 * int(arr.shape[1]), n_prior)
    resampled = np.vstack(
        [np.interp(tgt, src, flat[row]) for row in range(flat.shape[0])]
    )
    return resampled.reshape(2, int(arr.shape[1]), int(n_frames)).astype(np.float32)


def pit_l1_mixture_loss(
    estimates: np.ndarray,
    targets: np.ndarray,
    mixture: np.ndarray,
    *,
    pit_weight: float = PIT_WEIGHT,
    mixture_weight: float = MIXTURE_CONSISTENCY_WEIGHT,
) -> tuple[float, int]:
    """Compute PIT + L1 mixture consistency loss for one centered duet.

    Implements ``L = pit_weight * min_pi sum_k ||g_pi(k) - g_k||_1 +
    mixture_weight * ||(g_1 + g_2) - x||_1`` from arXiv:2507.01172. The
    mixture term is permutation-invariant, so the optimal permutation is
    determined solely by the PIT term; ties resolve to the identity.

    Args:
        estimates: ``(2, n)`` separated source estimates.
        targets: ``(2, n)`` reference source stems (lead, rhythm order).
        mixture: ``(n,)`` centered guitar mixture ``x``.
        pit_weight: Weight of the permutation-invariant L1 term (0.8).
        mixture_weight: Weight of the mixture-consistency L1 term (0.2).

    Returns:
        ``(loss, best_perm)`` where ``best_perm`` is ``0`` for the identity
        permutation and ``1`` for the swap.

    Raises:
        ValueError: If shapes are inconsistent across the three inputs.
    """
    est = np.asarray(estimates, dtype=np.float64)
    tgt = np.asarray(targets, dtype=np.float64)
    mix = np.asarray(mixture, dtype=np.float64)
    if est.ndim != 2 or est.shape[0] != 2:
        raise ValueError("estimates must have shape (2, n)")
    if tgt.shape != est.shape:
        raise ValueError("targets must match the estimates shape (2, n)")
    if mix.ndim != 1 or mix.shape[0] != est.shape[1]:
        raise ValueError("mixture must have shape (n,)")
    pit_terms: list[float] = []
    for perm in itertools.permutations(range(2)):
        reordered = est[list(perm), :]
        pit_terms.append(float(np.abs(reordered - tgt).sum()))
    best_perm = int(np.argmin(pit_terms))
    mixture_residual = float(np.abs(est.sum(axis=0) - mix).sum())
    loss = (
        float(pit_weight) * pit_terms[best_perm]
        + float(mixture_weight) * mixture_residual
    )
    return loss, best_perm


def torch_pit_mixture_loss(
    estimates: torch.Tensor,
    targets: torch.Tensor,
    mixture: torch.Tensor,
    *,
    pit_weight: float = PIT_WEIGHT,
    mixture_weight: float = MIXTURE_CONSISTENCY_WEIGHT,
) -> torch.Tensor:
    """Differentiable batched mirror of :func:`pit_l1_mixture_loss`.

    Selects the per-sample best permutation on detached values (standard
    non-differentiable PIT selection) while gradients flow through the
    selected permutation. Values match the numpy contract on identical data.

    Args:
        estimates: ``(B, 2, n)`` separated source estimates.
        targets: ``(B, 2, n)`` reference source stems.
        mixture: ``(B, n)`` centered guitar mixtures.
        pit_weight: Weight of the permutation-invariant L1 term.
        mixture_weight: Weight of the mixture-consistency L1 term.

    Returns:
        Scalar batch-mean loss tensor.

    Raises:
        ValueError: If shapes are inconsistent across the three inputs.
    """
    if estimates.ndim != 3 or estimates.shape[1] != 2:
        raise ValueError("estimates must have shape (B, 2, n)")
    if targets.shape != estimates.shape:
        raise ValueError("targets must match the estimates shape (B, 2, n)")
    batch, _, n = estimates.shape
    if mixture.shape != (batch, n):
        raise ValueError("mixture must have shape (B, n)")
    perms = torch.as_tensor(
        list(itertools.permutations(range(2))),
        dtype=torch.long,
        device=estimates.device,
    )
    perm_losses = []
    for row in range(perms.shape[0]):
        reordered = estimates[:, perms[row], :]
        perm_losses.append((reordered - targets).abs().sum(dim=(1, 2)))
    stacked = torch.stack(perm_losses, dim=1)
    pit_min, _ = stacked.min(dim=1)
    mixture_residual = (estimates.sum(dim=1) - mixture).abs().sum(dim=1)
    per_sample = float(pit_weight) * pit_min + float(mixture_weight) * mixture_residual
    return per_sample.mean()


def project_estimates_onto_mixture(
    estimates: np.ndarray,
    mixture: np.ndarray,
    *,
    mode: str = "uniform",
) -> np.ndarray:
    """Project source estimates onto the exact mixture-consistency subspace.

    Hard alternative to the soft ``0.2 * ||sum - x||_1`` penalty: the
    residual ``x - sum(g)`` is redistributed across sources so the projected
    estimates sum to the mixture to machine precision. ``uniform`` splits the
    residual evenly; ``energy`` distributes it proportionally to each
    source's L1 energy (degenerate energies fall back to uniform).

    Args:
        estimates: ``(2, n)`` separated source estimates.
        mixture: ``(n,)`` centered guitar mixture ``x``.
        mode: ``"uniform"`` or ``"energy"``.

    Returns:
        ``(2, n)`` float64 projected estimates.

    Raises:
        ValueError: If shapes are inconsistent or ``mode`` is unknown.
    """
    est = np.asarray(estimates, dtype=np.float64)
    mix = np.asarray(mixture, dtype=np.float64)
    if est.ndim != 2 or est.shape[0] != 2:
        raise ValueError("estimates must have shape (2, n)")
    if mix.ndim != 1 or mix.shape[0] != est.shape[1]:
        raise ValueError("mixture must have shape (n,)")
    norm = str(mode).strip().lower()
    if norm not in ("uniform", "energy"):
        raise ValueError("mode must be 'uniform' or 'energy'")
    residual = mix - est.sum(axis=0)
    if norm == "energy":
        energies = np.abs(est).sum(axis=1)
        total = float(energies.sum())
        weights = energies / total if total > 1e-12 else np.full(2, 0.5)
    else:
        weights = np.full(2, 0.5)
    return est + weights[:, None] * residual[None, :]


class ScoreConditionedDualGuitarSeparator(nn.Module):
    """Prototype note-activity-conditioned two-guitar mask separator.

    Compact Hybrid Demucs / Mel-Band RoFormer style adapter: a spectral conv
    encoder produces a bottleneck representation, coarse ``(2, 88, T)``
    note-activity priors are pooled over pitch and projected into FiLM-style
    scale/shift conditioning injected at that bottleneck, and a conv decoder
    estimates two per-source masks from the mixture magnitude spectrogram.
    Trained with :func:`torch_pit_mixture_loss` on GuitarDuets plus synthetic
    dual-stem mixes.
    """

    def __init__(
        self,
        prior_bins: int = PITCH_BIN_COUNT,
        hidden: int = 32,
        bottleneck: int = 48,
    ) -> None:
        """Initialize the encoder, conditioning projection, and decoder.

        Args:
            prior_bins: Pitch-bin count of the activity priors (88).
            hidden: Encoder/decoder conv width.
            bottleneck: Bottleneck (and conditioning) width.

        Raises:
            ValueError: If any width is not positive.
        """
        super().__init__()
        if int(prior_bins) <= 0 or int(hidden) <= 0 or int(bottleneck) <= 0:
            raise ValueError("prior_bins, hidden, and bottleneck must be positive")
        self.prior_bins = int(prior_bins)
        self.hidden = int(hidden)
        self.bottleneck = int(bottleneck)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, self.hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(self.hidden, self.hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(self.hidden, self.bottleneck, kernel_size=1),
        )
        self.conditioning = nn.Conv2d(2, 2 * self.bottleneck, kernel_size=3, padding=1)
        self.decoder = nn.Sequential(
            nn.Conv2d(self.bottleneck, self.hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(self.hidden, 2, kernel_size=3, padding=1),
        )

    def forward(
        self,
        magnitude: torch.Tensor,
        priors: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map mixture magnitude plus priors to ``(B, 2, F, T)`` masks.

        Args:
            magnitude: ``(B, F, T)`` non-negative mixture magnitudes.
            priors: Optional ``(B, 2, prior_bins, T)`` activity conditioning;
                ``None`` applies neutral zero conditioning.

        Returns:
            ``(B, 2, F, T)`` sigmoid masks in ``(0, 1)``; channel 0 is Lead
            and channel 1 is Rhythm.

        Raises:
            ValueError: If ``magnitude`` is not 3-D or the priors disagree
                with the expected shape or time axis.
        """
        if magnitude.ndim != 3:
            raise ValueError("magnitude must have shape (B, F, T)")
        batch, _, n_frames = magnitude.shape
        if priors is None:
            priors = torch.zeros(
                (batch, 2, self.prior_bins, n_frames),
                dtype=magnitude.dtype,
                device=magnitude.device,
            )
        if priors.ndim != 4 or priors.shape[1] != 2:
            raise ValueError(f"priors must have shape (B, 2, {self.prior_bins}, T)")
        if priors.shape[2] != self.prior_bins:
            raise ValueError(
                f"priors must carry {self.prior_bins} pitch bins, got {priors.shape[2]}"
            )
        if priors.shape[3] != n_frames:
            raise ValueError("priors and magnitude time axes must match")
        x = self.encoder(magnitude.unsqueeze(1))
        n_freq = int(x.shape[2])
        aligned_priors = F.interpolate(
            priors,
            size=(n_freq, n_frames),
            mode="bilinear",
            align_corners=False,
        )
        scale, shift = self.conditioning(aligned_priors).chunk(2, dim=1)
        x = x * (1.0 + scale) + shift
        return torch.sigmoid(self.decoder(x))


def _load_separator_model(checkpoint: Path) -> ScoreConditionedDualGuitarSeparator:
    """Load a prototype separator checkpoint in CPU eval mode.

    Args:
        checkpoint: ``.pt`` file holding a separator ``state_dict``.

    Returns:
        The loaded model in eval mode.

    Raises:
        OSError: If the checkpoint cannot be read.
        RuntimeError: If the state dict does not match the prototype arch.
    """
    model = ScoreConditionedDualGuitarSeparator()
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def separate_dual_guitar_stem(
    guitar_wav: str | Path,
    output_dir: str | Path,
    *,
    activity_priors: np.ndarray | None = None,
    checkpoint: Path | None = None,
    model: ScoreConditionedDualGuitarSeparator | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    mixture_consistency: str | None = None,
) -> tuple[Path, DualGuitarSeparationReport]:
    """Split one centered/ambiguous guitar stem into Lead and Rhythm.

    Uses the score-conditioned prototype separator when a checkpoint (or an
    in-memory model) is available and optional ``(2, 88, T)`` activity
    priors are supplied. Otherwise it hard-bypasses and returns the
    caller-supplied fused stem path unchanged with no output files written,
    preserving the AGENTS.md fused-stem invariant mirrored from
    :func:`src.audio.lead_rhythm_separator.separate_lead_rhythm_guitar_stem`.

    Args:
        guitar_wav: Fused/ambiguous guitar stem (mono or stereo).
        output_dir: Directory for ``lead_separated.wav``/``rhythm_separated.wav``.
        activity_priors: Optional ``(2, 88, T_prior)`` priors; ``None``
            applies neutral zero conditioning.
        checkpoint: Separator checkpoint; defaults to
            :data:`DEFAULT_DUAL_GUITAR_CHECKPOINT`.
        model: Pre-loaded separator model (skips checkpoint loading).
        n_fft: STFT size for the mask computation.
        hop_length: STFT hop.

    Returns:
        ``(lead_path, report)``; on bypass ``lead_path`` is the unchanged
        input stem and ``report.rhythm_wav`` is ``None``.

    Raises:
        FileNotFoundError: If the input stem does not exist.
        ValueError: If supplied activity priors have an invalid shape.
    """
    src_path = Path(guitar_wav)
    if not src_path.is_file():
        raise FileNotFoundError(f"Guitar stem not found: {src_path}")
    out_dir = Path(output_dir)
    raw, sr = sf.read(str(src_path), dtype="float32")
    channels = (
        [raw] if raw.ndim == 1 else [raw[:, c] for c in range(min(raw.shape[1], 2))]
    )
    duration_sec = float(channels[0].size) / float(sr)
    mono_mix = (
        np.mean(np.stack(channels), axis=0) if len(channels) == 2 else channels[0]
    )
    mixture_rms_db = round(_rms_db(mono_mix), 4)

    resolved_checkpoint = (
        checkpoint if checkpoint is not None else DEFAULT_DUAL_GUITAR_CHECKPOINT
    )
    load_model = model
    bypass_reason = ""
    if load_model is None:
        if not Path(resolved_checkpoint).is_file():
            bypass_reason = "no_checkpoint"
        else:
            try:
                load_model = _load_separator_model(Path(resolved_checkpoint))
            except (OSError, RuntimeError):
                bypass_reason = "checkpoint_load_failed"
    if load_model is None:
        rep = DualGuitarSeparationReport(
            mode_used="bypass",
            lead_wav=str(src_path),
            rhythm_wav=None,
            checkpoint=str(resolved_checkpoint),
            priors_used=activity_priors is not None,
            bypass_reason=bypass_reason,
            duration_sec=round(duration_sec, 4),
            sample_rate=int(sr),
            mixture_rms_db=mixture_rms_db,
        )
        return src_path, rep
    if min(int(channel.size) for channel in channels) < int(n_fft):
        rep = DualGuitarSeparationReport(
            mode_used="bypass",
            lead_wav=str(src_path),
            rhythm_wav=None,
            checkpoint=str(resolved_checkpoint),
            priors_used=activity_priors is not None,
            bypass_reason="too_short",
            duration_sec=round(duration_sec, 4),
            sample_rate=int(sr),
            mixture_rms_db=mixture_rms_db,
        )
        return src_path, rep
    if activity_priors is not None:
        arr = np.asarray(activity_priors)
        if arr.ndim != 3 or arr.shape[0] != 2:
            raise ValueError("activity priors must have shape (2, n_bins, T)")

    priors_for_model: torch.Tensor | None = None
    if activity_priors is not None:
        first_spec = librosa.stft(
            channels[0], n_fft=int(n_fft), hop_length=int(hop_length)
        )
        aligned = align_priors_to_frames(arr, int(first_spec.shape[1]))
        priors_for_model = torch.from_numpy(aligned).unsqueeze(0)

    out_dir.mkdir(parents=True, exist_ok=True)
    lead_columns: list[np.ndarray] = []
    rhythm_columns: list[np.ndarray] = []
    with torch.no_grad():
        for channel in channels:
            spec = librosa.stft(channel, n_fft=int(n_fft), hop_length=int(hop_length))
            mag = torch.from_numpy(np.abs(spec).astype(np.float32)).unsqueeze(0)
            channel_priors = priors_for_model
            if channel_priors is not None and channel_priors.shape[3] != mag.shape[2]:
                channel_priors = torch.from_numpy(
                    align_priors_to_frames(channel_priors[0].numpy(), int(mag.shape[2]))
                ).unsqueeze(0)
            masks = load_model(mag, channel_priors)[0].numpy().astype(np.float32)
            lead_col = librosa.istft(
                spec * masks[0],
                hop_length=int(hop_length),
                length=int(channel.size),
            )
            rhythm_col = librosa.istft(
                spec * masks[1],
                hop_length=int(hop_length),
                length=int(channel.size),
            )
            if mixture_consistency is not None:
                projected = project_estimates_onto_mixture(
                    np.stack([lead_col, rhythm_col], axis=0),
                    channel,
                    mode=mixture_consistency,
                )
                lead_col = projected[0].astype(np.float32, copy=False)
                rhythm_col = projected[1].astype(np.float32, copy=False)
            lead_columns.append(lead_col)
            rhythm_columns.append(rhythm_col)

    lead_sig = np.stack(lead_columns, axis=-1)
    rhythm_sig = np.stack(rhythm_columns, axis=-1)
    lead_out = out_dir / "lead_separated.wav"
    rhythm_out = out_dir / "rhythm_separated.wav"
    sf.write(str(lead_out), lead_sig.astype(np.float32), int(sr), subtype="PCM_16")
    sf.write(str(rhythm_out), rhythm_sig.astype(np.float32), int(sr), subtype="PCM_16")
    rep = DualGuitarSeparationReport(
        mode_used="score_conditioned_pit",
        lead_wav=str(lead_out),
        rhythm_wav=str(rhythm_out),
        checkpoint=str(resolved_checkpoint) if model is None else None,
        priors_used=activity_priors is not None,
        bypass_reason="",
        duration_sec=round(duration_sec, 4),
        sample_rate=int(sr),
        mixture_rms_db=mixture_rms_db,
    )
    return lead_out, rep


def build_synthetic_duet_mix(
    lead_wav: str | Path,
    rhythm_wav: str | Path,
    output_dir: str | Path,
    *,
    lead_gain_db: float = 0.0,
    rhythm_gain_db: float = 0.0,
    peak_normalize: bool = True,
) -> tuple[Path, Path, Path, dict[str, Any]]:
    """Build a synthetic centered dual-stem training mix from two stems.

    Sums gained Lead and Rhythm stems into one centered mixture and writes
    all three WAVs plus a manifest with SHA-256 digests, following the
    repo's cache-digest conventions. Stems are mixed down to mono; both
    inputs must share a sample rate.

    Args:
        lead_wav: Lead guitar stem.
        rhythm_wav: Rhythm guitar stem.
        output_dir: Directory for the written WAVs.
        lead_gain_db: Gain applied to the Lead stem in dB.
        rhythm_gain_db: Gain applied to the Rhythm stem in dB.
        peak_normalize: Scale all three outputs so the mixture peak is 0.95.

    Returns:
        ``(lead_path, rhythm_path, mix_path, manifest)``; the manifest holds
        sample rate, duration, gains, peak, and per-file SHA-256 digests.

    Raises:
        FileNotFoundError: If either input stem is missing.
        ValueError: If the inputs have different sample rates or are empty.
    """
    lead_path_in = Path(lead_wav)
    rhythm_path_in = Path(rhythm_wav)
    if not lead_path_in.is_file() or not rhythm_path_in.is_file():
        raise FileNotFoundError("Both duet stems must exist")
    lead_raw, lead_sr = sf.read(str(lead_path_in), dtype="float32")
    rhythm_raw, rhythm_sr = sf.read(str(rhythm_path_in), dtype="float32")
    if int(lead_sr) != int(rhythm_sr):
        raise ValueError("Duet stems must share a sample rate")
    lead = _to_mono(lead_raw).astype(np.float32)
    rhythm = _to_mono(rhythm_raw).astype(np.float32)
    if lead.size == 0 or rhythm.size == 0:
        raise ValueError("Duet stems must not be empty")
    n = max(lead.size, rhythm.size)
    lead_padded = np.zeros(n, dtype=np.float32)
    lead_padded[: lead.size] = lead
    rhythm_padded = np.zeros(n, dtype=np.float32)
    rhythm_padded[: rhythm.size] = rhythm
    lead_gained = lead_padded * float(10.0 ** (float(lead_gain_db) / 20.0))
    rhythm_gained = rhythm_padded * float(10.0 ** (float(rhythm_gain_db) / 20.0))
    mixture = (lead_gained + rhythm_gained).astype(np.float32)
    peak = float(np.max(np.abs(mixture))) if mixture.size else 0.0
    if peak_normalize and peak > 0.95:
        factor = np.float32(0.95 / peak)
        lead_gained = (lead_gained * factor).astype(np.float32)
        rhythm_gained = (rhythm_gained * factor).astype(np.float32)
        mixture = (lead_gained + rhythm_gained).astype(np.float32)
        peak = float(np.max(np.abs(mixture)))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lead_out = out_dir / "synthetic_lead.wav"
    rhythm_out = out_dir / "synthetic_rhythm.wav"
    mix_out = out_dir / "synthetic_mix.wav"
    sf.write(str(lead_out), lead_gained, int(lead_sr), subtype="PCM_16")
    sf.write(str(rhythm_out), rhythm_gained, int(lead_sr), subtype="PCM_16")
    sf.write(str(mix_out), mixture, int(lead_sr), subtype="PCM_16")
    manifest: dict[str, Any] = {
        "sample_rate": int(lead_sr),
        "duration_sec": round(float(n) / float(lead_sr), 4),
        "lead_gain_db": float(lead_gain_db),
        "rhythm_gain_db": float(rhythm_gain_db),
        "peak": round(peak, 6),
        "sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (lead_out, rhythm_out, mix_out)
        },
    }
    return lead_out, rhythm_out, mix_out, manifest


def _sdr_db(estimate: np.ndarray, reference: np.ndarray) -> float:
    """Return the capped source-to-distortion ratio of one source pair.

    Args:
        estimate: ``(n,)`` candidate source estimate.
        reference: ``(n,)`` equal-length reference source.

    Returns:
        SDR in dB, capped to ``[MIN_REPORT_SDR_DB, MAX_REPORT_SDR_DB]``.
    """
    est = np.asarray(estimate, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    noise = float(np.sum(np.square(est - ref)))
    signal = float(np.sum(np.square(ref)))
    if noise <= 1e-12:
        return MAX_REPORT_SDR_DB
    if signal <= 1e-12:
        return MIN_REPORT_SDR_DB
    value = 10.0 * math.log10(signal / noise)
    return float(min(MAX_REPORT_SDR_DB, max(MIN_REPORT_SDR_DB, value)))


def _band_energy(
    wav: np.ndarray,
    sample_rate: int,
    *,
    f_min: float | None = None,
    f_max: float | None = None,
    frame: int = 2048,
    hop: int = 1024,
) -> float:
    """Sum Hann-windowed short-time energy inside a frequency band.

    Args:
        wav: Mono or stereo waveform samples.
        sample_rate: Sample rate in Hz.
        f_min: Inclusive lower band edge in Hz (``None`` = no lower bound).
        f_max: Inclusive upper band edge in Hz (``None`` = no upper bound).
        frame: Analysis frame size in samples.
        hop: Analysis hop in samples.

    Returns:
        Total band energy (``0.0`` for signals shorter than one frame).
    """
    x = _to_mono(wav)
    if x.size < frame:
        return 0.0
    win = np.hanning(frame)
    freqs = np.fft.rfftfreq(frame, d=1.0 / float(sample_rate))
    mask = np.ones(freqs.size, dtype=bool)
    if f_min is not None:
        mask &= freqs >= float(f_min)
    if f_max is not None:
        mask &= freqs <= float(f_max)
    if not mask.any():
        return 0.0
    total = 0.0
    for start in range(0, x.size - frame + 1, hop):
        spectrum = np.fft.rfft(x[start : start + frame] * win)
        total += float(np.sum(np.square(np.abs(spectrum[mask]))))
    return total


def evaluate_dual_guitar_promotion(
    reference_stems: Mapping[str, np.ndarray],
    candidate_stems: Mapping[str, np.ndarray],
    *,
    sample_rate: int,
    fused_stem: np.ndarray | None = None,
    max_p_centre_shift_ms: float = DEFAULT_MAX_P_CENTRE_SHIFT_MS,
    max_collapse_gap_db: float = 6.0,
    min_source_sdr_db: float = 3.0,
    min_band_retention: float = 0.05,
    high_band_hz: float = 2000.0,
    low_band_hz: float = 150.0,
) -> dict[str, Any]:
    """Gate a dual-guitar separation candidate on all three T-R26-6 criteria.

    Criteria, evaluated on centered dual-guitar benchmarks with labeled
    ``lead``/``rhythm`` reference and candidate stems:

    1. **SDR without Guitar-2 collapse** — every source SDR meets
       ``min_source_sdr_db`` and the Rhythm (Guitar-2) SDR stays within
       ``max_collapse_gap_db`` of the Lead SDR (arXiv:2507.01172 reports
       collapse as 1.01 dB vs 4.95 dB).
    2. **Zero register-cutoff artifacts** — high-band (high-fret rhythm
       chord harmonics) and low-band (low-string lead riff fundamentals)
       energy retention vs the references never drops below
       ``min_band_retention``.
    3. **``p-centre`` onset shift** — the T-R26-1
       ``measure_separator_transient_drift`` median shift stays below
       ``max_p_centre_shift_ms`` (default 5 ms) for both sources. The audit
       is imported lazily so this audio module keeps no hard dependency on
       ``src.training`` at import time.

    Args:
        reference_stems: ``{"lead": wav, "rhythm": wav}`` ground-truth stems.
        candidate_stems: ``{"lead": wav, "rhythm": wav}`` separated stems.
        sample_rate: Shared sample rate in Hz.
        fused_stem: Optional pre-separation fused mixture; when given, the
            report adds per-source SDR improvement over the fused baseline.
        max_p_centre_shift_ms: Allowed absolute median ``p-centre`` shift.
        max_collapse_gap_db: Allowed Lead-minus-Rhythm SDR gap before the
            candidate counts as Guitar-2 collapse.
        min_source_sdr_db: Per-source SDR floor.
        min_band_retention: Minimum candidate/reference band energy ratio.
        high_band_hz: Lower edge of the high register band.
        low_band_hz: Upper edge of the low register band.

    Returns:
        A JSON-safe dict with ``passed``, ``reasons``, per-criterion
        details, and optional fused-baseline improvement.

    Raises:
        ValueError: If the sample rate is invalid, a source key is missing,
            or a reference/candidate pair has mismatched lengths.
    """
    if int(sample_rate) <= 0:
        raise ValueError("sample_rate must be positive")
    for name in ("lead", "rhythm"):
        if name not in reference_stems or name not in candidate_stems:
            raise ValueError(f"Both stem mappings must contain '{name}'")
        ref = _to_mono(np.asarray(reference_stems[name]))
        cand = _to_mono(np.asarray(candidate_stems[name]))
        if ref.size == 0 or cand.size == 0:
            raise ValueError(f"Stem '{name}' must not be empty")
        if ref.size != cand.size:
            raise ValueError(f"Stem '{name}' reference/candidate lengths differ")

    reasons: list[str] = []
    sdr = {
        name: _sdr_db(
            _to_mono(np.asarray(candidate_stems[name])),
            _to_mono(np.asarray(reference_stems[name])),
        )
        for name in ("lead", "rhythm")
    }
    collapse_gap = abs(sdr["lead"] - sdr["rhythm"])
    guitar2_collapse = collapse_gap > float(max_collapse_gap_db)
    sdr_passed = not guitar2_collapse and all(
        value >= float(min_source_sdr_db) for value in sdr.values()
    )
    if guitar2_collapse:
        reasons.append("guitar2_collapse")
    for name in ("lead", "rhythm"):
        if sdr[name] < float(min_source_sdr_db):
            reasons.append(f"sdr_below_floor:{name}")

    retention: dict[str, dict[str, float]] = {}
    cutoff_failed = False
    for name in ("lead", "rhythm"):
        ref = _to_mono(np.asarray(reference_stems[name]))
        cand = _to_mono(np.asarray(candidate_stems[name]))
        retention[name] = {}
        for band, f_min, f_max in (
            ("low", None, low_band_hz),
            ("high", high_band_hz, None),
        ):
            ref_energy = _band_energy(ref, int(sample_rate), f_min=f_min, f_max=f_max)
            cand_energy = _band_energy(cand, int(sample_rate), f_min=f_min, f_max=f_max)
            value = 1.0 if ref_energy <= 1e-12 else cand_energy / ref_energy
            retention[name][band] = round(float(value), 6)
            if value < float(min_band_retention):
                cutoff_failed = True
                reasons.append(f"register_cutoff:{name}.{band}")
    cutoff_passed = not cutoff_failed

    transient: dict[str, Any] = {}
    transient_passed = True
    try:
        from src.training.chart_eval_diagnostics import (
            measure_separator_transient_drift,
        )

        for name in ("lead", "rhythm"):
            ref = _to_mono(np.asarray(reference_stems[name]))
            cand = _to_mono(np.asarray(candidate_stems[name]))
            audit = measure_separator_transient_drift(
                ref, cand, sample_rate=int(sample_rate)
            )
            transient[name] = audit
            if (
                int(audit.get("n_onsets_requested", 0)) > 0
                and int(audit.get("n_onsets_measured", 0)) == 0
            ):
                transient_passed = False
                reasons.append(f"p_centre_unmeasurable:{name}")
            elif abs(float(audit["p_centre_shift_median_ms"])) >= float(
                max_p_centre_shift_ms
            ):
                transient_passed = False
                reasons.append(f"p_centre_shift_exceeds:{name}")
    except ImportError:
        transient_passed = False
        reasons.append("transient_audit_unavailable")

    improvement: dict[str, float] | None = None
    fused_improvement_passed = True
    if fused_stem is not None:
        fused = _to_mono(np.asarray(fused_stem))
        improvement = {
            name: round(
                sdr[name]
                - _sdr_db(
                    fused[: _to_mono(np.asarray(reference_stems[name])).size],
                    _to_mono(np.asarray(reference_stems[name])),
                ),
                4,
            )
            for name in ("lead", "rhythm")
        }
        if not all(delta > 0.0 for delta in improvement.values()):
            fused_improvement_passed = False
            reasons.append("no_improvement_over_fused")

    passed = bool(
        sdr_passed and cutoff_passed and transient_passed and fused_improvement_passed
    )
    return {
        "passed": passed,
        "reasons": reasons,
        "criteria": {
            "sdr_without_collapse": {
                "passed": sdr_passed,
                "lead_sdr_db": round(sdr["lead"], 4),
                "rhythm_sdr_db": round(sdr["rhythm"], 4),
                "collapse_gap_db": round(collapse_gap, 4),
                "guitar2_collapse": guitar2_collapse,
                "min_source_sdr_db": float(min_source_sdr_db),
            },
            "register_cutoff": {
                "passed": cutoff_passed,
                "retention": retention,
                "min_band_retention": float(min_band_retention),
            },
            "p_centre_onset_shift": {
                "passed": transient_passed,
                "limit_ms": float(max_p_centre_shift_ms),
                "audits": transient,
            },
        },
        "improvement_over_fused_db": improvement,
        "sample_rate": int(sample_rate),
    }
