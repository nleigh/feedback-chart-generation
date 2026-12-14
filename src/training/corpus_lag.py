"""Pitch-specific onset correlation for corpus admission."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from src.training.corpus_schema import CorpusNote


@dataclass(frozen=True)
class LagAudit:
    """Positive lag means the recorded attack follows its annotation."""

    best_lag_ms: float
    z_best: float
    checked_notes: int
    reject_reason: str = ""

    @property
    def admitted(self) -> bool:
        """Whether the measured peak passes the timing and confidence gates."""
        return not self.reject_reason


def audit_cqt_lag(
    audio: np.ndarray,
    sample_rate: int,
    notes: list[CorpusNote],
    *,
    max_lag_ms: float = 35.0,
) -> LagAudit:
    """Compare a sparse pitch-by-onset grid with symmetric CQT onset evidence."""
    if not 0 < max_lag_ms <= 35:
        raise ValueError("Lag threshold must be positive and at most 35 ms")
    if not np.all(np.isfinite(audio)) or audio.size < sample_rate // 2:
        return LagAudit(0, 0, 0, "invalid_or_short_audio")
    hop = 128
    seconds_per_frame = hop / sample_rate
    extent = round(0.4 / seconds_per_frame)
    if extent <= 0:
        raise ValueError("Unsupported sample rate for lag audit")
    first_pitch = 28
    bin_count = 84
    cqt = np.abs(
        librosa.cqt(
            audio,
            sr=sample_rate,
            hop_length=hop,
            fmin=float(librosa.midi_to_hz(first_pitch)),
            n_bins=bin_count,
        )
    )
    db = librosa.amplitude_to_db(cqt, ref=max(float(cqt.max()), 1e-8), top_db=65)
    frames = np.array(
        [round(note.start / seconds_per_frame) for note in notes], dtype=int
    )
    bins = np.array([note.pitch - first_pitch for note in notes], dtype=int)
    index = np.arange(db.shape[1])
    width = max(1, round(0.024 / seconds_per_frame))
    sums = np.pad(np.cumsum(db, axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    left = np.maximum(0, index - width)
    right = np.minimum(db.shape[1], index + width)
    rise = np.maximum(
        0.0,
        (sums[:, right] - sums[:, index]) / np.maximum(1, right - index)
        - (sums[:, index] - sums[:, left]) / np.maximum(1, index - left),
    )
    evidence = rise + 0.4 * np.pad(rise[12:], ((0, 12), (0, 0)))
    valid = (
        (bins >= 0)
        & (bins < bin_count)
        & (frames >= extent)
        & (frames < db.shape[1] - extent)
    )
    bins, frames = bins[valid], frames[valid]
    if len(frames) < 4:
        return LagAudit(0, 0, len(frames), "too_few_pitch_onsets")
    shifts = np.arange(-extent, extent + 1)
    curve = np.mean(evidence[bins[:, None], frames[:, None] + shifts], axis=0)
    peak = int(np.argmax(curve))
    lag = float(shifts[peak]) * seconds_per_frame * 1000
    center = float(np.median(curve))
    scale = 1.4826 * float(np.median(np.abs(curve - center)))
    z = (float(curve[peak]) - center) / max(scale, 1e-6)
    reason = ""
    if abs(lag) > max_lag_ms:
        reason = "misaligned_global_lag"
    elif z < 2.2 or float(curve[peak]) <= 0:
        reason = "weak_pitch_onset_lock"
    return LagAudit(lag, z, len(frames), reason)
