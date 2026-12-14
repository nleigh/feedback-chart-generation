"""Reference-free chart QA diagnostics for the Track 04 research roadmap.

Implements ``T-R26-1``: the ChartGenEval multi-grid phase offset estimator
(``arXiv:2607.12857``), chart tail and loop-collapse diagnostics, and the
Beyond-SDR (``arXiv:2609.04224``) separator ``p-centre`` transient drift
audit. Stdlib + numpy only so the core and QA paths stay lightweight.

Raw unbanded perplexity and self-similarity scores are intentionally absent:
they reward repetitive loop collapse, so only banded four-gram repeat ratios
are reported here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

PHASE_GRID_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("bar", 0.2),
    ("beat", 0.3),
    ("eighth", 0.5),
)
DEFAULT_SEARCH_RANGE_SEC = 0.080
DEFAULT_STEP_SEC = 0.001
DEFAULT_TAU_SEC = 0.012
MIN_PHASE_NOTES = 24
PHASE_FLAG_OFFSET_MS = 15.0
PHASE_FLAG_Z_PROMINENCE = 2.5
NPS_WINDOW_SEC = 1.0
NPS_MEDIAN_FLOOR = 0.5
FOUR_GRAM_TYPICALITY_LOW = 0.05
FOUR_GRAM_TYPICALITY_HIGH = 0.60
IOI_BIN_BASE_SEC = 0.0625
IOI_BINS_PER_OCTAVE = 2
IOI_BIN_MIN_SEC = 0.02
IOI_BIN_MAX_SEC = 8.0
FOUR_GRAM_LENGTH = 4
ATTACK_PRE_ROLL_SEC = 0.05
ATTACK_SEARCH_SEC = 0.25
ENVELOPE_FRAME_SEC = 0.006
ENVELOPE_HOP_SEC = 0.001
LOG_DERIV_SMOOTH_FRAMES = 9
DETECT_THRESHOLD_RATIO = 0.3
DETECT_MIN_SPACING_SEC = 0.06
DETECT_SMOOTH_SEC = 0.02
ATTACK_MIN_RISE_RATIO = 1.05
LOG_ENV_EPSILON = 1e-9


@dataclass(frozen=True)
class PhaseAlignmentReport:
    """Result of the multi-grid chart phase offset search."""

    best_offset_ms: float
    peak_score: float
    z_prominence: float
    flagged: bool
    n_notes: int

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe telemetry dictionary."""
        return {
            "best_offset_ms": round(self.best_offset_ms, 3),
            "peak_score": round(self.peak_score, 6),
            "z_prominence": round(self.z_prominence, 3),
            "flagged": self.flagged,
            "n_notes": self.n_notes,
        }


def _coerce_finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _finite_floats(values: Sequence[Any]) -> np.ndarray:
    cleaned: list[float] = []
    for value in values:
        number = _coerce_finite_float(value)
        if number is not None:
            cleaned.append(number)
    return np.asarray(cleaned, dtype=np.float64)


def _nearest_grid_distance_sec(shifted: np.ndarray, grid: np.ndarray) -> np.ndarray:
    positions = np.searchsorted(grid, shifted)
    left = np.where(
        positions > 0, grid[np.clip(positions - 1, 0, grid.size - 1)], np.inf
    )
    right = np.where(
        positions < grid.size, grid[np.clip(positions, 0, grid.size - 1)], np.inf
    )
    return np.minimum(np.abs(shifted - left), np.abs(shifted - right))


def estimate_multigrid_phase_offset_sec(
    note_onsets_sec: Sequence[float],
    bar_times_sec: Sequence[float],
    beat_times_sec: Sequence[float],
    eighth_times_sec: Sequence[float],
    search_range_sec: float = DEFAULT_SEARCH_RANGE_SEC,
    step_sec: float = DEFAULT_STEP_SEC,
    tau_sec: float = DEFAULT_TAU_SEC,
) -> PhaseAlignmentReport:
    """Estimate the global note-to-grid phase offset that maximizes ``S(delta)``.

    ``S(delta)`` averages weighted Gaussian proximity kernels over the bar
    (``w=0.2``), beat (``w=0.3``), and eighth-note (``w=0.5``) grids with
    width ``tau_sec``. ChartGenEval verifies sub-3 ms offset recovery on
    beat-locked charts while the search range stays below the finest grid
    spacing, which avoids periodic replicas inside the window.

    Args:
        note_onsets_sec: Chart note onset times in seconds.
        bar_times_sec: Bar (downbeat) grid times in seconds; may be empty.
        beat_times_sec: Beat grid times in seconds; may be empty.
        eighth_times_sec: Eighth-note grid times in seconds; may be empty.
        search_range_sec: Symmetric offset search range in seconds.
        step_sec: Offset search step in seconds.
        tau_sec: Gaussian kernel width in seconds.

    Returns:
        A :class:`PhaseAlignmentReport`. ``flagged`` requires at least
        ``MIN_PHASE_NOTES`` notes, ``|best_offset_ms| >= 15.0``, and
        ``z_prominence >= 2.5``.

    Raises:
        ValueError: If a search parameter is not finite and positive.
    """
    for name, value in (
        ("search_range_sec", search_range_sec),
        ("step_sec", step_sec),
        ("tau_sec", tau_sec),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    onsets = np.sort(_finite_floats(note_onsets_sec))
    n_notes = int(onsets.size)
    if n_notes == 0:
        return PhaseAlignmentReport(0.0, 0.0, 0.0, False, 0)
    steps = int(round(2.0 * search_range_sec / step_sec))
    deltas = np.linspace(-search_range_sec, search_range_sec, steps + 1)
    shifted = onsets[None, :] - deltas[:, None]
    scores = np.zeros(deltas.size, dtype=np.float64)
    grids = (bar_times_sec, beat_times_sec, eighth_times_sec)
    has_grid = False
    for index, raw_grid in enumerate(grids):
        weight = PHASE_GRID_WEIGHTS[index][1]
        grid = np.unique(_finite_floats(raw_grid))
        if grid.size == 0:
            continue
        has_grid = True
        distance = _nearest_grid_distance_sec(shifted, grid)
        kernel = np.exp(-(distance * distance) / (2.0 * tau_sec * tau_sec))
        scores += weight * kernel.mean(axis=1)
    peak_index = int(np.argmax(scores))
    peak_score = float(scores[peak_index])
    spread = float(np.std(scores))
    if not has_grid or spread <= 1e-12:
        z_prominence = 0.0
        best_offset_ms = 0.0
    else:
        z_prominence = float((peak_score - float(np.mean(scores))) / spread)
        best_offset_ms = float(deltas[peak_index]) * 1000.0
    flagged = (
        n_notes >= MIN_PHASE_NOTES
        and abs(best_offset_ms) >= PHASE_FLAG_OFFSET_MS
        and z_prominence >= PHASE_FLAG_Z_PROMINENCE
    )
    return PhaseAlignmentReport(
        best_offset_ms=best_offset_ms,
        peak_score=peak_score,
        z_prominence=z_prominence,
        flagged=flagged,
        n_notes=n_notes,
    )


def _ioi_bin(ioi_sec: float) -> int:
    clipped = min(max(ioi_sec, IOI_BIN_MIN_SEC), IOI_BIN_MAX_SEC)
    return int(round(math.log2(clipped / IOI_BIN_BASE_SEC) * IOI_BINS_PER_OCTAVE))


def _four_gram_repeat_ratio(tokens: Sequence[tuple[int, ...]]) -> float:
    if len(tokens) < FOUR_GRAM_LENGTH:
        return 0.0
    grams = [
        tuple(tokens[index : index + FOUR_GRAM_LENGTH])
        for index in range(len(tokens) - FOUR_GRAM_LENGTH + 1)
    ]
    return 1.0 - len(set(grams)) / len(grams)


def compute_chart_tail_diagnostics(
    note_onsets_sec: Sequence[float],
    *,
    strings: Sequence[int] | None = None,
    frets: Sequence[int] | None = None,
    window_sec: float = NPS_WINDOW_SEC,
    typicality_low: float = FOUR_GRAM_TYPICALITY_LOW,
    typicality_high: float = FOUR_GRAM_TYPICALITY_HIGH,
) -> dict[str, Any]:
    """Compute reference-free tail-density and loop-collapse telemetry.

    ``local_nps_p95`` is the 95th percentile of 1.0 s sliding-window note
    density anchored at each onset, and ``max_nps_spike_ratio`` divides it by
    ``max(median_active_nps, 0.5)``. ``four_gram_repeat_ratio`` is the
    fraction of repeated ``(delta_string, delta_fret, quantized_ioi_bin)``
    4-grams; it is flagged ``collapse_high`` above the typicality band and
    ``erratic_low`` below it. Recalibrate the band on a healthy chart cohort
    per corpus before using it as a hard gate.

    Args:
        note_onsets_sec: Chart note onset times in seconds.
        strings: Optional per-note string indices aligned with the onsets.
        frets: Optional per-note fret numbers aligned with the onsets.
        window_sec: Sliding density window length in seconds.
        typicality_low: Lower bound of the typical four-gram repeat band.
        typicality_high: Upper bound of the typical four-gram repeat band.

    Returns:
        A JSON-safe dict with ``local_nps_p95``, ``max_nps_spike_ratio``,
        ``median_active_nps``, ``four_gram_repeat_ratio``,
        ``four_gram_status``, ``n_notes``, and ``window_sec``.

    Raises:
        ValueError: If parameters are invalid or coordinates do not align.
    """
    if not math.isfinite(window_sec) or window_sec <= 0:
        raise ValueError("window_sec must be finite and positive")
    if not (
        math.isfinite(typicality_low)
        and math.isfinite(typicality_high)
        and 0.0 <= typicality_low < typicality_high <= 1.0
    ):
        raise ValueError("typicality band must satisfy 0 <= low < high <= 1")
    if (strings is None) != (frets is None):
        raise ValueError("strings and frets must be provided together")
    rows: list[tuple[float, int, int]] = []
    if strings is None or frets is None:
        for value in note_onsets_sec:
            number = _coerce_finite_float(value)
            if number is not None:
                rows.append((number, 0, 0))
    else:
        if len(strings) != len(note_onsets_sec) or len(frets) != len(note_onsets_sec):
            raise ValueError("strings and frets must align with note onsets")
        for value, string, fret in zip(note_onsets_sec, strings, frets):
            number = _coerce_finite_float(value)
            if number is not None:
                rows.append((number, int(string), int(fret)))
    rows.sort(key=lambda row: row[0])
    onsets = np.asarray([row[0] for row in rows], dtype=np.float64)
    n_notes = int(onsets.size)
    if n_notes == 0:
        return {
            "local_nps_p95": 0.0,
            "max_nps_spike_ratio": 0.0,
            "median_active_nps": 0.0,
            "four_gram_repeat_ratio": 0.0,
            "four_gram_status": "ok",
            "n_notes": 0,
            "window_sec": float(window_sec),
        }
    ends = np.searchsorted(onsets, onsets + window_sec)
    density = (ends - np.arange(n_notes)).astype(np.float64) / window_sec
    local_nps_p95 = float(np.percentile(density, 95.0))
    median_active_nps = float(np.median(density))
    spike_ratio = local_nps_p95 / max(median_active_nps, NPS_MEDIAN_FLOOR)
    tokens = _transition_tokens(rows, with_coordinates=strings is not None)
    repeat_ratio = _four_gram_repeat_ratio(tokens)
    if len(tokens) < FOUR_GRAM_LENGTH + 1:
        status = "ok"
    elif repeat_ratio > typicality_high:
        status = "collapse_high"
    elif repeat_ratio < typicality_low:
        status = "erratic_low"
    else:
        status = "ok"
    return {
        "local_nps_p95": round(local_nps_p95, 4),
        "max_nps_spike_ratio": round(spike_ratio, 4),
        "median_active_nps": round(median_active_nps, 4),
        "four_gram_repeat_ratio": round(repeat_ratio, 4),
        "four_gram_status": status,
        "n_notes": n_notes,
        "window_sec": float(window_sec),
    }


def _transition_tokens(
    rows: Sequence[tuple[float, int, int]], *, with_coordinates: bool
) -> list[tuple[int, ...]]:
    tokens: list[tuple[int, ...]] = []
    for (t_prev, s_prev, f_prev), (t_cur, s_cur, f_cur) in zip(rows, rows[1:]):
        ioi = _ioi_bin(t_cur - t_prev)
        if with_coordinates:
            tokens.append((s_cur - s_prev, f_cur - f_prev, ioi))
        else:
            tokens.append((ioi,))
    return tokens


def _rms_envelope(waveform: np.ndarray, frame: int, hop: int) -> np.ndarray:
    squared = waveform * waveform
    cumsum = np.concatenate(([0.0], np.cumsum(squared)))
    starts = np.arange(0, waveform.size - frame + 1, hop)
    sums = cumsum[starts + frame] - cumsum[starts]
    return np.sqrt(np.maximum(sums, 0.0) / frame)


def _box_smooth(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1 or values.size == 0:
        return values
    left = width // 2
    right = width - 1 - left
    padded = np.pad(values, (left, right), mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


def _detect_attack_onsets(env_times: np.ndarray, env: np.ndarray) -> list[float]:
    if env.size == 0:
        return []
    peak = float(np.max(env))
    if peak <= 0.0:
        return []
    frame_sec = float(np.median(np.diff(env_times))) if env_times.size > 1 else 0.0
    width = max(3, int(round(DETECT_SMOOTH_SEC / frame_sec))) if frame_sec > 0 else 3
    smoothed = _box_smooth(env, width)
    above = np.flatnonzero(smoothed >= DETECT_THRESHOLD_RATIO * peak)
    if above.size == 0:
        return []
    runs = np.split(above, np.flatnonzero(np.diff(above) > 1) + 1)
    onsets: list[float] = []
    last = -math.inf
    for run in runs:
        start_idx = int(run[0])
        floor_thresh = 0.05 * peak
        while (
            start_idx > 0
            and smoothed[start_idx - 1] <= smoothed[start_idx]
            and smoothed[start_idx] > floor_thresh
        ):
            start_idx -= 1
        time = float(env_times[start_idx])
        if time - last >= DETECT_MIN_SPACING_SEC:
            onsets.append(time)
            last = time
    return onsets


def _measure_attack(
    env: np.ndarray,
    env_times: np.ndarray,
    onset: float,
    pre_roll_sec: float,
    search_sec: float,
) -> tuple[float, float] | None:
    pre_lo = np.searchsorted(env_times, onset - pre_roll_sec)
    pre_hi = np.searchsorted(env_times, onset)
    if pre_hi <= pre_lo:
        return None
    baseline = float(np.min(env[pre_lo:pre_hi]))
    lo = int(pre_hi)
    hi = int(np.searchsorted(env_times, onset + search_sec))
    if hi - lo < 3:
        return None
    window = env[lo:hi]
    peak = float(np.max(window))
    if peak <= max(baseline, 0.0) * ATTACK_MIN_RISE_RATIO:
        return None
    threshold_10 = baseline + 0.1 * (peak - baseline)
    threshold_90 = baseline + 0.9 * (peak - baseline)
    rise_indices = np.flatnonzero(window >= threshold_10)
    if rise_indices.size == 0:
        return None
    start = int(rise_indices[0])
    fall_indices = np.flatnonzero(window[start:] >= threshold_90)
    if fall_indices.size == 0:
        return None
    stop = start + int(fall_indices[0])
    segment = window[start : stop + 1]
    times = env_times[lo + start : lo + stop + 1]
    if segment.size < 2:
        return float(times[0]), peak
    log_env = np.log(np.maximum(segment, LOG_ENV_EPSILON))
    deriv = np.diff(log_env) / np.diff(times)
    if deriv.size >= 3:
        deriv = _box_smooth(deriv, LOG_DERIV_SMOOTH_FRAMES)
    midpoints = (times[:-1] + times[1:]) / 2.0
    return float(midpoints[int(np.argmax(deriv))]), peak


def measure_separator_transient_drift(
    reference_waveform: np.ndarray | Sequence[float],
    separated_waveform: np.ndarray | Sequence[float],
    *,
    sample_rate: int,
    onset_times_sec: Sequence[float] | None = None,
    pre_roll_sec: float = ATTACK_PRE_ROLL_SEC,
    search_sec: float = ATTACK_SEARCH_SEC,
) -> dict[str, Any]:
    """Audit separator-induced ``p-centre`` transient drift on paired stems.

    For each attack onset the energy-envelope perceptual attack centre is
    located at the peak of the log-derivative of the RMS envelope between the
    10% and 90% points of the attack rise (Beyond-SDR ``p-centre``). Paired
    reference and separated stems are compared so callers can apply a drift
    gate such as ``< 5 ms``.

    Args:
        reference_waveform: Mono clean/reference stem samples.
        separated_waveform: Mono separated stem samples of equal length.
        sample_rate: Shared sample rate in Hz.
        onset_times_sec: Attack onsets in seconds; auto-detected from the
            reference envelope when omitted.
        pre_roll_sec: Baseline window length before each onset.
        search_sec: Attack search window length after each onset.

    Returns:
        A JSON-safe dict with signed ``p_centre_shift_median_ms``
        (separated minus reference), ``p_centre_shift_p95_ms`` (95th
        percentile of absolute shifts), ``attack_rise_delta_db`` (median
        separated-minus-reference attack peak level change in dB), onset
        counts, and the sample rate.

    Raises:
        ValueError: If the sample rate is invalid, the waveforms differ in
            length, or the signal is shorter than the envelope frame.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if pre_roll_sec <= 0 or search_sec <= 0:
        raise ValueError("pre_roll_sec and search_sec must be positive")
    reference = np.asarray(reference_waveform, dtype=np.float64)
    separated = np.asarray(separated_waveform, dtype=np.float64)
    if reference.ndim != 1 or separated.ndim != 1:
        raise ValueError("Waveforms must be mono one-dimensional arrays")
    if reference.size != separated.size:
        raise ValueError("Paired waveforms must have equal length")
    if reference.size == 0:
        raise ValueError("Waveforms must not be empty")
    reference = np.where(np.isfinite(reference), reference, 0.0)
    separated = np.where(np.isfinite(separated), separated, 0.0)
    hop = max(1, int(round(sample_rate * ENVELOPE_HOP_SEC)))
    frame = max(2 * hop, int(round(sample_rate * ENVELOPE_FRAME_SEC)))
    if reference.size < frame:
        raise ValueError("Waveform is shorter than the envelope frame")
    env_ref = _rms_envelope(reference, frame, hop)
    env_sep = _rms_envelope(separated, frame, hop)
    env_times = (np.arange(env_ref.size) * hop + frame / 2.0) / sample_rate
    if onset_times_sec is None:
        onsets = _detect_attack_onsets(env_times, env_ref)
    else:
        onsets = []
        for value in onset_times_sec:
            onset = _coerce_finite_float(value)
            if onset is not None:
                onsets.append(onset)
    shifts: list[float] = []
    rise_deltas: list[float] = []
    skipped = 0
    for onset in onsets:
        measured_ref = _measure_attack(
            env_ref, env_times, onset, pre_roll_sec, search_sec
        )
        measured_sep = _measure_attack(
            env_sep, env_times, onset, pre_roll_sec, search_sec
        )
        if measured_ref is None or measured_sep is None:
            skipped += 1
            continue
        shifts.append((measured_sep[0] - measured_ref[0]) * 1000.0)
        if measured_ref[1] > 0.0 and measured_sep[1] > 0.0:
            rise_deltas.append(20.0 * math.log10(measured_sep[1] / measured_ref[1]))
    base: dict[str, Any] = {
        "p_centre_shift_median_ms": 0.0,
        "p_centre_shift_p95_ms": 0.0,
        "attack_rise_delta_db": 0.0,
        "n_onsets_requested": len(onsets),
        "n_onsets_measured": len(shifts),
        "n_onsets_skipped": skipped,
        "sample_rate": int(sample_rate),
    }
    if not shifts:
        return base
    shift_array = np.asarray(shifts, dtype=np.float64)
    base["p_centre_shift_median_ms"] = round(float(np.median(shift_array)), 4)
    base["p_centre_shift_p95_ms"] = round(
        float(np.percentile(np.abs(shift_array), 95.0)), 4
    )
    base["attack_rise_delta_db"] = (
        round(float(np.median(rise_deltas)), 4) if rise_deltas else 0.0
    )
    return base
