"""Downbeat-aware beat repair, 4/4 vs. 3/4 odd-meter Viterbi, and harmonic phase lock."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

from src.config import resolve_models_dir
from src.formatting.meter import (
    MAX_GRID_PULSES,
    infer_time_signature_events as infer_time_signature_events,
)
from src.ml.guitar_acoustics import phase_safe_stereo_to_mono

DEFAULT_BEAT_THIS_DIR = resolve_models_dir() / "beat-this"
MAX_BEATS_PER_BAR = 6
TRIPLE_METER_LL_MARGIN = 6.0
HARMONIC_CONFIDENCE_THRESHOLD = 0.70
HARMONIC_PHASE_MARGIN = 0.15


def _local_normal_ibi(
    ibis: np.ndarray, idx: int, median_ibi: float, radius: int = 8
) -> float:
    """Estimate local beat period from nearby normal intervals around ``idx``."""
    lo = max(0, idx - radius)
    hi = min(len(ibis), idx + radius + 1)
    window = ibis[lo:hi]
    normal = window[(window >= 0.65 * median_ibi) & (window <= 1.55 * median_ibi)]
    if normal.size > 0:
        return float(np.median(normal))
    return float(median_ibi)


def repair_beat_times(
    beat_times: Sequence[float],
    *,
    min_bpm: float = 70.0,
    max_bpm: float = 185.0,
) -> list[float]:
    """Repair pulse-octave jumps (0.5x/2x) and 2-4 beat silent dropouts without quantizing notes."""
    cleaned_raw: list[float] = []
    for raw_t in sorted(
        float(t) for t in beat_times if math.isfinite(float(t)) and float(t) >= 0.0
    ):
        if not cleaned_raw or raw_t - cleaned_raw[-1] >= 0.04:
            cleaned_raw.append(raw_t)
    if len(cleaned_raw) < 2:
        return [round(t, 4) for t in cleaned_raw]

    times = list(cleaned_raw)
    ibis = np.diff(np.asarray(times, dtype=np.float64))
    median_ibi = float(np.median(ibis))
    if median_ibi <= 1e-4:
        return [round(t, 4) for t in times]

    if min_bpm > 0.0:
        max_ibi = 60.0 / float(min_bpm)
        subdiv = 1
        while median_ibi / subdiv > max_ibi + 1e-9 and subdiv < 8:
            subdiv *= 2
        if subdiv > 1:
            expanded: list[float] = []
            for idx in range(len(times) - 1):
                t0, t1 = times[idx], times[idx + 1]
                expanded.append(t0)
                span = t1 - t0
                for k in range(1, subdiv):
                    expanded.append(t0 + span * (k / float(subdiv)))
            expanded.append(times[-1])
            times = expanded
            ibis = np.diff(np.asarray(times, dtype=np.float64))
            median_ibi = float(np.median(ibis))

    if max_bpm > 0.0 and median_ibi < 60.0 / float(max_bpm) - 1e-9 and len(times) >= 4:
        times = times[::2]
        ibis = np.diff(np.asarray(times, dtype=np.float64))
        median_ibi = float(np.median(ibis)) if ibis.size > 0 else median_ibi

    # Pass 1: prune local ~2x double-time extra subdivisions.
    pruned: list[float] = [times[0]]
    idx = 0
    while idx + 1 < len(times):
        local_ibi = _local_normal_ibi(ibis, min(idx, len(ibis) - 1), median_ibi)
        d1 = times[idx + 1] - pruned[-1]
        if idx + 2 < len(times):
            d12 = times[idx + 2] - pruned[-1]
            if d1 / local_ibi < 0.62 and 0.72 <= d12 / local_ibi <= 1.32:
                pruned.append(times[idx + 2])
                idx += 2
                continue
        pruned.append(times[idx + 1])
        idx += 1

    if len(pruned) < 2:
        return [round(t, 4) for t in pruned]

    # Pass 2: unify local ~0.5x half-time stretches and fill 2-4 beat silent dropouts.
    pruned_ibis = np.diff(np.asarray(pruned, dtype=np.float64))
    pruned_median = float(np.median(pruned_ibis))
    repaired: list[float] = []
    for i in range(len(pruned) - 1):
        t0 = pruned[i]
        t1 = pruned[i + 1]
        gap = t1 - t0
        local_ibi = _local_normal_ibi(pruned_ibis, i, pruned_median)
        ratio = gap / max(local_ibi, 1e-4)
        repaired.append(t0)
        if 1.70 < ratio < 2.35:
            repaired.append(t0 + 0.5 * gap)
        elif 1.60 < ratio < 4.50:
            n_sub = max(2, min(4, int(round(ratio))))
            for k in range(1, n_sub):
                repaired.append(t0 + gap * (k / float(n_sub)))
    repaired.append(pruned[-1])
    return [round(float(t), 4) for t in repaired]


def _verify_local_checkpoint_sha256(ckpt_path: Path, checkpoint_dir: Path) -> bool:
    """Verify a local checkpoint's SHA-256 against an accompanying manifest if present."""
    manifest_path = checkpoint_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        expected = manifest.get("sha256") or manifest.get(ckpt_path.name)
        if isinstance(expected, str) and len(expected) == 64:
            with ckpt_path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            return actual.lower() == expected.lower()
        return False
    sha_path = checkpoint_dir / f"{ckpt_path.name}.sha256"
    if sha_path.is_file():
        expected = sha_path.read_text(encoding="utf-8").strip().split()[0]
        if len(expected) == 64:
            with ckpt_path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            return actual.lower() == expected.lower()
        return False
    return False


def _find_verified_beat_this_ckpt(checkpoint_dir: Path) -> Path | None:
    """Return the first SHA-256-verified Beat This! checkpoint in ``checkpoint_dir``."""
    if not checkpoint_dir.is_dir():
        return None
    ckpts = sorted(checkpoint_dir.glob("*.ckpt")) + sorted(checkpoint_dir.glob("*.pt"))
    for cand in ckpts:
        if _verify_local_checkpoint_sha256(cand, checkpoint_dir):
            return cand
    return None


def _try_local_beat_this_beats_and_downbeats(
    mono: np.ndarray,
    sr: int,
    checkpoint_dir: Path,
) -> tuple[list[float], list[float]] | None:
    """Extract joint neural (beats, downbeats) using a verified local Beat This! checkpoint."""
    if mono.size < 512 or sr <= 0:
        return None
    verified_ckpt = _find_verified_beat_this_ckpt(checkpoint_dir)
    if verified_ckpt is None:
        return None
    try:
        beat_this_inf = importlib.import_module("beat_this.inference")
        audio2beats_cls = beat_this_inf.Audio2Beats
    except (ImportError, AttributeError):
        return None
    try:
        predictor = audio2beats_cls(
            checkpoint_path=str(verified_ckpt), device="cpu", dbn=False
        )
        beats_arr, downbeats_arr = predictor(mono.astype(np.float32), sr)
        beats_list = [float(t) for t in np.asarray(beats_arr, dtype=np.float64)]
        downbeats_list = [float(t) for t in np.asarray(downbeats_arr, dtype=np.float64)]
        if len(beats_list) < 2:
            return None
        return beats_list, downbeats_list
    except Exception:
        return None


def _try_local_beat_this_activations(
    mono: np.ndarray,
    sr: int,
    beat_times: Sequence[float],
    checkpoint_dir: Path,
) -> np.ndarray | None:
    """Optionally score beat-level downbeat activations using a verified local Beat This! checkpoint."""
    if not beat_times:
        return None
    verified_ckpt = _find_verified_beat_this_ckpt(checkpoint_dir)
    if verified_ckpt is None:
        return None
    try:
        beat_this_inf = importlib.import_module("beat_this.inference")
        audio2frames_cls = beat_this_inf.Audio2Frames
    except ImportError:
        return None
    try:
        predictor = audio2frames_cls(checkpoint_path=str(verified_ckpt), device="cpu")
        _beat_act, downbeat_act = predictor(mono.astype(np.float32), sr)
        if hasattr(downbeat_act, "detach"):
            downbeat_act = downbeat_act.detach().cpu().numpy()
        arr = np.asarray(downbeat_act, dtype=np.float64)
        if arr.size > 0 and (float(np.min(arr)) < 0.0 or float(np.max(arr)) > 1.0):
            arr = 1.0 / (1.0 + np.exp(-np.clip(arr, -20.0, 20.0)))
        fps = 50.0
        probs = np.empty(len(beat_times), dtype=np.float64)
        for idx, t_val in enumerate(beat_times):
            c = int(round(float(t_val) * fps))
            lo = max(0, c - 2)
            hi = min(len(arr), c + 3)
            val = float(np.max(arr[lo:hi])) if hi > lo else 0.25
            probs[idx] = float(np.clip(val, 0.05, 0.95))
        return probs
    except Exception:
        return None


def _robust_z_score(values: np.ndarray) -> tuple[np.ndarray, bool]:
    """Compute a robust z-score and flag whether the feature carries meaningful variance."""
    if values.size < 2:
        return np.zeros_like(values, dtype=np.float64), False
    std = float(np.std(values))
    if std < 1e-5:
        return np.zeros_like(values, dtype=np.float64), False
    med = float(np.median(values))
    q75, q25 = np.percentile(values, [75.0, 25.0])
    iqr_scale = float(q75 - q25) / 1.349
    scale = max(iqr_scale, std, 1e-6)
    return np.clip((values - med) / scale, -3.0, 4.0), True


def compute_downbeat_activations(
    audio: np.ndarray,
    sr: int,
    beat_times: Sequence[float],
    *,
    neural_checkpoint_dir: Path | None = None,
) -> tuple[np.ndarray, str]:
    """Compute per-beat downbeat likelihoods in [0.05, 0.95] from low-band accent + chroma novelty."""
    n_beats = len(beat_times)
    if n_beats == 0:
        return np.zeros(0, dtype=np.float64), "dsp"
    mono = phase_safe_stereo_to_mono(audio)
    if mono.size < 256 or sr <= 0:
        return np.full(n_beats, 0.25, dtype=np.float64), "dsp"

    ckpt_dir = (
        neural_checkpoint_dir
        if neural_checkpoint_dir is not None
        else DEFAULT_BEAT_THIS_DIR
    )
    neural_probs = _try_local_beat_this_activations(mono, sr, beat_times, ckpt_dir)
    if neural_probs is not None:
        return neural_probs, "beat_this"

    # 1. Low-band (<250 Hz) onset accent.
    cutoff = min(250.0, 0.45 * float(sr))
    sos = butter(4, cutoff, btype="low", fs=float(sr), output="sos")
    low = sosfilt(sos, mono.astype(np.float64))
    hop = max(64, int(round(0.010 * sr)))
    win = max(256, int(round(0.025 * sr)))
    n_frames = max(1, 1 + max(0, len(low) - win) // hop)
    low_rms = np.zeros(n_frames, dtype=np.float64)
    for f_idx in range(n_frames):
        s0 = f_idx * hop
        seg = low[s0 : s0 + win]
        if seg.size > 0:
            low_rms[f_idx] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    low_flux = np.maximum(0.0, np.diff(low_rms, prepend=low_rms[0]))
    low_sig = 0.65 * low_flux + 0.35 * low_rms

    low_scores = np.zeros(n_beats, dtype=np.float64)
    half_win_frames = max(1, int(round(0.055 * sr / hop)))
    for i, t_val in enumerate(beat_times):
        center = int(round(float(t_val) * sr / hop))
        lo = max(0, center - half_win_frames)
        hi = min(n_frames, center + half_win_frames + 1)
        if hi > lo:
            low_scores[i] = float(np.max(low_sig[lo:hi]))

    # 2. 12-bin beat-synchronous chroma novelty.
    chroma_hop = 512
    chroma = librosa.feature.chroma_stft(
        y=mono.astype(np.float32), sr=sr, n_fft=2048, hop_length=chroma_hop
    )
    med_ibi = (
        float(np.median(np.diff(np.asarray(beat_times, dtype=np.float64))))
        if n_beats >= 2
        else 0.5
    )
    beat_chroma = np.zeros((n_beats, 12), dtype=np.float64)
    n_cframes = chroma.shape[1]
    for i, t_val in enumerate(beat_times):
        t_next = float(beat_times[i + 1]) if i + 1 < n_beats else float(t_val) + med_ibi
        c0 = max(0, min(n_cframes - 1, int(round(float(t_val) * sr / chroma_hop))))
        c1 = max(c0 + 1, min(n_cframes, int(round(t_next * sr / chroma_hop))))
        vec = np.mean(chroma[:, c0:c1], axis=1, dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            beat_chroma[i] = vec / norm

    chroma_nov = np.zeros(n_beats, dtype=np.float64)
    for i in range(1, n_beats):
        chroma_nov[i] = max(
            0.0, 1.0 - float(np.dot(beat_chroma[i], beat_chroma[i - 1]))
        )
    if n_beats >= 2:
        chroma_nov[0] = float(np.median(chroma_nov[1:]))

    z_low, low_active = _robust_z_score(low_scores)
    z_chroma, chroma_active = _robust_z_score(chroma_nov)

    if low_active and chroma_active:
        z_comb = 0.50 * z_low + 0.50 * z_chroma
    elif low_active:
        z_comb = z_low
    elif chroma_active:
        z_comb = z_chroma
    else:
        return np.full(n_beats, 0.25, dtype=np.float64), "dsp"

    logits = 1.6 * (z_comb - 0.35)
    probs = 1.0 / (1.0 + np.exp(-logits))
    return np.clip(probs, 0.05, 0.95).astype(np.float64), "dsp"


def _build_transition_log_probs(
    base_meter: int,
    *,
    max_beats: int = MAX_BEATS_PER_BAR,
    locked_tail: bool = False,
) -> np.ndarray:
    """Build log-transition matrix T[prev_pos, next_pos] for bar-position Viterbi."""
    neg_inf = -1e12
    trans = np.full((max_beats, max_beats), neg_inf, dtype=np.float64)
    odd_wrap_prior = 0.004
    ext_5_prior = 0.004
    ext_6_prior = 0.002

    for prev in range(max_beats):
        probs: dict[int, float] = {}
        if prev < base_meter - 1:
            if not locked_tail and prev >= 1:
                probs[0] = odd_wrap_prior
                probs[prev + 1] = 1.0 - odd_wrap_prior
            else:
                probs[prev + 1] = 1.0
        elif prev == base_meter - 1:
            if not locked_tail and prev + 1 < max_beats:
                probs[prev + 1] = ext_5_prior
                probs[0] = 1.0 - ext_5_prior
            else:
                probs[0] = 1.0
        else:
            if not locked_tail and prev + 1 < max_beats:
                probs[prev + 1] = ext_6_prior
                probs[0] = 1.0 - ext_6_prior
            else:
                probs[0] = 1.0

        total = sum(probs.values())
        for nxt, p_val in probs.items():
            trans[prev, nxt] = math.log(max(p_val / total, 1e-12))
    return trans


def decode_bar_viterbi(
    downbeat_probs: Sequence[float] | np.ndarray,
    *,
    base_meter: int = 4,
    lock_final_bars: int = 3,
    max_beats_per_bar: int = MAX_BEATS_PER_BAR,
) -> tuple[list[int], float]:
    """Decode per-beat bar positions 0..K-1 with rare odd bars and a final-N-bar meter lock."""
    probs = np.asarray(downbeat_probs, dtype=np.float64)
    n_beats = int(probs.size)
    if n_beats == 0:
        return [], 0.0

    k_states = max(base_meter, int(max_beats_per_bar))
    neg_inf = -1e12
    dp = np.full((n_beats, k_states), neg_inf, dtype=np.float64)
    back = np.zeros((n_beats, k_states), dtype=np.int64)

    p0 = float(np.clip(probs[0], 1e-4, 1.0 - 1e-4))
    log_p0 = math.log(p0)
    log_q0 = math.log(1.0 - p0)
    init_prior = -math.log(float(base_meter))
    for s in range(base_meter):
        dp[0, s] = init_prior + (log_p0 if s == 0 else log_q0)

    t_free = _build_transition_log_probs(
        base_meter, max_beats=k_states, locked_tail=False
    )
    t_lock = _build_transition_log_probs(
        base_meter, max_beats=k_states, locked_tail=True
    )
    lock_start = max(1, n_beats - max(0, int(lock_final_bars)) * base_meter)

    for i in range(1, n_beats):
        p_i = float(np.clip(probs[i], 1e-4, 1.0 - 1e-4))
        em_db = math.log(p_i)
        em_non = math.log(1.0 - p_i)
        t_mat = t_lock if i >= lock_start else t_free
        scores = dp[i - 1][:, np.newaxis] + t_mat
        best_prev = np.argmax(scores, axis=0)
        best_val = scores[best_prev, np.arange(k_states)]
        emissions = np.full(k_states, em_non, dtype=np.float64)
        emissions[0] = em_db
        dp[i] = best_val + emissions
        back[i] = best_prev

    end_state = int(np.argmax(dp[n_beats - 1]))
    total_ll = float(dp[n_beats - 1, end_state])
    states = [0] * n_beats
    states[n_beats - 1] = end_state
    for i in range(n_beats - 1, 0, -1):
        states[i - 1] = int(back[i, states[i]])
    return states, total_ll


def _compute_downbeat_confidence(
    downbeat_probs: np.ndarray,
    states: Sequence[int],
    base_meter: int,
) -> float:
    """Estimate downbeat confidence in [0.0, 1.0] from decoded downbeat separation and phase margin."""
    if downbeat_probs.size == 0 or not states:
        return 0.0
    st = np.asarray(states, dtype=np.int64)
    db_mask = st == 0
    if not np.any(db_mask) or np.all(db_mask):
        return 0.0
    mean_db = float(np.mean(downbeat_probs[db_mask]))
    mean_non = float(np.mean(downbeat_probs[~db_mask]))
    sep = max(0.0, mean_db - mean_non)

    phase_means = [
        float(np.mean(downbeat_probs[st == p])) if np.any(st == p) else 0.0
        for p in range(base_meter)
    ]
    sorted_phases = sorted(phase_means, reverse=True)
    best_p = sorted_phases[0]
    second_p = sorted_phases[1] if len(sorted_phases) > 1 else 0.0
    phase_margin = (best_p - second_p) / max(best_p, 1e-6) if best_p > 1e-6 else 0.0

    raw_conf = 0.55 * (sep / max(mean_db + 0.10, 0.25)) + 0.45 * phase_margin
    return round(float(np.clip(raw_conf, 0.0, 1.0)), 4)


def _extract_note_time_midi(note: Any) -> tuple[float, int] | None:
    """Normalize a note dict or tuple into ``(time_sec, midi_pitch)``."""
    if isinstance(note, dict):
        t_raw = note.get("t", note.get("time"))
        m_raw = note.get("midi", note.get("pitch"))
        if t_raw is None or m_raw is None:
            return None
        return float(t_raw), int(m_raw)
    if isinstance(note, (tuple, list)):
        if len(note) == 2:
            return float(note[0]), int(note[1])
        if len(note) >= 3:
            return float(note[0]), int(note[2])
    return None


def apply_harmonic_phase_lock(
    beat_times: Sequence[float],
    states: list[int],
    notes: Sequence[Any] | None,
    *,
    base_meter: int = 4,
    downbeat_confidence: float = 0.0,
    confidence_threshold: float = HARMONIC_CONFIDENCE_THRESHOLD,
    phase_margin: float = HARMONIC_PHASE_MARGIN,
) -> tuple[list[int], bool, int]:
    """Rotate bar starts to the dominant harmonic/root-change beat phase when audio confidence is low."""
    if (
        downbeat_confidence >= confidence_threshold
        or not notes
        or len(beat_times) < 2 * base_meter
        or len(states) != len(beat_times)
    ):
        return list(states), False, 0

    parsed_notes = [
        item for item in (_extract_note_time_midi(n) for n in notes) if item is not None
    ]
    if len(parsed_notes) < 2:
        return list(states), False, 0

    times = np.asarray(beat_times, dtype=np.float64)
    med_ibi = float(np.median(np.diff(times)))
    n_beats = len(times)
    beat_roots: list[int | None] = [None] * n_beats

    for i in range(n_beats):
        t0 = float(times[i])
        t1 = float(times[i + 1]) if i + 1 < n_beats else t0 + med_ibi
        ibi = max(0.05, t1 - t0)
        lo = t0 - 0.15 * ibi
        hi = t1 - 0.15 * ibi
        pitches = [m for t_n, m in parsed_notes if lo <= t_n < hi]
        if pitches:
            beat_roots[i] = min(pitches) % 12

    phase_changes: list[list[float]] = [[] for _ in range(base_meter)]
    for i in range(1, n_beats):
        if beat_roots[i] is not None and beat_roots[i - 1] is not None:
            phase = states[i] % base_meter
            phase_changes[phase].append(
                1.0 if beat_roots[i] != beat_roots[i - 1] else 0.0
            )

    rates = [
        (float(np.mean(vals)) if len(vals) >= 2 else 0.0) for vals in phase_changes
    ]
    best_phase = int(np.argmax(rates))
    best_rate = rates[best_phase]
    second_rate = max(
        (rates[p] for p in range(base_meter) if p != best_phase), default=0.0
    )
    if best_phase == 0 or (best_rate - second_rate) < phase_margin:
        return list(states), False, 0

    # Shift downbeat positions forward by ``best_phase`` beats, leaving leading beats as pickup.
    downbeat_indices = [i for i, st in enumerate(states) if st == 0]
    shifted_dbs = {
        idx + best_phase for idx in downbeat_indices if idx + best_phase < n_beats
    }
    if not shifted_dbs:
        return list(states), False, 0

    first_db = min(shifted_dbs)
    while first_db - base_meter >= 0:
        first_db -= base_meter
        shifted_dbs.add(first_db)
    rotated: list[int] = [0] * n_beats
    for i in range(first_db):
        rotated[i] = (base_meter - (first_db - i)) % base_meter
        if rotated[i] == 0:
            rotated[i] = max(1, base_meter - 1)
    pos = 0
    for i in range(first_db, n_beats):
        if i in shifted_dbs:
            pos = 0
        else:
            pos += 1
        rotated[i] = pos
    return rotated, True, best_phase


def build_feedback_beats_from_states(
    beat_times: Sequence[float],
    states: Sequence[int],
) -> list[dict[str, float | int]]:
    """Convert beat timestamps and Viterbi bar-position states into 1-indexed FeedBack beats."""
    grid: list[dict[str, float | int]] = []
    measure = 1
    for t_val, st in zip(beat_times, states):
        if int(st) == 0:
            grid.append({"time": round(float(t_val), 4), "measure": measure})
            measure += 1
        else:
            grid.append({"time": round(float(t_val), 4), "measure": -1})
    return grid


def _confirmed_bar_states(
    grid: list[float],
    downbeats: Sequence[float],
    origin: float,
    limit: int = MAX_BEATS_PER_BAR,
) -> tuple[list[int], int]:
    """Use a complete confirmed list of bar starts, including a possible pickup."""
    indices = {round(t + origin, 4): i for i, t in enumerate(grid)}
    starts = [indices.get(round(t, 4), -1) for t in downbeats]
    spans = [b - a for a, b in zip(starts, starts[1:])]
    if (
        len(starts) < 2
        or starts[0] < 0
        or starts[0] >= limit
        or any(not 2 <= span <= limit for span in spans)
        or len(grid) - starts[-1] > limit
    ):
        raise ValueError("Locked downbeats require consecutive bars on the pulse grid")
    base = max(range(2, limit + 1), key=spans.count)
    pickup_end = max(base, starts[0] + 1)
    states = list(range(pickup_end - starts[0], pickup_end))
    for span in [*spans, len(grid) - starts[-1]]:
        states.extend(range(span))
    return states, base


def track_beats_and_meter(
    audio: np.ndarray,
    sr: int,
    *,
    raw_beat_times: Sequence[float] | None = None,
    lock_pulse: bool = False,
    locked_downbeats: Sequence[float] | None = None,
    locked_beat_unit: int = 4,
    fallback_beat_times: Sequence[float] | None = None,
    notes: Sequence[Any] | None = None,
    duration: float = 0.0,
    origin: float = 0.0,
    min_bpm: float = 70.0,
    max_bpm: float = 185.0,
    lock_final_bars: int = 3,
    neural_checkpoint_dir: Path | None = None,
) -> tuple[list[dict[str, float | int]], dict[str, Any]]:
    """Track beats, repair pulse-octave/dropouts, decode 4/4 vs. 3/4 odd-meter bars, and lock phase.

    Emits FeedBack-compatible ``[{"time": float, "measure": int}]`` dicts directly without
    modifying any guitar/bass note timestamps. When lock_pulse is enabled,
    locked_downbeats supplies confirmed bar starts in song seconds.
    Use locked_beat_unit=8 to count eighth notes.
    """
    if lock_pulse and raw_beat_times is None:
        raise ValueError("Locked pulse requires explicit increasing beat timestamps")
    if locked_downbeats is not None and not lock_pulse:
        raise ValueError("Locked downbeats require a locked pulse")
    if locked_beat_unit != 4 and (locked_beat_unit != 8 or locked_downbeats is None):
        raise ValueError("Locked beat unit must be 4 or 8 with confirmed bars")
    mono = phase_safe_stereo_to_mono(audio)
    audio_dur = float(len(mono)) / float(sr) if sr > 0 and mono.size > 0 else 0.0
    total_dur = max(float(duration), audio_dur)
    ckpt_dir = (
        neural_checkpoint_dir
        if neural_checkpoint_dir is not None
        else DEFAULT_BEAT_THIS_DIR
    )
    neural_downbeats_local: list[float] | None = None
    eff_min_bpm = float(min_bpm)

    if raw_beat_times is None:
        joint_neural = _try_local_beat_this_beats_and_downbeats(mono, sr, ckpt_dir)
        if joint_neural is not None:
            raw_local, neural_downbeats_local = joint_neural
            eff_min_bpm = min(eff_min_bpm, 58.0)
        elif fallback_beat_times is not None:
            raw_local = [float(t) - float(origin) for t in fallback_beat_times]
        elif mono.size >= 512 and sr > 0:
            target_sr = 22050
            y_track = (
                librosa.resample(mono, orig_sr=sr, target_sr=target_sr)
                if sr != target_sr
                else mono
            )
            _tempo, frames = librosa.beat.beat_track(
                y=y_track.astype(np.float32), sr=target_sr, hop_length=128
            )
            raw_local = [
                float(t)
                for t in librosa.frames_to_time(frames, sr=target_sr, hop_length=128)
            ]
        else:
            raw_local = []
    else:
        raw_local = [float(t) - float(origin) for t in raw_beat_times]

    if lock_pulse:
        if (
            raw_beat_times is None
            or len(raw_local) < 2
            or any(not math.isfinite(t) or t < 0 for t in raw_local)
            or any(b - a < 0.0001 for a, b in zip(raw_local, raw_local[1:]))
        ):
            raise ValueError(
                "Locked pulse requires explicit increasing beat timestamps"
            )
        repaired_local = list(raw_local)
    else:
        repaired_local = repair_beat_times(
            raw_local, min_bpm=eff_min_bpm, max_bpm=max_bpm
        )
    fallback_grid = not repaired_local
    observed = {round(t, 4) for t in raw_local if math.isfinite(t)}
    repaired_count = len(repaired_local)
    if not repaired_local and total_dur > 0.0:
        step = 0.5
        cur = 0.0
        while cur <= total_dur + 1e-6:
            repaired_local.append(round(cur, 4))
            cur += step

    if len(repaired_local) >= 2:
        med_ibi = float(
            np.median(np.diff(np.asarray(repaired_local, dtype=np.float64)))
        )
        estimated_bpm = round(60.0 / max(med_ibi, 1e-4), 2)
    else:
        med_ibi = 0.5
        estimated_bpm = 120.0

    # Pad trailing beats up to duration if audio continues beyond last tracked beat.
    if (
        not lock_pulse
        and repaired_local
        and total_dur > 0.0
        and repaired_local[-1] + med_ibi < total_dur
    ):
        cur = repaired_local[-1] + med_ibi
        while cur <= total_dur + med_ibi * 0.25:
            repaired_local.append(round(cur, 4))
            cur += med_ibi

    if neural_downbeats_local is not None and repaired_local:
        db_arr = np.asarray(neural_downbeats_local, dtype=np.float64)
        tol = max(0.045, min(0.12, med_ibi * 0.28))
        downbeat_probs = np.full(len(repaired_local), 0.08, dtype=np.float64)
        if db_arr.size > 0:
            for b_idx, t_b in enumerate(repaired_local):
                if float(np.min(np.abs(db_arr - float(t_b)))) <= tol:
                    downbeat_probs[b_idx] = 0.92
        backend = "beat_this"
    else:
        downbeat_probs, backend = compute_downbeat_activations(
            mono,
            sr,
            repaired_local,
            neural_checkpoint_dir=neural_checkpoint_dir,
        )

    states_4, ll_4 = decode_bar_viterbi(
        downbeat_probs,
        base_meter=4,
        lock_final_bars=lock_final_bars,
    )
    states_3, ll_3 = decode_bar_viterbi(
        downbeat_probs,
        base_meter=3,
        lock_final_bars=lock_final_bars,
    )

    if locked_downbeats is not None:
        states, base_meter = _confirmed_bar_states(
            repaired_local,
            locked_downbeats,
            origin,
            MAX_GRID_PULSES if locked_beat_unit == 8 else MAX_BEATS_PER_BAR,
        )
        estimated_bpm = round(estimated_bpm * 4 / locked_beat_unit, 2)
    elif ll_3 - ll_4 >= TRIPLE_METER_LL_MARGIN:
        base_meter = 3
        states = states_3
    else:
        base_meter = 4
        states = states_4

    downbeat_conf = _compute_downbeat_confidence(downbeat_probs, states, base_meter)

    # Notes passed in may be in song-time (with origin); convert to local time for phase lock.
    local_notes: list[tuple[float, int]] | None = None
    if notes and locked_downbeats is None:
        parsed = [
            item
            for item in (_extract_note_time_midi(n) for n in notes)
            if item is not None
        ]
        if parsed:
            local_notes = [(t_n - float(origin), m_n) for t_n, m_n in parsed]

    states, phase_locked, phase_shift = apply_harmonic_phase_lock(
        repaired_local,
        states,
        local_notes,
        base_meter=base_meter,
        downbeat_confidence=downbeat_conf,
    )

    global_times = [round(t + float(origin), 4) for t in repaired_local]
    beats = build_feedback_beats_from_states(global_times, states)
    odd_bars, ts_events = infer_time_signature_events(
        beats,
        base_meter=base_meter,
        beat_unit=locked_beat_unit,
        carry_tail=locked_downbeats is not None,
    )

    meter_map: dict[str, Any] = {
        "base_meter": base_meter,
        "estimated_bpm": estimated_bpm,
        "pulse_locked": lock_pulse,
        "bars_locked": locked_downbeats is not None,
        "downbeat_scores": [round(float(v), 6) for v in downbeat_probs],
        "raw_beats": [
            round(t + float(origin), 4) for t in raw_local if math.isfinite(t)
        ],
        "pulse_origin": [
            "fallback"
            if fallback_grid
            else "padded"
            if index >= repaired_count
            else "confirmed"
            if lock_pulse
            else "observed"
            if round(t, 4) in observed
            else "interpolated"
            for index, t in enumerate(repaired_local)
        ],
        "downbeat_confidence": downbeat_conf,
        "ll_4_4": round(ll_4, 4),
        "ll_3_4": round(ll_3, 4),
        "odd_bars": odd_bars,
        "time_signature_events": ts_events,
        "phase_locked_by_harmony": phase_locked,
        "harmonic_phase_shift": phase_shift,
        "downbeat_backend": backend,
    }
    return beats, meter_map
