"""Guitar articulation and technique detection (bends, slides, hammer-ons, vibrato)."""

from __future__ import annotations

from src.ml.guitar_acoustics import phase_safe_stereo_to_mono

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.ml.guitar_acoustics import (
    STANDARD_OPEN_MIDI,
    _as_channels_first,
    _cqt_and_flux_note_metrics,
    _power_rfft_spectrum,
    compute_stereo_cqt_and_flux,
)
from src.ml.tab_note_acoustics import (
    _note_dur,
    _note_fret,
    _note_pitch,
    _note_string,
    _note_time,
    annotate_note_acoustics,
    extract_note_temporal_sequence,
)

logger = logging.getLogger(__name__)


def supports_tick_legato(
    db: np.ndarray,
    hop_sec: float,
    previous_pitch: int,
    pitch: int,
    previous_onset: float,
    onset: float,
    previous_duration: float,
    attack_rise_db: float,
    flux_ratio: float,
    placeholder_duration: float = 0.03,
) -> bool:
    """Screen a stored short tick for audible carry into a weakly attacked note."""
    interval = onset - previous_onset
    if not (
        abs(previous_duration - placeholder_duration) <= 0.001
        and interval - previous_duration > 0.055
        and interval <= 0.45
        and attack_rise_db < 2.5
        and flux_ratio < 2.2
    ):
        return False
    lower, upper = previous_pitch - 36, pitch - 36
    if not (0 <= lower < db.shape[0] and 0 <= upper < db.shape[0]):
        return False
    edges = [
        round(t / hop_sec)
        for t in (
            previous_onset + 0.012,
            onset - 0.058,
            onset - 0.018,
            onset + 0.015,
            onset + 0.065,
        )
    ]
    start, before, near, after, end = edges
    if not 0 <= start < before < near < after < end <= db.shape[1]:
        return False
    peak = float(np.percentile(db[lower, start:before], 75))
    tail = float(np.median(db[lower, before:near]))
    destination_before = float(np.median(db[upper, before:near]))
    destination_after = float(np.median(db[upper, after:end]))
    return (
        tail >= max(-40.0, peak - 12.0)
        and destination_after >= -38.0
        and destination_after - destination_before >= 2.0
    )


def _simplify_bend_curve(
    times: np.ndarray,
    values: np.ndarray,
    note_start: float,
    note_end: float,
    max_points: int = 8,
) -> list[dict[str, float]]:
    """Reduce a continuous semitone bend trajectory to <= max_points strictly increasing points."""
    if len(times) < 2 or note_end <= note_start + 0.002:
        return []
    clipped_vals = np.clip(values.astype(np.float64), 0.0, 4.5)
    peak_idx = int(np.argmax(clipped_vals))
    key_indices = {0, peak_idx, len(times) - 1}
    # Add inflection/hold/release points via iterative max-deviation selection
    while len(key_indices) < max_points:
        sorted_idx = sorted(key_indices)
        best_i = -1
        best_err = 0.12
        for a, b in zip(sorted_idx, sorted_idx[1:]):
            if b - a <= 1:
                continue
            dt = float(times[b] - times[a])
            if dt <= 1e-6:
                continue
            frac = (times[a + 1 : b] - times[a]) / dt
            interp = clipped_vals[a] + frac * (clipped_vals[b] - clipped_vals[a])
            errs = np.abs(clipped_vals[a + 1 : b] - interp)
            local_k = int(np.argmax(errs))
            if float(errs[local_k]) > best_err:
                best_err = float(errs[local_k])
                best_i = a + 1 + local_k
        if best_i < 0:
            break
        key_indices.add(best_i)

    points: list[dict[str, float]] = []
    for idx in sorted(key_indices):
        pt_t = round(
            max(note_start, min(note_end, float(times[idx]))),
            4,
        )
        pt_v = round(float(clipped_vals[idx]), 2)
        if points and pt_t <= points[-1]["t"]:
            continue
        points.append({"t": pt_t, "v": pt_v})
    return points


def supports_acoustic_pitch_bridge_legato(
    db: np.ndarray,
    hop_sec: float,
    audio: np.ndarray,
    sample_rate: int,
    prev_midi: int,
    prev_t_loc: float,
    cur_t_loc: float,
    flux_ratio: float,
) -> bool:
    """Acoustic pitch-bridge + HF pick-transient discriminator for HOPO legato."""
    ioi = cur_t_loc - prev_t_loc
    if not (0.035 <= ioi <= 0.28):
        return False
    prev_bin = prev_midi - 36
    if not (0 <= prev_bin < db.shape[0]):
        return False
    post0 = max(0, int(round((prev_t_loc + 0.015) / hop_sec)))
    post1 = min(db.shape[1], max(post0 + 1, int(round((prev_t_loc + 0.065) / hop_sec))))
    pre0 = max(0, int(round((cur_t_loc - 0.035) / hop_sec)))
    pre1 = min(db.shape[1], max(pre0 + 1, int(round((cur_t_loc - 0.008) / hop_sec))))
    if post1 <= post0 or pre1 <= pre0:
        return False
    prev_post_db = float(np.max(db[prev_bin, post0:post1]))
    bridge_db = float(np.max(db[prev_bin, pre0:pre1]))
    if bridge_db < prev_post_db - 10.0:
        return False
    ch_audio = _as_channels_first(audio)
    n_samp = ch_audio.shape[1]
    a0 = max(0, int(round((cur_t_loc - 0.008) * sample_rate)))
    a1 = min(n_samp, int(round((cur_t_loc + 0.018) * sample_rate)))
    b0 = max(0, int(round((cur_t_loc - 0.035) * sample_rate)))
    b1 = min(n_samp, int(round((cur_t_loc - 0.008) * sample_rate)))
    if a1 - a0 < 64 or b1 - b0 < 64:
        return False
    win_a = np.hanning(a1 - a0).astype(np.float32)
    win_b = np.hanning(b1 - b0).astype(np.float32)
    spec_a = _power_rfft_spectrum(ch_audio[:, a0:a1], win_a)
    spec_b = _power_rfft_spectrum(ch_audio[:, b0:b1], win_b)
    fa = np.fft.rfftfreq(a1 - a0, d=1.0 / float(sample_rate))
    fb = np.fft.rfftfreq(b1 - b0, d=1.0 / float(sample_rate))
    hi_limit = min(8000.0, sample_rate * 0.48)
    ma = (fa >= 2500.0) & (fa <= hi_limit)
    mb = (fb >= 2500.0) & (fb <= hi_limit)
    if not np.any(ma) or not np.any(mb):
        return True
    hf_a = float(np.mean(spec_a[ma]))
    hf_b = float(np.mean(spec_b[mb]))
    peak_a = float(np.max(spec_a)) + 1e-12
    if hf_a < 0.015 * peak_a:
        return True
    hf_transient_db = 20.0 * math.log10((hf_a + 1e-12) / (hf_b + 1e-12))
    return hf_transient_db < 5.0


def annotate_pre_viterbi_technique_cues(
    notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    origin_sec: float = 0.0,
) -> list[dict[str, Any]]:
    """Annotate string-agnostic acoustic bend, gliss, and legato cues before Viterbi."""
    if not notes or audio.size == 0:
        return [dict(n) for n in notes]

    local_notes = [dict(n, t=max(0.0, _note_time(n) - origin_sec)) for n in notes]
    annotated_local = annotate_note_acoustics(
        local_notes, audio, sample_rate, open_midi=open_midi
    )
    annotated: list[dict[str, Any]] = []
    for orig, ann in zip(notes, annotated_local):
        merged = dict(ann)
        merged["t"] = _note_time(orig)
        if "time" in orig:
            merged["time"] = float(orig["time"])
        annotated.append(merged)

    db, flux, hop_sec = compute_stereo_cqt_and_flux(audio, sample_rate)
    ordered = sorted(
        annotated,
        key=lambda x: (_note_time(x), _note_pitch(x, open_midi)),
    )

    cluster_sizes: list[int] = [1] * len(ordered)
    i = 0
    while i < len(ordered):
        j = i + 1
        while (
            j < len(ordered)
            and abs(_note_time(ordered[j]) - _note_time(ordered[i])) <= 0.020
        ):
            j += 1
        sz = j - i
        for k in range(i, j):
            cluster_sizes[k] = sz
        i = j

    for idx, n in enumerate(ordered):
        t = _note_time(n)
        t_loc = max(0.0, t - origin_sec)
        d = _note_dur(n)
        p = _note_pitch(n, open_midi)
        ndb, _spk, _cr, fr = _cqt_and_flux_note_metrics(db, flux, hop_sec, t_loc, d, p)
        atk = float(n.get("attack_rise_db", 0.0))

        b = p - 36
        has_upper_neighbor = any(
            m is not n
            and _note_pitch(m, open_midi) in (p + 1, p + 2)
            and _note_time(m) <= t + min(d, 0.45)
            and (_note_time(m) + _note_dur(m)) >= t - 0.03
            for m in ordered
        )
        if (
            cluster_sizes[idx] == 1
            and d >= 0.22
            and 2 <= b < db.shape[0] - 3
            and not has_upper_neighbor
        ):
            upper_bins = min(4, db.shape[0] - 1 - b)
            f_start = max(0, int(round((t_loc + 0.03) / hop_sec)))
            f_end = min(db.shape[1], int(round((t_loc + min(d, 1.20)) / hop_sec)))
            if f_end - f_start >= 10:
                patch = np.power(
                    10.0, db[b - 1 : b + upper_bins + 1, f_start:f_end] / 20.0
                )
                offsets = np.arange(-1, upper_bins + 1, dtype=np.float32)
                ridge = np.zeros(patch.shape[1], dtype=np.float32)
                for col_i in range(patch.shape[1]):
                    col = patch[:, col_i]
                    pk = int(np.argmax(col))
                    lo_k = max(0, pk - 1)
                    hi_k = min(patch.shape[0], pk + 2)
                    w = col[lo_k:hi_k]
                    ridge[col_i] = float(
                        np.sum(w * offsets[lo_k:hi_k]) / (np.sum(w) + 1e-8)
                    )
                base_off = float(np.median(ridge[: max(1, min(3, len(ridge)))]))
                peak_shift = float(np.max(np.maximum(0.0, ridge - base_off)[2:]))
                if peak_shift >= 0.60:
                    n["_acoustic_bend"] = True
                    n["_acoustic_bend_shift"] = round(peak_shift, 3)

        if idx > 0 and cluster_sizes[idx] == 1 and cluster_sizes[idx - 1] == 1:
            prev = ordered[idx - 1]
            p_prev = _note_pitch(prev, open_midi)
            dp = p - p_prev
            prev_end = _note_time(prev) + _note_dur(prev)
            gap = t - prev_end
            if 1 <= abs(dp) <= 5 and -0.02 <= gap <= 0.055:
                mid_bins = [
                    bm - 36
                    for bm in range(min(p_prev, p) + 1, max(p_prev, p))
                    if 0 <= bm - 36 < db.shape[0]
                ]
                tr_f0 = max(
                    0,
                    int(round((max(0.0, prev_end - origin_sec) - 0.030) / hop_sec)),
                )
                tr_f1 = min(
                    db.shape[1],
                    max(tr_f0 + 2, int(round((t_loc + 0.025) / hop_sec))),
                )
                gliss_rel_db = -20.0
                if mid_bins and tr_f1 > tr_f0:
                    bridge_db = float(np.max(db[mid_bins, tr_f0:tr_f1]))
                    gliss_rel_db = bridge_db - ndb
                if abs(dp) >= 2 and gliss_rel_db >= -8.5 and fr < 2.8:
                    n["_acoustic_gliss_from_pitch"] = p_prev
                elif (fr < 2.2 and atk < 2.6) or supports_acoustic_pitch_bridge_legato(
                    db,
                    hop_sec,
                    audio,
                    sample_rate,
                    p_prev,
                    max(0.0, _note_time(prev) - origin_sec),
                    t_loc,
                    fr,
                ):
                    n["_acoustic_legato_from_pitch"] = p_prev

    return ordered


def _resample_to_temporal_rate(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Mono-mix and resample stems to the 22.05 kHz temporal-frame contract rate."""
    import librosa

    if audio.ndim == 2:
        channels = audio if audio.shape[0] <= audio.shape[1] else audio.T
        mono = phase_safe_stereo_to_mono(channels)
    else:
        mono = audio
    mono = np.asarray(mono, dtype=np.float32)
    if int(sample_rate) != 22050:
        mono = librosa.resample(mono, orig_sr=int(sample_rate), target_sr=22050)
    return np.asarray(mono, dtype=np.float32)


def _resolve_technique_backend(
    technique_head_path: Path | None,
    enable_neural_head: bool,
) -> tuple[Any, Any, dict[str, float], str]:
    """Resolve the technique backend: temporal checkpoint, JSON MLP, or DSP rules.

    An explicit ``.pt``/``.safetensors`` path always loads the temporal
    Conv1D-BiGRU head and raises when it cannot be read. JSON paths select the JSON head directly. Missing default weights use DSP rules.

    Returns:
        ``(temporal_head, json_head, thresholds, backend_name)``.

    Raises:
        ValueError: If an explicitly requested checkpoint cannot be loaded.
    """
    if not enable_neural_head:
        return None, None, {}, "dsp_rules"
    from src.ml.neural_guitar_heads import (
        DEFAULT_TECHNIQUE_HEAD_PATH,
        load_technique_head_if_available,
    )
    from src.ml.temporal_technique_head import (
        load_temporal_technique_head,
    )

    target = (
        Path(technique_head_path)
        if technique_head_path is not None
        else DEFAULT_TECHNIQUE_HEAD_PATH
    )
    if target.suffix.lower() in {".pt", ".safetensors"}:
        try:
            temporal = load_temporal_technique_head(target)
        except Exception as exc:
            raise ValueError(
                f"Cannot load technique head: {technique_head_path}"
            ) from exc
        if temporal.latent_dim is not None:
            raise ValueError("Temporal fusion requires verified MuScriptor latents")
        return temporal, None, dict(temporal.thresholds), "temporal"
    json_head = load_technique_head_if_available(technique_head_path)
    if technique_head_path is not None and json_head is None:
        raise ValueError(f"Cannot load technique head: {technique_head_path}")
    if json_head is None:
        return None, None, {}, "dsp_rules"
    return None, json_head, dict(json_head.thresholds), "json_mlp"


def detect_guitar_techniques(
    notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    origin_sec: float = 0.0,
    *,
    tick_legato: bool = False,
    legato_placeholder_duration: float = 0.03,
    enable_pitch_bridge_legato: bool = False,
    enable_neural_head: bool = True,
    technique_head_path: Path | None = None,
    head_receipt: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Tag hammer-on, pull-off, slide, bend, vibrato, and palm-mute articulations."""
    if not notes or audio.size == 0:
        return [dict(n) for n in notes], {
            "hammer_on": 0,
            "pull_off": 0,
            "slide": 0,
            "bend": 0,
            "vibrato": 0,
            "palm_mute": 0,
        }

    local_notes = [dict(n, t=max(0.0, _note_time(n) - origin_sec)) for n in notes]
    annotated_local = annotate_note_acoustics(
        local_notes, audio, sample_rate, open_midi=open_midi
    )
    annotated = []
    for orig, ann in zip(notes, annotated_local):
        merged = dict(ann)
        merged["t"] = _note_time(orig)
        if "time" in orig:
            merged["time"] = float(orig["time"])
        annotated.append(merged)
    db, flux, hop_sec = compute_stereo_cqt_and_flux(audio, sample_rate)
    ordered = sorted(
        (dict(n) for n in annotated),
        key=lambda x: (_note_time(x), _note_string(x), _note_fret(x)),
    )
    counts = {
        "hammer_on": 0,
        "pull_off": 0,
        "slide": 0,
        "bend": 0,
        "vibrato": 0,
        "palm_mute": 0,
    }
    prev_by_string: dict[int, dict[str, Any]] = {}
    from src.ml.neural_guitar_heads import (
        FEATURE_NAMES_V2,
        _HARMONIC_NODE_FRETS as HARMONIC_NODE_FRETS,
        extract_note_spectral_cepstral_features,
        extract_note_technique_feature_vector,
    )

    from src.models.crnn_contract import file_sha256

    digest = (
        file_sha256(technique_head_path)
        if technique_head_path and enable_neural_head and technique_head_path.is_file()
        else None
    )
    temporal_head, tech_head, head_thresholds, _backend = _resolve_technique_backend(
        technique_head_path, enable_neural_head
    )
    if head_receipt is not None and technique_head_path and digest:
        if file_sha256(technique_head_path) != digest:
            raise ValueError("Technique checkpoint changed while loading")
        head_receipt.update(
            path=str(technique_head_path.resolve()), backend=_backend, sha256=digest
        )
    audio_22k: np.ndarray | None = None
    if temporal_head is not None:
        audio_22k = _resample_to_temporal_rate(audio, sample_rate)

    for n_idx, n in enumerate(ordered):
        t = _note_time(n)
        t_loc = max(0.0, t - origin_sec)
        d = _note_dur(n)
        s = _note_string(n)
        f = _note_fret(n)
        p = _note_pitch(n, open_midi)
        ndb, _spk, _cr, fr = _cqt_and_flux_note_metrics(db, flux, hop_sec, t_loc, d, p)
        techs = list(n.get("techniques", []))
        atk = float(n.get("attack_rise_db", 0.0))
        h1_db = float(n.get("h1_db", -90.0))
        hf_db = float(n.get("hf_db", -90.0))

        prev = prev_by_string.get(s)
        has_prev = prev is not None and f > 0
        gap = 0.25
        df = 0
        prev_dur = 0.5
        gliss_rel_db = -20.0
        if prev is not None and f > 0:
            prev_dur = _note_dur(prev)
            prev_end = _note_time(prev) + prev_dur
            gap = t - prev_end
            df = f - _note_fret(prev)
            p_prev = _note_pitch(prev, open_midi)
            mid_bins = [
                bm - 36
                for bm in range(min(p_prev, p) + 1, max(p_prev, p))
                if 0 <= bm - 36 < db.shape[0]
            ]
            tr_f0 = max(
                0,
                int(round((max(0.0, prev_end - origin_sec) - 0.030) / hop_sec)),
            )
            tr_f1 = min(
                db.shape[1],
                max(tr_f0 + 2, int(round((t_loc + 0.025) / hop_sec))),
            )
            has_gliss_bridge = False
            if mid_bins and tr_f1 > tr_f0:
                bridge_db = float(np.max(db[mid_bins, tr_f0:tr_f1]))
                gliss_rel_db = bridge_db - ndb
                has_gliss_bridge = gliss_rel_db >= -9.0

        b = p - 36
        has_upper_semitone_neighbor = any(
            m is not n
            and _note_pitch(m, open_midi) in (p + 1, p + 2)
            and _note_time(m) <= t + min(d, 0.45)
            and (_note_time(m) + _note_dur(m)) >= t - 0.03
            for m in ordered
        )
        peak_shift = 0.0
        centroid_std = 0.0
        bend_times_arr: np.ndarray | None = None
        bend_curve_arr: np.ndarray | None = None
        if d >= 0.22 and 2 <= b < db.shape[0] - 3 and not has_upper_semitone_neighbor:
            upper_bins = min(5, db.shape[0] - 1 - b)
            f_start = max(0, int(round((t_loc + 0.03) / hop_sec)))
            f_end = min(db.shape[1], int(round((t_loc + min(d, 1.50)) / hop_sec)))
            if f_end - f_start >= 10:
                patch_vib = np.power(
                    10.0,
                    db[
                        b - 1 : b + 3,
                        f_start : min(f_end, f_start + int(round(0.42 / hop_sec)) + 1),
                    ]
                    / 20.0,
                )
                offsets_vib = np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float32)[:, None]
                centroid = np.sum(patch_vib * offsets_vib, axis=0) / (
                    np.sum(patch_vib, axis=0) + 1e-8
                )
                centroid_std = float(np.std(centroid))

                patch_bend = np.power(
                    10.0, db[b - 1 : b + upper_bins + 1, f_start:f_end] / 20.0
                )
                n_b_bins, n_b_frames = patch_bend.shape
                offsets_bend = np.arange(-1, upper_bins + 1, dtype=np.float32)
                ridge = np.zeros(n_b_frames, dtype=np.float32)
                for j in range(n_b_frames):
                    col = patch_bend[:, j]
                    pk = int(np.argmax(col))
                    lo_k = max(0, pk - 1)
                    hi_k = min(n_b_bins, pk + 2)
                    w = col[lo_k:hi_k]
                    ridge[j] = float(
                        np.sum(w * offsets_bend[lo_k:hi_k]) / (np.sum(w) + 1e-8)
                    )
                base_offset = float(np.median(ridge[: max(1, min(3, n_b_frames))]))
                bend_curve_arr = np.maximum(0.0, ridge - base_offset)
                bend_times_arr = t + (
                    np.arange(f_start, f_end, dtype=np.float64) * hop_sec - t_loc
                )
                peak_shift = float(np.max(bend_curve_arr[2:]))

        head_probs: dict[str, float] | None = None
        if tech_head is not None:
            spec_feats = (
                extract_note_spectral_cepstral_features(audio, sample_rate, t_loc, d, f)
                if len(tech_head.means) == len(FEATURE_NAMES_V2)
                else None
            )
            feat_vec = extract_note_technique_feature_vector(
                string_idx=s,
                fret=f,
                duration=d,
                ndb=ndb,
                flux_ratio=fr,
                attack_rise_db=atk,
                h1_db=h1_db,
                hf_db=hf_db,
                has_prev_same_string=has_prev,
                gap_sec=gap,
                df=df,
                prev_dur=prev_dur,
                gliss_bridge_rel_db=gliss_rel_db,
                bend_peak_shift=peak_shift,
                centroid_std=centroid_std,
                has_upper_semitone_neighbor=has_upper_semitone_neighbor,
                spectral_features=spec_feats,
            )
            head_probs = tech_head.predict_proba(feat_vec)
            n["technique_probs"] = head_probs
        elif temporal_head is not None and audio_22k is not None:
            prev_note = ordered[n_idx - 1] if n_idx > 0 else None
            next_note = ordered[n_idx + 1] if n_idx + 1 < len(ordered) else None
            prev_interval = (
                p - _note_pitch(prev_note, open_midi) if prev_note is not None else 0.0
            )
            next_interval = (
                _note_pitch(next_note, open_midi) - p if next_note is not None else 0.0
            )
            snapped_t_loc = max(
                0.0, t_loc + float(n.get("onset_snap_ms", 0.0)) / 1000.0
            )
            seq, seq_mask, seq_static = extract_note_temporal_sequence(
                audio_22k,
                22050,
                snapped_t_loc,
                max(d, 0.02),
                p,
                prev_interval,
                next_interval,
            )
            head_probs = temporal_head.predict_proba(seq, seq_mask, seq_static)
            n["technique_probs"] = head_probs

        if prev is not None and f > 0:
            legato_ok = (
                -0.02 <= gap <= 0.045 and 1 <= abs(df) <= 5 and fr < 2.4 and atk < 3.0
            ) or (
                head_probs is not None
                and -0.02 <= gap <= 0.055
                and 1 <= abs(df) <= 5
                and max(
                    head_probs.get("slide", 0.0),
                    head_probs.get("hammer_on", 0.0),
                    head_probs.get("pull_off", 0.0),
                )
                >= 0.72
            )
            if legato_ok:
                has_gliss_bridge = gliss_rel_db >= -9.0
                is_slide = (
                    abs(df) >= 4
                    or (abs(df) == 3 and (has_gliss_bridge or gliss_rel_db <= -19.5))
                    or (abs(df) == 2 and prev_dur <= 0.16 and has_gliss_bridge)
                    or (
                        head_probs is not None
                        and head_probs.get("slide", 0.0)
                        >= max(
                            head_thresholds.get("slide", 0.54),
                            head_probs.get("hammer_on", 0.0) + 0.08,
                            head_probs.get("pull_off", 0.0) + 0.08,
                        )
                    )
                )
                if is_slide:
                    if "slide" not in techs:
                        prev_techs = list(prev.get("techniques", []))
                        if "slide" not in prev_techs:
                            prev_techs.append("slide")
                            prev["techniques"] = prev_techs
                            prev["slide_to_fret"] = f
                            counts["slide"] += 1
                elif df > 0:
                    if "hammer_on" not in techs:
                        techs.append("hammer_on")
                        counts["hammer_on"] += 1
                elif df < 0 and _note_fret(prev) > 0:
                    if "pull_off" not in techs:
                        techs.append("pull_off")
                        counts["pull_off"] += 1

        if d >= 0.22 and 2 <= b < db.shape[0] - 3 and not has_upper_semitone_neighbor:
            is_bend = peak_shift >= 0.72 or (
                head_probs is not None
                and peak_shift >= 0.52
                and head_probs.get("bend", 0.0) >= head_thresholds.get("bend", 0.55)
            )
            if is_bend:
                if "bend" not in techs:
                    techs.append("bend")
                    bend_pts = (
                        _simplify_bend_curve(
                            bend_times_arr,
                            bend_curve_arr,
                            t,
                            round(t + d, 4),
                        )
                        if bend_times_arr is not None and bend_curve_arr is not None
                        else []
                    )
                    if bend_pts and max(pt["v"] for pt in bend_pts) >= 0.4:
                        n["bend_points"] = bend_pts
                        n["bend_value"] = round(max(pt["v"] for pt in bend_pts), 2)
                    else:
                        n["bend_value"] = round(min(4.5, max(0.5, peak_shift)), 2)
                    counts["bend"] += 1
            elif d >= 0.45 and (
                centroid_std >= 0.14
                or (
                    head_probs is not None
                    and centroid_std >= 0.10
                    and head_probs.get("vibrato", 0.0)
                    >= head_thresholds.get("vibrato", 0.54)
                )
            ):
                if "vibrato" not in techs:
                    techs.append("vibrato")
                    counts["vibrato"] += 1

        is_pm = (
            s <= 2
            and f <= 7
            and d <= 0.14
            and ndb >= -30.0
            and (h1_db - hf_db) >= 22.0
            and "hammer_on" not in techs
            and "pull_off" not in techs
        ) or (
            head_probs is not None
            and s <= 2
            and f <= 7
            and d <= 0.16
            and ndb >= -32.0
            and (h1_db - hf_db) >= 18.0
            and "hammer_on" not in techs
            and "pull_off" not in techs
            and head_probs.get("palm_mute", 0.0)
            >= head_thresholds.get("palm_mute", 0.55)
        )
        if is_pm:
            has_near_same_pitch = any(
                0.01 < (_note_time(other) - origin_sec - t_loc) <= 0.20
                and _note_pitch(other, open_midi) == p
                for other in ordered[n_idx + 1 : n_idx + 12]
            )
            if not has_near_same_pitch:
                b_f0 = p - 36
                if 0 <= b_f0 < db.shape[0]:
                    onset_f = max(0, int(round(t_loc / hop_sec)))
                    e0 = min(
                        db.shape[1] - 1, onset_f + max(1, int(round(0.030 / hop_sec)))
                    )
                    e1 = min(db.shape[1], onset_f + max(2, int(round(0.090 / hop_sec))))
                    l0 = min(
                        db.shape[1] - 1, onset_f + max(2, int(round(0.130 / hop_sec)))
                    )
                    l1 = min(db.shape[1], onset_f + max(3, int(round(0.190 / hop_sec))))
                    if e1 > e0 and l1 > l0:
                        early_f0 = float(np.median(db[b_f0, e0:e1]))
                        late_f0 = float(np.median(db[b_f0, l0:l1]))
                        if late_f0 >= early_f0 - 2.5 and late_f0 >= -30.0:
                            is_pm = False
        if is_pm:
            if "palm_mute" not in techs:
                techs.append("palm_mute")
                counts["palm_mute"] += 1

        if (
            tick_legato
            and prev is not None
            and f > 0
            and 1 <= abs(df) <= 5
            and (df > 0 or _note_fret(prev) > 0)
            and not set(techs).intersection(counts)
            and "slide" not in prev.get("techniques", [])
            and supports_tick_legato(
                db,
                hop_sec,
                _note_pitch(prev, open_midi),
                p,
                _note_time(prev) - origin_sec,
                t_loc,
                prev_dur,
                atk,
                fr,
                placeholder_duration=legato_placeholder_duration,
            )
        ):
            technique = "hammer_on" if df > 0 else "pull_off"
            techs.append(technique)
            counts[technique] += 1
        elif (
            enable_pitch_bridge_legato
            and prev is not None
            and f > 0
            and 1 <= abs(df) <= 5
            and (df > 0 or _note_fret(prev) > 0)
            and "hammer_on" not in techs
            and "pull_off" not in techs
            and "slide" not in (prev.get("techniques") or ())
            and supports_acoustic_pitch_bridge_legato(
                db,
                hop_sec,
                audio,
                sample_rate,
                _note_pitch(prev, open_midi),
                _note_time(prev) - origin_sec,
                t_loc,
                fr,
            )
        ):
            technique = "hammer_on" if df > 0 else "pull_off"
            techs.append(technique)
            counts[technique] += 1

        if head_probs is not None:
            for extra_cls in ("harmonic", "harmonic_pinch", "fret_hand_mute", "tap"):
                if extra_cls not in head_probs:
                    continue
                th = head_thresholds.get(extra_cls, 0.58)
                if head_probs[extra_cls] >= th and extra_cls not in techs:
                    if extra_cls == "harmonic" and f not in HARMONIC_NODE_FRETS:
                        continue
                    techs.append(extra_cls)
                    counts[extra_cls] = counts.get(extra_cls, 0) + 1

        if techs:
            n["techniques"] = techs
        prev_by_string[s] = n

    return ordered, counts
