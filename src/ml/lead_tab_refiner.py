"""Lead guitar tablature post-processor and acoustic/biomechanical refiner."""

from __future__ import annotations

import bisect
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.ml.biomechanical_decoder import (
    directional_physical_fret_distance,
)
from src.ml.guitar_acoustics import (  # noqa: F401
    COMMON_GUITAR_TUNINGS,
    STANDARD_OPEN_MIDI as STANDARD_OPEN_MIDI,
    STRING_BASE_INHARMONICITY_B0,
    _as_channels_first,
    _cqt_and_flux_note_metrics as _cqt_and_flux_note_metrics,
    _power_rfft_spectrum,
    _STEREO_CQT_CACHE,
    _stereo_rms_db,
    _stereo_spatial_profile,
    compute_stereo_cqt_and_flux as compute_stereo_cqt_and_flux,
    detect_tuning_and_capo_from_audio as detect_tuning_and_capo_from_audio,
    estimate_note_inharmonicity,
    expected_string_inharmonicity,
)
from src.ml.note_consensus import (
    fuse_muscriptor_and_stage1_consensus as fuse_muscriptor_and_stage1_consensus,
    merge_multidetector_candidates as merge_multidetector_candidates,
    merge_vibrato_splinters_and_wobbles as merge_vibrato_splinters_and_wobbles,
    prune_black_space_phantoms as prune_black_space_phantoms,
    recover_dual_consensus_notes as recover_dual_consensus_notes,
)
from src.ml.tab_note_acoustics import (
    _ACOUSTIC_NOTE_CACHE as _ACOUSTIC_NOTE_CACHE,
    AcousticNoteCache as AcousticNoteCache,
    _audio_buffer_digest as _audio_buffer_digest,
    _is_corroborated_event as _is_corroborated_event,
    _narrowband_peak_db as _narrowband_peak_db,
    _note_dur as _note_dur,
    _note_fret as _note_fret,
    _note_pitch as _note_pitch,
    _note_string as _note_string,
    _note_time as _note_time,
    _set_time_dur_sf as _set_time_dur_sf,
    annotate_note_acoustics as annotate_note_acoustics,
    clear_acoustic_note_cache as clear_acoustic_note_cache,
    valid_guitar_positions as valid_guitar_positions,
    verify_and_correct_semitone_bleed as verify_and_correct_semitone_bleed,
)
from src.ml.technique_detector import (
    _simplify_bend_curve as _simplify_bend_curve,
    annotate_pre_viterbi_technique_cues as annotate_pre_viterbi_technique_cues,
    detect_guitar_techniques as detect_guitar_techniques,
    supports_acoustic_pitch_bridge_legato as supports_acoustic_pitch_bridge_legato,
    supports_tick_legato as supports_tick_legato,
)


def repair_pitch_mismatches_and_chord_swaps(
    notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    max_fret: int = 22,
) -> tuple[list[dict[str, Any]], int]:
    """Repair upstream FretT5 pitch mismatches and reversed chord-string pairings."""
    if not notes:
        return [], 0

    ordered = sorted(
        (dict(n) for n in notes),
        key=lambda n: (_note_time(n), _note_pitch(n, open_midi), _note_string(n)),
    )
    repaired: list[dict[str, Any]] = []
    repaired_count = 0
    anchor_fret = 5.0

    idx = 0
    while idx < len(ordered):
        cluster = [ordered[idx]]
        nxt = idx + 1
        while (
            nxt < len(ordered)
            and (_note_time(ordered[nxt]) - _note_time(cluster[0])) <= 0.022
        ):
            cluster.append(ordered[nxt])
            nxt += 1

        available_pairs = [(_note_string(n), _note_fret(n)) for n in cluster]
        used_strings: set[int] = set()

        for note in cluster:
            target_pitch = _note_pitch(note, open_midi)
            cur_s = _note_string(note)
            cur_f = _note_fret(note)
            if (
                0 <= cur_s < len(open_midi)
                and 0 <= cur_f <= max_fret
                and int(open_midi[cur_s]) + cur_f == target_pitch
                and cur_s not in used_strings
            ):
                chosen_s, chosen_f = cur_s, cur_f
            else:
                swapped = next(
                    (
                        (s, f)
                        for s, f in available_pairs
                        if 0 <= s < len(open_midi)
                        and 0 <= f <= max_fret
                        and int(open_midi[s]) + f == target_pitch
                        and s not in used_strings
                    ),
                    None,
                )
                if swapped is not None:
                    chosen_s, chosen_f = swapped
                else:
                    candidates = [
                        (s, f)
                        for s, f in valid_guitar_positions(
                            target_pitch, open_midi, max_fret=max_fret
                        )
                        if s not in used_strings
                    ]
                    if not candidates:
                        candidates = valid_guitar_positions(
                            target_pitch, open_midi, max_fret=max_fret
                        )
                    if candidates:
                        chosen_s, chosen_f = min(
                            candidates,
                            key=lambda sf: abs(sf[1] - anchor_fret),
                        )
                    else:
                        chosen_s, chosen_f = cur_s, cur_f
                repaired_count += 1

            used_strings.add(chosen_s)
            if chosen_f > 0:
                anchor_fret = 0.7 * anchor_fret + 0.3 * float(chosen_f)
            fixed = _set_time_dur_sf(
                note,
                _note_time(note),
                _note_dur(note),
                chosen_s,
                chosen_f,
            )
            fixed["midi"] = target_pitch
            repaired.append(fixed)

        idx = nxt

    return repaired, repaired_count


def estimate_delay_tap_sec(
    notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    min_lag_sec: float = 0.14,
    max_lag_sec: float = 0.65,
    bin_width_sec: float = 0.012,
    min_echo_pairs: int = 3,
) -> float | None:
    """Detect a dominant delay-pedal tap time ``tau`` from same-pitch decaying repeats."""
    if len(notes) < min_echo_pairs + 1:
        return None

    by_pitch: dict[int, list[dict[str, Any]]] = {}
    for n in notes:
        by_pitch.setdefault(_note_pitch(n, open_midi), []).append(n)

    candidate_lags: list[float] = []
    candidate_pairs: list[tuple[int, float, float, dict[str, Any]]] = []
    for pitch_k, p_notes in by_pitch.items():
        p_notes.sort(key=_note_time)
        for i, a in enumerate(p_notes):
            t_a = _note_time(a)
            db_a = float(a.get("h1_db", a.get("rms_db", -20.0)))
            for j in range(i + 1, len(p_notes)):
                b = p_notes[j]
                dt = _note_time(b) - t_a
                if dt > max_lag_sec:
                    break
                if dt < min_lag_sec:
                    continue
                hf_drop_ab = float(a.get("hf_db", -40.0)) - float(b.get("hf_db", -40.0))
                if (
                    float(b.get("flux_ratio", 0.0)) >= 2.2
                    and float(b.get("attack_rise_db", 0.0)) >= 3.5
                    and hf_drop_ab < 3.5
                ):
                    continue
                db_b = float(b.get("h1_db", b.get("rms_db", -20.0)))
                drop = db_a - db_b
                if 4.0 <= drop <= 24.0:
                    candidate_lags.append(dt)
                    candidate_pairs.append((pitch_k, t_a, _note_time(b), b))
                    if hf_drop_ab >= 3.5:
                        b["_echo_hf_drop"] = hf_drop_ab

    if len(candidate_lags) < min_echo_pairs:
        return None

    bins: dict[int, list[float]] = {}
    for lag in candidate_lags:
        b_idx = int(round(lag / bin_width_sec))
        bins.setdefault(b_idx, []).append(lag)

    best_cluster: list[float] = []
    for b_idx, lags in bins.items():
        merged = list(lags) + bins.get(b_idx - 1, []) + bins.get(b_idx + 1, [])
        if len(merged) > len(best_cluster):
            best_cluster = merged

    if len(best_cluster) < min_echo_pairs:
        return None
    best_tau = round(float(np.median(best_cluster)), 4)

    all_times = sorted(_note_time(n) for n in notes)
    iois = [
        all_times[k + 1] - all_times[k]
        for k in range(len(all_times) - 1)
        if (all_times[k + 1] - all_times[k]) > 0.025
    ]
    if len(iois) >= 4:
        med_ioi = float(np.median(iois))
        on_grid = (
            abs(best_tau - med_ioi) <= 0.020 or abs(best_tau - 0.5 * med_ioi) <= 0.020
        )
        if on_grid:
            matching_pairs = [
                (pk, ta, tb, nb)
                for pk, ta, tb, nb in candidate_pairs
                if abs((tb - ta) - best_tau) <= 0.026
            ]
            # Count geometric multi-tap decay chains (t -> t+tau -> t+2*tau)
            pair_starts = {(pk, round(ta, 3)) for pk, ta, _, _ in matching_pairs}
            geometric_chains = sum(
                1
                for pk, _, tb, _ in matching_pairs
                if any(pk == pk2 and abs(tb - ta2) <= 0.026 for pk2, ta2 in pair_starts)
            )
            muted_hits = sum(
                1
                for _, _, _, nb in matching_pairs
                if float(nb.get("attack_rise_db", 0.0)) < 3.5
                or float(nb.get("flux_ratio", 0.0)) < 2.0
                or float(nb.get("_echo_hf_drop", 0.0)) >= 3.5
            )
            if geometric_chains < 2 and muted_hits < max(2, len(matching_pairs)):
                return None
    return best_tau


def repeated_attack_events(
    annotated: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
) -> set[tuple[float, int]]:
    """Identify recurring chord attacks with an acoustic level rebound.

    Three regular attacks must share at least two pitches. A rising harmonic
    level after a quieter attack distinguishes active picking from a monotonically
    decaying delay train. No reference fingering or song identity is consulted.
    """
    clusters: list[list[dict[str, Any]]] = []
    for note in sorted(annotated, key=_note_time):
        if not clusters or _note_time(note) - _note_time(clusters[-1][0]) > 0.025:
            clusters.append([])
        clusters[-1].append(note)
    protected: set[tuple[float, int]] = set()
    for index in range(len(clusters) - 2):
        triplet = clusters[index : index + 3]
        times = [_note_time(group[0]) for group in triplet]
        gaps = (times[1] - times[0], times[2] - times[1])
        if (
            not all(0.08 <= gap <= 0.65 for gap in gaps)
            or abs(gaps[0] - gaps[1]) > 0.025
        ):
            continue
        common = set.intersection(
            *[{_note_pitch(n, open_midi) for n in group} for group in triplet]
        )
        if len(common) < 2:
            continue
        levels = [
            max(
                max(
                    float(n.get("h1_db", -120)),
                    float(n.get("h2_db", -120)) - 4,
                    float(n.get("h3_db", -120)) - 7,
                )
                for n in group
                if _note_pitch(n, open_midi) in common
            )
            for group in triplet
        ]
        if max(levels[1] - levels[0], levels[2] - levels[1]) < 1.5:
            continue
        for group in triplet:
            for note in group:
                if (
                    _note_pitch(note, open_midi) in common
                    and max(
                        float(note.get("h1_db", -120)),
                        float(note.get("h2_db", -120)) - 4,
                        float(note.get("h3_db", -120)) - 7,
                    )
                    >= -55
                ):
                    protected.add((_note_time(note), _note_pitch(note, open_midi)))
    return protected


def suppress_delay_echoes_and_harmonic_ghosts(
    notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    silence_threshold_db: float = -50.0,
    corroborated_events: list[tuple[float, int]] | None = None,
    protect_repeated_attacks: bool = False,
    decision_audit: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter silence noise, delay-pedal echoes, and coincident 2nd-harmonic ghosts."""

    def record(note: dict[str, Any], reason: str) -> None:
        if decision_audit is not None:
            decision_audit.append(dict(note, suppression_reason=reason))

    stats = {
        "dropped_silence": 0,
        "dropped_duplicates": 0,
        "dropped_octave_ghosts": 0,
        "dropped_delay_echoes": 0,
    }
    if not notes:
        return [], stats

    annotated = annotate_note_acoustics(notes, audio, sample_rate, open_midi)
    protected = (
        repeated_attack_events(annotated, open_midi)
        if protect_repeated_attacks
        else set()
    )
    effective_support = list(corroborated_events or []) + sorted(protected)

    active: list[dict[str, Any]] = []
    for n in annotated:
        if float(n.get("rms_db", -20.0)) < silence_threshold_db or (
            float(n.get("h1_db", -20.0)) < -62.0
            and float(n.get("h2_db", -20.0)) < -60.0
        ):
            record(n, "silence")
            stats["dropped_silence"] += 1
            continue
        active.append(n)

    active.sort(key=lambda n: (_note_time(n), _note_pitch(n, open_midi)))
    deduped: list[dict[str, Any]] = []
    for n in active:
        if (
            deduped
            and _note_pitch(deduped[-1], open_midi) == _note_pitch(n, open_midi)
            and abs(_note_time(n) - _note_time(deduped[-1])) <= 0.025
        ):
            prev_t = _note_time(deduped[-1])
            new_dur = max(_note_dur(deduped[-1]), _note_time(n) + _note_dur(n) - prev_t)
            deduped[-1] = _set_time_dur_sf(
                deduped[-1],
                prev_t,
                new_dur,
                _note_string(deduped[-1]),
                _note_fret(deduped[-1]),
            )
            record(n, "duplicate")
            stats["dropped_duplicates"] += 1
            continue
        deduped.append(n)

    no_ghosts: list[dict[str, Any]] = []
    idx = 0
    while idx < len(deduped):
        cluster = [deduped[idx]]
        nxt = idx + 1
        while (
            nxt < len(deduped)
            and (_note_time(deduped[nxt]) - _note_time(cluster[0])) <= 0.025
        ):
            cluster.append(deduped[nxt])
            nxt += 1

        if len(cluster) > 1:
            by_p = {_note_pitch(c, open_midi): c for c in cluster}
            max_h1 = max(float(c.get("h1_db", -60.0)) for c in cluster)
            for c in cluster:
                p = _note_pitch(c, open_midi)
                c_h1 = float(c.get("h1_db", -30.0))
                c_h2 = float(c.get("h2_db", -50.0))
                is_corr = _is_corroborated_event(_note_time(c), p, corroborated_events)
                base = by_p.get(p - 12)
                if base is not None and not is_corr:
                    b_h1 = float(base.get("h1_db", -20.0))
                    b_h3 = float(base.get("h3_db", -90.0))
                    c_rise = float(c.get("attack_rise_db", 5.0))
                    b_rise = float(base.get("attack_rise_db", 5.0))
                    is_classic_ghost = (c_h2 < c_h1 - 14.0) and (c_h1 < b_h1 - 5.5)
                    is_overdriven_harmonic_ghost = (
                        b_h1 >= -40.0
                        and b_h3 >= b_h1 - 14.0
                        and c_h1 < b_h1 - 2.5
                        and c_h2 < c_h1 - 3.5
                        and c_rise <= b_rise + 1.0
                    )
                    if is_classic_ghost or is_overdriven_harmonic_ghost:
                        record(c, "upper_octave")
                        stats["dropped_octave_ghosts"] += 1
                        continue
                if (
                    not is_corr
                    and len(cluster) >= 2
                    and c_h1 < -45.0
                    and (c_h2 - c_h1) >= 14.5
                    and (max_h1 - c_h1) >= 8.0
                ):
                    record(c, "weak_fundamental")
                    stats["dropped_octave_ghosts"] += 1
                    continue
                if (
                    not is_corr
                    and p <= int(open_midi[0]) + 4
                    and len(cluster) >= 2
                    and (max(by_p) - p) >= 15
                    and (
                        (p + 12) in by_p
                        or (p + 19) in by_p
                        or (p + 16) in by_p
                        or (p + 17) in by_p
                    )
                    and c_h1 < -36.0
                    and (
                        (c_h2 - c_h1) >= 1.5
                        or (max_h1 - c_h1) >= 2.5
                        or float(c.get("attack_rise_db", 5.0)) < 2.2
                    )
                ):
                    record(c, "low_subharmonic")
                    stats["dropped_octave_ghosts"] += 1
                    continue
                has_semitone_clash = (
                    not is_corr
                    and not _is_corroborated_event(_note_time(c), p, effective_support)
                ) and any(
                    abs(other_p - p) in (1, 2)
                    and float(by_p[other_p].get("h1_db", -60.0)) >= c_h1 + 4.0
                    for other_p in by_p
                )
                if has_semitone_clash:
                    record(c, "semitone_clash")
                    stats["dropped_delay_echoes"] += 1
                    continue
                no_ghosts.append(c)
        else:
            no_ghosts.extend(cluster)
        idx = nxt

    if audio.size > 0 and any("flux_ratio" not in n for n in no_ghosts):
        db_f, flux_f, hop_f = compute_stereo_cqt_and_flux(audio, sample_rate)
        for n in no_ghosts:
            if "flux_ratio" not in n:
                _ndb, _spk, _cr, fr_val = _cqt_and_flux_note_metrics(
                    db_f,
                    flux_f,
                    hop_f,
                    _note_time(n),
                    _note_dur(n),
                    _note_pitch(n, open_midi),
                )
                n["flux_ratio"] = round(fr_val, 2)

    delay_tap = estimate_delay_tap_sec(no_ghosts, open_midi=open_midi)
    if delay_tap is None:
        return no_ghosts, stats

    is_arpeggio_box = (
        _detect_closed_box_arpeggio_center(no_ghosts, open_midi) is not None
    )

    ng_times = [_note_time(n) for n in no_ghosts]
    ng_h1s = [float(n.get("h1_db", -60.0)) for n in no_ghosts]
    cluster_max_by_idx: list[float] = []
    cluster_count_by_idx: list[int] = []
    for i_n, t_i in enumerate(ng_times):
        lo_i = bisect.bisect_left(ng_times, t_i - 0.025)
        hi_i = bisect.bisect_right(ng_times, t_i + 0.025)
        cluster_count_by_idx.append(hi_i - lo_i)
        cluster_max_by_idx.append(max(ng_h1s[lo_i:hi_i]))

    kept: list[dict[str, Any]] = []
    accepted_by_pitch: dict[int, list[dict[str, Any]]] = {}
    all_by_pitch: dict[int, list[dict[str, Any]]] = {}
    for n in no_ghosts:
        all_by_pitch.setdefault(_note_pitch(n, open_midi), []).append(n)

    for i_n, n in enumerate(no_ghosts):
        p = _note_pitch(n, open_midi)
        t = ng_times[i_n]
        n_db = float(n.get("rms_db", -25.0))
        n_h1 = float(n.get("h1_db", -25.0))
        n_rise = float(n.get("attack_rise_db", 5.0))
        n_flux = float(n.get("flux_ratio", 0.0))
        c_max_h1 = cluster_max_by_idx[i_n]
        c_size = cluster_count_by_idx[i_n]
        prev_list = accepted_by_pitch.get(p, [])
        is_echo = False

        if (c_size == 1 or is_arpeggio_box) and not _is_corroborated_event(
            t, p, effective_support
        ):
            if (
                is_arpeggio_box
                and c_size >= 2
                and (c_max_h1 - n_h1) >= 6.0
                and prev_list
                and 0.04 < (t - _note_time(prev_list[-1])) <= 0.75
            ):
                is_echo = True

            has_louder_next_beat = any(
                abs((_note_time(fut) - t) - delay_tap) <= 0.035
                and float(fut.get("h1_db", -60.0)) >= n_h1 + 1.5
                for fut in all_by_pitch.get(p, [])
                if _note_time(fut) > t
            )

            if protect_repeated_attacks and has_louder_next_beat:
                is_echo = False

            if not has_louder_next_beat:
                for src in reversed(prev_list):
                    if is_echo:
                        break
                    dt = t - _note_time(src)
                    if dt > delay_tap * 1.15:
                        break
                    if abs(dt - delay_tap) <= 0.026:
                        drop_rms = float(src.get("rms_db", -20.0)) - n_db
                        drop_h1 = float(src.get("h1_db", -20.0)) - n_h1
                        drop = max(drop_rms, drop_h1)
                        hf_drop = float(src.get("hf_db", -40.0)) - float(
                            n.get("hf_db", -40.0)
                        )
                        if n_rise >= 3.5 and n_flux >= 2.0 and hf_drop < 3.5:
                            continue
                        masked_by_dominant = (
                            is_arpeggio_box and (c_max_h1 - n_h1) >= 5.5
                        )
                        if 5.5 <= drop <= 24.0 and (
                            (n_rise < 2.8 and drop_h1 >= 5.5)
                            or hf_drop >= 3.5
                            or drop_rms >= 6.5
                            or masked_by_dominant
                        ):
                            is_echo = True
                            break
        if is_echo:
            record(n, "delay_echo")
            stats["dropped_delay_echoes"] += 1
            continue
        kept.append(n)
        accepted_by_pitch.setdefault(p, []).append(n)

    return kept, stats


def score_lead_voice_attribution(
    notes: list[dict[str, Any]],
    guitar_audio: np.ndarray,
    sample_rate: int,
    lead_audio: np.ndarray | None = None,
    rhythm_audio: np.ndarray | None = None,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    monophonic_looper_mode: bool = False,
) -> list[dict[str, Any]]:
    """Score each note on the full guitar stem with a 3-regime Lead Voice Probability.

    Handles the Sound Razor Register Trap by classifying the passage's role-separation
    regime:
    1. True Lead Rest (``lead_global_db < -46 dB`` and ``lead - rhythm < -18 dB``):
       assigns low probability to all rhythm bleed notes (Case B).
    2. Healthy Role Split (``lead - rhythm >= -2 dB``, Cases C, D, F): uses H1/H2/H3
       and windowed lead-vs-rhythm ratio to prune rhythm accompaniment while keeping
       Lead double-stops and chords.
    3. Register-Trap Regime (``-18 dB <= lead - rhythm < -2 dB``, Cases A, E):
       Sound Razor routed low/mid Lead fundamentals into ``rhythm.wav``; preserves
       full-stem guitar fundamentals instead of trusting ``lead.wav``'s high-pass output.
    """
    if not notes:
        return []

    scored = annotate_note_acoustics(notes, guitar_audio, sample_rate, open_midi)

    has_role_stems = (
        lead_audio is not None
        and rhythm_audio is not None
        and lead_audio.size > 0
        and rhythm_audio.size > 0
    )
    lead_notes = (
        annotate_note_acoustics(notes, lead_audio, sample_rate, open_midi)
        if has_role_stems and lead_audio is not None
        else None
    )
    rhythm_notes = (
        annotate_note_acoustics(notes, rhythm_audio, sample_rate, open_midi)
        if has_role_stems and rhythm_audio is not None
        else None
    )

    lead_global_db = (
        _stereo_rms_db(_as_channels_first(lead_audio))
        if has_role_stems and lead_audio is not None
        else -20.0
    )
    rhythm_global_db = (
        _stereo_rms_db(_as_channels_first(rhythm_audio))
        if has_role_stems and rhythm_audio is not None
        else -30.0
    )
    global_diff_db = lead_global_db - rhythm_global_db

    is_silent_lead_passage = has_role_stems and (
        lead_global_db < -46.0 and global_diff_db < -18.0
    )
    is_register_trap = has_role_stems and (
        not is_silent_lead_passage and global_diff_db < -2.0
    )

    # Estimate Lead stereo spatial anchor (pan_azimuth, stereo_coherence) from top voices
    top_pans = [
        float(n.get("pan_azimuth", 0.0))
        for n in scored
        if _note_pitch(n, open_midi) >= 59
    ]
    top_cohs = [
        float(n.get("stereo_coherence", 1.0))
        for n in scored
        if _note_pitch(n, open_midi) >= 59
    ]
    lead_pan_anchor = float(np.median(top_pans)) if top_pans else 0.0
    lead_coh_anchor = float(np.median(top_cohs)) if top_cohs else 1.0

    idx = 0
    while idx < len(scored):
        cluster_indices = [idx]
        nxt = idx + 1
        while (
            nxt < len(scored)
            and (_note_time(scored[nxt]) - _note_time(scored[idx])) <= 0.025
        ):
            cluster_indices.append(nxt)
            nxt += 1

        cluster_pitches = [_note_pitch(scored[k], open_midi) for k in cluster_indices]
        top_pitch = max(cluster_pitches)

        for k in cluster_indices:
            n = scored[k]
            p = _note_pitch(n, open_midi)
            is_top = p == top_pitch
            is_tight_harmony = (top_pitch - p) in (3, 4, 5, 7) and p >= 55
            n["is_top_cluster_voice"] = is_top
            n["register_trap_regime"] = is_register_trap

            if is_silent_lead_passage:
                n["lead_rhythm_ratio_db"] = round(global_diff_db, 2)
                n["lead_probability"] = 0.05
                continue

            role_ratio_db = 0.0
            win_ratio_db = 0.0
            l_peak_db = -20.0
            if lead_notes is not None and rhythm_notes is not None:
                l_h1 = float(lead_notes[k].get("h1_db", -60.0))
                l_h2 = float(lead_notes[k].get("h2_db", -60.0))
                l_h3 = float(lead_notes[k].get("h3_db", -60.0))
                r_h1 = float(rhythm_notes[k].get("h1_db", -60.0))
                r_h2 = float(rhythm_notes[k].get("h2_db", -60.0))
                r_h3 = float(rhythm_notes[k].get("h3_db", -60.0))
                role_ratio_db = max(l_h1 - r_h1, l_h2 - r_h2 - 1.0, l_h3 - r_h3 - 2.0)
                win_ratio_db = float(lead_notes[k].get("win_rms_db", -40.0)) - float(
                    rhythm_notes[k].get("win_rms_db", -40.0)
                )
                l_peak_db = max(
                    l_h1, l_h2, float(lead_notes[k].get("win_rms_db", -60.0))
                )
            n["lead_rhythm_ratio_db"] = round(role_ratio_db, 2)

            if has_role_stems and not monophonic_looper_mode:
                if is_register_trap:
                    logit = 0.85
                    if l_peak_db < -50.0 and win_ratio_db < -20.0:
                        logit -= 1.60
                else:
                    logit = 0.65
                    if role_ratio_db < -4.0 and win_ratio_db < -2.0:
                        logit -= 1.85
                    elif role_ratio_db < -8.0:
                        logit -= 1.45
                    elif role_ratio_db >= 2.0:
                        logit += 0.85
                    if p < 55 and role_ratio_db < 0.0 and len(cluster_indices) > 1:
                        logit -= 1.35
            else:
                logit = 0.25
                if is_top:
                    logit += 1.15
                elif is_tight_harmony:
                    logit += 0.45
                else:
                    logit -= 1.10
                if p >= 60:
                    logit += 0.45
                elif p < 54 and len(cluster_indices) > 1:
                    logit -= 0.85
                if float(n.get("attack_rise_db", 0.0)) >= 4.0:
                    logit += 0.35

            pan_diff = abs(float(n.get("pan_azimuth", 0.0)) - lead_pan_anchor)
            coh_diff = abs(float(n.get("stereo_coherence", 1.0)) - lead_coh_anchor)
            n["spatial_distance"] = round(pan_diff + 0.5 * coh_diff, 4)
            if pan_diff >= 0.45 or coh_diff >= 0.75:
                logit -= 0.45
            elif pan_diff <= 0.15 and coh_diff <= 0.25 and len(top_pans) >= 3:
                logit += 0.20

            prob = 1.0 / (1.0 + math.exp(-logit))
            n["lead_probability"] = round(prob, 4)

        idx = nxt

    return scored


def filter_lead_arrangement(
    notes: list[dict[str, Any]],
    min_lead_probability: float = 0.48,
) -> list[dict[str, Any]]:
    """Filter a scored polyphonic guitar stream down to the Lead Guitar arrangement."""
    return [
        dict(n)
        for n in notes
        if float(n.get("lead_probability", 1.0)) >= min_lead_probability
    ]


def sanitize_same_string_intervals(
    notes: list[dict[str, Any]],
    min_gap_sec: float = 0.012,
    min_dur_sec: float = 0.010,
) -> list[dict[str, Any]]:
    """Truncate overlapping sustains on identical strings so packaging validation passes."""
    from src.ml.tab_note_utils import clip_shortened_note_bend

    by_string: dict[int, list[dict[str, Any]]] = {}
    for raw in notes:
        s = _note_string(raw)
        by_string.setdefault(s, []).append(dict(raw))

    cleaned: list[dict[str, Any]] = []
    for s, s_notes in by_string.items():
        s_notes.sort(key=_note_time)
        dedup_s: list[dict[str, Any]] = []
        for n in s_notes:
            if dedup_s and abs(_note_time(n) - _note_time(dedup_s[-1])) < 0.014:
                continue
            dedup_s.append(n)
        for i, n in enumerate(dedup_s):
            t = _note_time(n)
            dur = _note_dur(n)
            if i + 1 < len(dedup_s):
                max_allowed = _note_time(dedup_s[i + 1]) - t - min_gap_sec
                dur = min(dur, max(min_dur_sec, max_allowed))
            updated = _set_time_dur_sf(n, t, max(min_dur_sec, dur), s, _note_fret(n))
            clip_shortened_note_bend(n, updated)
            cleaned.append(updated)

    cleaned.sort(key=lambda n: (_note_time(n), _note_string(n), _note_fret(n)))
    return cleaned


def _detect_closed_box_arpeggio_center(
    notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
) -> float | None:
    """Detect if a single-note arpeggio fits a closed 3-string all-fourths box (e.g. Case F)."""
    if len(notes) < 8:
        return None
    pitches = sorted(_note_pitch(n, open_midi) for n in notes)
    p10 = pitches[max(0, int(0.10 * len(pitches)))]
    p90 = pitches[min(len(pitches) - 1, int(0.90 * len(pitches)))]
    if p10 < 54 or p90 > 68 or (p90 - p10) > 14:
        return None

    times = sorted(_note_time(n) for n in notes)
    cluster_sizes: list[int] = []
    idx = 0
    while idx < len(times):
        nxt = idx + 1
        while nxt < len(times) and (times[nxt] - times[idx]) <= 0.025:
            nxt += 1
        cluster_sizes.append(nxt - idx)
        idx = nxt
    if not cluster_sizes or (float(len(notes)) / float(len(cluster_sizes))) > 1.60:
        return None

    box_fit = sum(
        1
        for p in pitches
        if any(
            1 <= s <= 3 and 8 <= (p - int(open_midi[s])) <= 13
            for s in range(min(4, len(open_midi)))
        )
    )
    if float(box_fit) / float(len(pitches)) >= 0.85:
        open_ratio = sum(1 for n in notes if _note_fret(n) == 0) / float(len(notes))
        warm_notes = [
            float(n.get("h2_minus_h1_db", -10.0))
            for n in notes
            if "h2_minus_h1_db" in n
        ]
        mean_warmth = float(np.mean(warm_notes)) if warm_notes else -10.0
        if mean_warmth >= -2.5 or open_ratio >= 0.25:
            return 10.5
    return None


def attach_audiofret_priors(
    notes: list[dict[str, Any]],
    priors: list[dict[str, Any]],
    *,
    time_tol_sec: float = 0.025,
) -> list[dict[str, Any]]:
    """Attach per-note AudioFret softmax ``(string, fret)`` priors to matching notes."""
    if not notes or not priors:
        return [dict(n) for n in notes]
    out: list[dict[str, Any]] = []
    for n in notes:
        item = dict(n)
        t_n = _note_time(item)
        p_n = int(item.get("midi", -1))
        best_probs: dict[str, float] | None = None
        best_dt = time_tol_sec + 1.0
        for pr in priors:
            if p_n >= 0 and int(pr.get("pitch", -2)) != p_n:
                continue
            dt = abs(float(pr.get("t", -99.0)) - t_n)
            if dt <= time_tol_sec and dt < best_dt and pr.get("probs"):
                best_dt = dt
                best_probs = {str(k): float(v) for k, v in pr["probs"].items()}
        if best_probs:
            item["audiofret_probs"] = best_probs
        out.append(item)
    return out


def viterbi_decode_fretboard(
    notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    preferred_fret_center: float | None = None,
    timbre_weight: float = 0.30,
    audiofret_prior_weight: float = 1.15,
    max_fret: int = 22,
    cluster_tol_sec: float = 0.012,
) -> list[dict[str, Any]]:
    """Assign playable, phrase-consistent ``(string, fret)`` positions via Viterbi DP."""
    positioned = []
    for note in notes:
        copy = dict(note)
        if ("string" not in copy and "s" not in copy) or (
            "fret" not in copy and "f" not in copy
        ):
            pitch = _note_pitch(copy, open_midi)
            if not valid_guitar_positions(pitch, open_midi, max_fret):
                continue
            copy.pop("s", None)
            copy.pop("f", None)
            copy.update(string=-1, fret=-1)
        positioned.append(copy)
    if not positioned:
        return []
    ordered = sorted(
        positioned, key=lambda n: (_note_time(n), _note_pitch(n, open_midi))
    )

    closed_box_center = (
        _detect_closed_box_arpeggio_center(ordered, open_midi)
        if preferred_fret_center is None
        else None
    )
    if (
        closed_box_center is None
        and preferred_fret_center is None
        and len(ordered) >= 16
    ):
        win_sz = 20
        for w_start in range(0, max(1, len(ordered) - 10), 6):
            sub_w = ordered[w_start : w_start + win_sz]
            if len(sub_w) < 10:
                continue
            has_low_lock = any(
                _note_pitch(m, open_midi) < int(open_midi[1]) for m in sub_w
            )
            sub_frets = [_note_fret(m) for m in sub_w]
            sub_open_ratio = sum(1 for f_val in sub_frets if f_val == 0) / float(
                len(sub_frets)
            )
            sub_nz = [f_val for f_val in sub_frets if f_val > 0]
            sub_med_f = float(np.median(sub_nz)) if sub_nz else 0.0
            if (
                not has_low_lock
                and sub_open_ratio <= 0.08
                and sub_med_f >= 4.5
                and _detect_closed_box_arpeggio_center(sub_w, open_midi) is not None
            ):
                for m in sub_w:
                    m["_closed_box_phrase"] = 10.5

    effective_center = (
        preferred_fret_center
        if preferred_fret_center is not None
        else closed_box_center
    )
    use_input_prior = effective_center is None

    is_drop_tuning = (
        len(open_midi) >= 2 and (int(open_midi[1]) - int(open_midi[0])) == 7
    )
    has_drop_mid_neck_activity = is_drop_tuning and any(
        int(open_midi[0]) + 4 <= _note_pitch(m, open_midi) <= int(open_midi[0]) + 9
        for m in ordered
    )

    locked_bass_events: list[tuple[float, float]] = []
    if not is_drop_tuning and len(open_midi) >= 2:
        for m in ordered:
            pm = _note_pitch(m, open_midi)
            if int(open_midi[0]) < pm < int(open_midi[1]):
                locked_bass_events.append(
                    (_note_time(m), float(pm - int(open_midi[0])))
                )

    if effective_center is None:
        fretted_in = [_note_fret(n) for n in ordered if _note_fret(n) > 0]
        h2_h1_vals = [
            float(n["h2_minus_h1_db"])
            for n in ordered
            if "h2_minus_h1_db" in n and 52 <= _note_pitch(n, open_midi) <= 69
        ]
        mean_warmth = float(np.mean(h2_h1_vals)) if h2_h1_vals else -6.0
        if mean_warmth >= -2.5 and (not fretted_in or np.median(fretted_in) <= 1.5):
            effective_center = 9.5
            use_input_prior = False
        elif fretted_in:
            effective_center = float(np.median(fretted_in))
        else:
            effective_center = 4.5

    clusters: list[list[dict[str, Any]]] = []
    idx = 0
    while idx < len(ordered):
        c = [ordered[idx]]
        nxt = idx + 1
        while (
            nxt < len(ordered)
            and (_note_time(ordered[nxt]) - _note_time(c[0])) <= cluster_tol_sec
        ):
            c.append(ordered[nxt])
            nxt += 1
        unique_by_pitch: dict[int, dict[str, Any]] = {}
        for item in sorted(c, key=lambda x: _note_pitch(x, open_midi)):
            unique_by_pitch[_note_pitch(item, open_midi)] = item
        clusters.append(list(unique_by_pitch.values())[:6])
        idx = nxt

    cluster_voicings: list[list[tuple[tuple[int, int], ...]]] = []
    for c in clusters:
        per_note_pos = [
            valid_guitar_positions(_note_pitch(n, open_midi), open_midi, max_fret)
            for n in c
        ]
        voicings: list[tuple[tuple[int, int], ...]] = []

        def backtrack(
            depth: int,
            used_strings: set[int],
            current: list[tuple[int, int]],
        ) -> None:
            if depth == len(per_note_pos):
                fretted = [f for _, f in current if f > 0]
                if len(fretted) >= 2 and (max(fretted) - min(fretted)) > 5:
                    return
                voicings.append(tuple(current))
                return
            for s, f in per_note_pos[depth]:
                if s in used_strings:
                    continue
                used_strings.add(s)
                current.append((s, f))
                backtrack(depth + 1, used_strings, current)
                current.pop()
                used_strings.remove(s)

        backtrack(0, set(), [])
        if not voicings:
            used: set[int] = set()
            fallback: list[tuple[int, int]] = []
            ref_center = (
                float(effective_center) if effective_center is not None else 5.0
            )
            for idx_n, pos_list in enumerate(per_note_pos):
                if not pos_list:
                    fallback.append((_note_string(c[idx_n]), _note_fret(c[idx_n])))
                    continue
                af_n = c[idx_n].get("audiofret_probs")
                af_map = af_n if isinstance(af_n, dict) else {}

                def _fb_rank(sf: tuple[int, int]) -> tuple[int, float, float]:
                    s_cand, f_cand = sf
                    used_pen = 1 if s_cand in used else 0
                    af_prob = float(af_map.get(f"{s_cand},{f_cand}", 0.0))
                    return (used_pen, -af_prob, abs(float(f_cand) - ref_center))

                chosen = min(pos_list, key=_fb_rank)
                used.add(chosen[0])
                fallback.append(chosen)
            voicings = [tuple(fallback)]
        cluster_voicings.append(voicings)

    inverted_fifth_clusters = 0
    power_chord_roots_s1: list[float] = []
    if not is_drop_tuning and len(open_midi) >= 3:
        for c in clusters:
            if len(c) < 2:
                continue
            p_set = sorted(_note_pitch(m, open_midi) for m in c)
            for p_lo in p_set:
                if 50 <= p_lo <= 58 and ((p_lo + 7) in p_set or (p_lo + 5) in p_set):
                    f_s1 = float(p_lo - int(open_midi[1]))
                    if 5.0 <= f_s1 <= 13.0:
                        power_chord_roots_s1.append(f_s1 + 1.0)
                    orig_lo = next(m for m in c if _note_pitch(m, open_midi) == p_lo)
                    p_hi_target = p_lo + 7 if (p_lo + 7) in p_set else p_lo + 5
                    orig_hi = next(
                        m for m in c if _note_pitch(m, open_midi) == p_hi_target
                    )
                    if min(_note_string(orig_lo), _note_string(orig_hi)) >= 0 and (
                        _note_string(orig_hi) - _note_string(orig_lo) >= 2
                        or _note_fret(orig_lo) > _note_fret(orig_hi) > 0
                    ):
                        inverted_fifth_clusters += 1
                    break

    has_chromatic_a_walkup = (
        not is_drop_tuning
        and len(open_midi) >= 3
        and any(f_l == 3.0 for _, f_l in locked_bass_events)
        and any(f_l == 4.0 for _, f_l in locked_bass_events)
    )
    power_box_center: float | None = None
    if (
        preferred_fret_center is None
        and inverted_fifth_clusters >= 3
        and len(power_chord_roots_s1) >= 3
    ):
        power_box_center = float(np.median(power_chord_roots_s1))

    def unary_cost(
        c: list[dict[str, Any]], voicing: tuple[tuple[int, int], ...]
    ) -> float:
        cost = 0.0
        t_c = _note_time(c[0])
        frets = [f for _, f in voicing]
        fretted = [f for f in frets if f > 0]
        if len(fretted) >= 2:
            span = max(fretted) - min(fretted)
            cost += 0.65 * (span**1.5)
            strings = sorted(s for s, _ in voicing)
            gaps = (strings[-1] - strings[0] + 1) - len(strings)
            cost += 0.80 * gaps

        if fretted and max(fretted) >= 6 and any(f == 0 for f in frets):
            open_ss = [s for s, f in voicing if f == 0]
            fretted_ss = [s for s, f in voicing if f > 0]
            if max(open_ss) > min(fretted_ss):
                cost += 8.5

        if len(c) >= 2:
            for i_a in range(len(c)):
                p_a = _note_pitch(c[i_a], open_midi)
                s_a, f_a = voicing[i_a]
                for i_b in range(i_a + 1, len(c)):
                    p_b = _note_pitch(c[i_b], open_midi)
                    s_b, f_b = voicing[i_b]
                    if s_a > s_b:
                        cost += 12.0
                    dp_ab = p_b - p_a
                    if is_drop_tuning and dp_ab == 7 and 42 <= p_a <= 50:
                        if (
                            s_a == 0
                            and s_b == 1
                            and f_a == f_b
                            and f_a >= 4
                            and has_drop_mid_neck_activity
                        ):
                            cost -= 6.2
                        elif has_drop_mid_neck_activity and s_a >= 1 and f_a <= 3:
                            cost += 2.8
                    elif (
                        not is_drop_tuning
                        and i_b == i_a + 1
                        and dp_ab in (5, 7)
                        and 50 <= p_a <= 60
                    ):
                        if (
                            has_chromatic_a_walkup
                            and dp_ab == 5
                            and p_a == int(open_midi[4])
                            and p_b == int(open_midi[5])
                            and s_a == 4
                            and f_a == 0
                            and s_b == 5
                            and f_b == 0
                        ):
                            cost -= 5.8
                        elif s_b - s_a >= 2 or (f_a > f_b > 0):
                            cost += 5.5
                        elif (
                            dp_ab == 7
                            and s_b == s_a + 1
                            and f_b == f_a + 2
                            and f_a >= 6
                        ):
                            cost -= 3.2
                        elif dp_ab == 5 and s_b == s_a + 1 and f_b == f_a and f_a >= 7:
                            cost -= 2.4

        intact_input_chord = False
        if (
            use_input_prior
            and len(c) >= 2
            and closed_box_center is None
            and power_box_center is None
            and all(
                m.get("local_box_anchor") is None
                and 0 <= _note_string(m) < len(open_midi)
                and int(open_midi[_note_string(m)]) + _note_fret(m)
                == _note_pitch(m, open_midi)
                for m in c
            )
        ):
            orig_ss = [_note_string(m) for m in c]
            orig_pos = [_note_fret(m) for m in c if _note_fret(m) > 0]
            orig_has_open = any(_note_fret(m) == 0 for m in c)
            if (
                all(orig_ss[k] < orig_ss[k + 1] for k in range(len(orig_ss) - 1))
                and (len(orig_pos) <= 1 or (max(orig_pos) - min(orig_pos)) <= 3)
                and not (orig_pos and orig_has_open and max(orig_pos) >= 6)
            ):
                intact_input_chord = True

        near_locked_f: float | None = None
        if len(locked_bass_events) >= 2:
            near_locks = [
                f_l for t_l, f_l in locked_bass_events if abs(t_l - t_c) <= 1.85
            ]
            if near_locks:
                near_locked_f = float(np.median(near_locks))

        for n, (s, f) in zip(c, voicing):
            p = _note_pitch(n, open_midi)
            orig_s, orig_f = _note_string(n), _note_fret(n)
            af_probs = n.get("audiofret_probs")
            note_closed_box = (
                closed_box_center
                if closed_box_center is not None
                else n.get("_closed_box_phrase")
            )
            local_anchor = n.get("local_box_anchor")

            if (
                note_closed_box is not None
                and preferred_fret_center is None
                and len(c) == 1
            ):
                if f == 0:
                    cost += 3.5
                if 1 <= s <= 3 and 8 <= f <= 12:
                    cost -= 2.50
                else:
                    cost += 1.95
                cost += 0.18 * abs(float(f) - float(note_closed_box))
                continue

            if power_box_center is not None and p >= 50:
                if f == 0:
                    cost += 3.0
                if 1 <= s <= 4 and 7 <= f <= 13:
                    cost -= 2.20
                else:
                    cost += 1.80
                cost += 0.22 * abs(float(f) - power_box_center)
                continue

            if (
                use_input_prior
                and isinstance(af_probs, dict)
                and len(af_probs) > 0
                and audiofret_prior_weight > 0.0
                and any(
                    f"{ps},{pf}" in af_probs
                    for ps, pf in valid_guitar_positions(p, open_midi, max_fret)
                )
            ):
                p_sf = max(0.015, min(1.0, float(af_probs.get(f"{s},{f}", 0.015))))
                cost -= audiofret_prior_weight * math.log(p_sf)
                if (
                    s <= 1
                    and f >= 12
                    and p >= 56
                    and p_sf < 0.75
                    and any(
                        ps >= 2 and 0 <= pf <= 12
                        for ps, pf in valid_guitar_positions(p, open_midi, max_fret)
                    )
                ):
                    cost += 0.95 + 0.15 * float(f - 12)
                if local_anchor is not None:
                    cost += 0.18 * max(0.0, abs(float(f) - float(local_anchor)) - 2.5)
                if near_locked_f is not None and p >= 55 and s >= 2:
                    if float(f) > near_locked_f + 2.5:
                        cost += 1.65 * (float(f) - (near_locked_f + 1.5))
                    elif near_locked_f - 1.5 <= float(f) <= near_locked_f + 2.0:
                        cost -= 1.25
                if has_chromatic_a_walkup:
                    if p == int(open_midi[1]):
                        if s == 1 and f == 0:
                            cost -= 3.2
                        elif s == 0 and f == 5:
                            cost += 2.6
                    elif p == int(open_midi[2]) + 2 and (
                        len(c) >= 2
                        or (near_locked_f is not None and near_locked_f >= 3.5)
                    ):
                        if s == 2 and f == 2:
                            cost -= 3.2
                        elif s == 1 and f == 7:
                            cost += 2.2
                if (
                    is_drop_tuning
                    and has_drop_mid_neck_activity
                    and len(c) == 1
                    and 50 <= p <= 55
                ):
                    if s == 1 and 5 <= f <= 9:
                        cost -= 2.85
                    elif s == 2 and f <= 3:
                        cost += 2.25
            elif (
                use_input_prior
                and local_anchor is None
                and 0 <= orig_s < len(open_midi)
                and int(open_midi[orig_s]) + orig_f == p
                and (
                    abs(float(orig_f) - float(effective_center)) <= 4.0
                    or intact_input_chord
                )
            ):
                if (s, f) != (orig_s, orig_f):
                    cost += 0.55 + 0.12 * abs(float(f - orig_f))
            else:
                box_ref = (
                    float(local_anchor)
                    if local_anchor is not None
                    else float(effective_center)
                )
                target_f = (
                    box_ref
                    if (p >= 55 or local_anchor is not None)
                    else min(box_ref, 5.0)
                )
                cost += 0.26 * abs(float(f) - target_f)
                if note_closed_box is not None:
                    if f == 0:
                        cost += 3.0
                    if 1 <= s <= 3 and 8 <= f <= 12:
                        cost -= 1.65
                    else:
                        cost += 0.95
                elif f == 0 and box_ref >= 7.0 and p >= 55:
                    cost += 1.45
                if s <= 1 and f >= 12 and p >= 56:
                    cost += 1.60 + 0.25 * float(f - 12)
                warmth = float(n.get("h2_minus_h1_db", -6.0))
                if warmth > -3.0:
                    cost -= timbre_weight * (0.12 * float(f))
                inharm_b = float(n.get("inharmonicity_b", 0.0))
                if inharm_b >= 0.00035:
                    cost -= timbre_weight * (0.18 * float(f))
                elif 0.0 < inharm_b <= 0.00008 and f >= 9:
                    cost += timbre_weight * (0.10 * float(f - 5))
                if inharm_b > 1e-6:
                    exp_b = expected_string_inharmonicity(s, f)
                    cost += (
                        timbre_weight
                        * 0.08
                        * abs(math.log((inharm_b + 1e-5) / (exp_b + 1e-5)))
                    )
            if bool(n.get("_acoustic_bend")) or "bend" in (n.get("techniques") or ()):
                if f == 0:
                    cost += 5.0
                elif s <= 1 and f <= 1:
                    cost += 1.2
        return cost

    def anchor(voicing: tuple[tuple[int, int], ...]) -> tuple[float, float]:
        fretted = [f for _, f in voicing if f > 0]
        mean_f = float(np.mean(fretted)) if fretted else float(effective_center or 3.0)
        mean_s = float(np.mean([s for s, _ in voicing]))
        return mean_f, mean_s

    dp: list[list[float]] = [[unary_cost(clusters[0], v) for v in cluster_voicings[0]]]
    backptr: list[list[int]] = [[-1] * len(cluster_voicings[0])]

    for t_idx in range(1, len(clusters)):
        dt = max(
            0.01, _note_time(clusters[t_idx][0]) - _note_time(clusters[t_idx - 1][0])
        )
        time_weight = 1.65 if dt < 0.25 else (1.0 if dt < 0.85 else 0.35)
        if use_input_prior:
            time_weight *= 0.45
        prev_anchors = [anchor(v) for v in cluster_voicings[t_idx - 1]]
        curr_costs: list[float] = []
        curr_ptrs: list[int] = []

        prev_clusters = clusters[t_idx - 1]
        curr_clusters = clusters[t_idx]
        is_mono_pair = len(prev_clusters) == 1 and len(curr_clusters) == 1
        prev_mono_pitch = (
            _note_pitch(prev_clusters[0], open_midi) if is_mono_pair else -1
        )
        gliss_from = (
            curr_clusters[0].get("_acoustic_gliss_from_pitch") if is_mono_pair else None
        )
        legato_from = (
            curr_clusters[0].get("_acoustic_legato_from_pitch")
            if is_mono_pair
            else None
        )
        has_gliss_cue = gliss_from is not None and int(gliss_from) == prev_mono_pitch
        has_legato_cue = legato_from is not None and int(legato_from) == prev_mono_pitch

        for v_curr in cluster_voicings[t_idx]:
            u_cost = unary_cost(clusters[t_idx], v_curr)
            f_curr, s_curr = anchor(v_curr)
            best_val = 1e18
            best_p = 0
            for p_idx, (f_prev, s_prev) in enumerate(prev_anchors):
                phys_df = directional_physical_fret_distance(f_prev, f_curr)
                ds = abs(s_curr - s_prev)
                trans = time_weight * (
                    0.44 * phys_df + 0.35 * (max(0.0, phys_df - 2.6) ** 1.4) + 0.22 * ds
                )
                if is_mono_pair and (has_gliss_cue or has_legato_cue):
                    prev_s_i, prev_f_i = cluster_voicings[t_idx - 1][p_idx][0]
                    curr_s_i, curr_f_i = v_curr[0]
                    raw_df = curr_f_i - prev_f_i
                    same_string_ok = (
                        curr_s_i == prev_s_i
                        and curr_f_i > 0
                        and 1 <= abs(raw_df) <= 5
                        and (raw_df > 0 or prev_f_i > 0)
                    )
                    if has_gliss_cue:
                        trans += -2.4 if same_string_ok else 1.2
                    else:
                        trans += -1.6 if same_string_ok else 0.7
                val = dp[t_idx - 1][p_idx] + trans + u_cost
                if val < best_val:
                    best_val = val
                    best_p = p_idx
            curr_costs.append(best_val)
            curr_ptrs.append(best_p)

        dp.append(curr_costs)
        backptr.append(curr_ptrs)

    chosen_indices: list[int] = [0] * len(clusters)
    chosen_indices[-1] = int(np.argmin(dp[-1]))
    for t_idx in range(len(clusters) - 1, 0, -1):
        chosen_indices[t_idx - 1] = backptr[t_idx][chosen_indices[t_idx]]

    decoded: list[dict[str, Any]] = []
    for t_idx, (c, v_idx) in enumerate(zip(clusters, chosen_indices)):
        voicing = cluster_voicings[t_idx][v_idx]
        t_snap = _note_time(c[0])
        for n, (s, f) in zip(c, voicing):
            item = _set_time_dur_sf(n, t_snap, _note_dur(n), s, f)
            item["midi"] = _note_pitch(n, open_midi)
            decoded.append(item)

    return sanitize_same_string_intervals(decoded)


def separate_repeating_loop_and_lead(
    notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    grid_step_sec: float = 0.25,
    block_duration_sec: float = 2.0,
    min_loop_lag_sec: float = 3.0,
    top_k_similar: int = 5,
    loop_similarity_threshold: float = 0.45,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Separate a repeating loop/ostinato chord bed from non-repeating Lead solo lines.

    Implements a symbolic/spectral REPET-SIM (Repeating Pattern Extraction Technique
    via Similarity Matrix) pass over sliding phrase blocks:
    1. Builds a sliding block pitch-profile matrix across the song.
    2. For each time step, finds the ``top_k_similar`` non-adjacent blocks separated
       by at least ``min_loop_lag_sec`` and computes the median repeating pitch mask.
    3. Notes matching the repeating background chord template (especially lower/mid
       chord voicings that recur across >= 3 loop cycles) are assigned to
       ``loop_notes``, while non-repeating melodic/solo notes (and primary intro
       melody hooks) are assigned to ``lead_notes``.
    """
    if not notes:
        return [], [], {"loop_note_count": 0, "lead_note_count": 0}

    ordered = sorted(
        (dict(n) for n in notes),
        key=lambda n: (_note_time(n), _note_pitch(n, open_midi)),
    )
    max_t = max(_note_time(n) + _note_dur(n) for n in ordered)
    n_frames = max(1, int(math.ceil(max_t / grid_step_sec)) + 1)
    pitch_min = 36
    pitch_max = 88
    n_pitches = pitch_max - pitch_min + 1

    roll = np.zeros((n_frames, n_pitches), dtype=np.float32)
    chroma_roll = np.zeros((n_frames, 12), dtype=np.float32)
    for n_idx, n in enumerate(ordered):
        t0 = int(round(_note_time(n) / grid_step_sec))
        t1 = max(
            t0 + 2,
            int(
                round(
                    (_note_time(n) + min(0.75, max(0.35, _note_dur(n)))) / grid_step_sec
                )
            ),
        )
        p = _note_pitch(n, open_midi)
        p_idx = max(0, min(n_pitches - 1, p - pitch_min))
        roll[max(0, t0) : min(n_frames, t1), p_idx] = 1.0
        if p <= 66:
            chroma_roll[max(0, t0) : min(n_frames, t1), p % 12] = 1.0

    block_frames = max(2, int(round(block_duration_sec / grid_step_sec)))
    min_lag_frames = max(2, int(round(min_loop_lag_sec / grid_step_sec)))

    bg_roll = np.zeros_like(roll)
    bg_chroma = np.zeros_like(chroma_roll)
    if n_frames > min_lag_frames + block_frames:
        blocks: list[np.ndarray] = []
        norms: list[float] = []
        for f_idx in range(n_frames):
            end_f = min(n_frames, f_idx + block_frames)
            blk = np.zeros((block_frames, 12), dtype=np.float32)
            blk[: end_f - f_idx] = chroma_roll[f_idx:end_f]
            flat = blk.reshape(-1)
            blocks.append(flat)
            norms.append(float(np.linalg.norm(flat) + 1e-8))
        block_mat = np.stack(blocks, axis=0)
        norm_vec = np.array(norms, dtype=np.float32)
        sim_matrix = (block_mat @ block_mat.T) / np.outer(norm_vec, norm_vec)

        for f_idx in range(n_frames):
            sims = sim_matrix[f_idx].copy()
            lo = max(0, f_idx - min_lag_frames)
            hi = min(n_frames, f_idx + min_lag_frames + 1)
            sims[lo:hi] = -1.0
            valid_neighbors = np.where(sims >= loop_similarity_threshold)[0]
            if len(valid_neighbors) >= 2:
                top_idx = valid_neighbors[
                    np.argsort(sims[valid_neighbors])[-top_k_similar:]
                ]
                bg_roll[f_idx] = np.median(roll[top_idx], axis=0)
                bg_chroma[f_idx] = np.median(chroma_roll[top_idx], axis=0)

    lead_notes: list[dict[str, Any]] = []
    loop_notes: list[dict[str, Any]] = []

    all_times = [_note_time(n) for n in ordered]
    all_pitches = [_note_pitch(n, open_midi) for n in ordered]

    idx = 0
    while idx < len(ordered):
        cluster = [ordered[idx]]
        nxt = idx + 1
        while (
            nxt < len(ordered)
            and (_note_time(ordered[nxt]) - _note_time(cluster[0])) <= 0.030
        ):
            cluster.append(ordered[nxt])
            nxt += 1

        cluster.sort(key=lambda x: _note_pitch(x, open_midi))
        t_c = _note_time(cluster[0])
        top_p = _note_pitch(cluster[-1], open_midi)
        second_p = _note_pitch(cluster[-2], open_midi) if len(cluster) >= 2 else -100

        local_upper = [
            all_pitches[j]
            for j in range(len(ordered))
            if abs(all_times[j] - t_c) <= 2.5 and all_pitches[j] >= 60
        ]
        local_melody_pitch = (
            float(np.percentile(local_upper, 75)) if local_upper else float(top_p)
        )

        for c in cluster:
            p = _note_pitch(c, open_midi)
            f_idx = max(0, min(n_frames - 1, int(round(_note_time(c) / grid_step_sec))))
            p_idx = max(0, min(n_pitches - 1, p - pitch_min))
            bg_score = max(
                float(bg_roll[f_idx, p_idx]),
                0.85 * float(bg_chroma[f_idx, p % 12]) if p <= 64 else 0.0,
            )
            is_top = p == top_p
            is_high_double_stop = (
                p == second_p
                and p >= 62
                and 3 <= (top_p - p) <= 5
                and float(c.get("rms_db", -25.0))
                >= float(cluster[-1].get("rms_db", -25.0)) - 4.5
            )

            if len(cluster) > 1 and not is_top and not is_high_double_stop:
                is_loop_note = True
            elif p <= 55:
                is_loop_note = True
            elif p <= 59 and (local_melody_pitch - float(p)) >= 10.0:
                is_loop_note = True
            elif (
                p <= 60 and bg_score >= 0.45 and (local_melody_pitch - float(p)) >= 7.0
            ):
                is_loop_note = True
            elif (
                p <= 61
                and bg_score >= 0.55
                and float(c.get("attack_rise_db", 5.0)) < 3.5
            ):
                is_loop_note = True
            else:
                is_loop_note = False

            item = dict(c)
            item["repet_background_score"] = round(bg_score, 3)
            item["layer"] = "loop_accompaniment" if is_loop_note else "lead_foreground"
            if is_loop_note:
                loop_notes.append(item)
            else:
                lead_notes.append(item)

        idx = nxt

    report = {
        "input_note_count": len(ordered),
        "lead_note_count": len(lead_notes),
        "loop_note_count": len(loop_notes),
    }
    return lead_notes, loop_notes, report


def consolidate_micro_retriggers(
    notes: list[dict[str, Any]],
    max_gap_sec: float = 0.030,
    max_attack_rise_db: float = 1.0,
) -> tuple[list[dict[str, Any]], int]:
    """Merge back-to-back micro-retrigger splinters on the same string and fret."""
    if not notes:
        return [], 0

    by_string: dict[int, list[dict[str, Any]]] = {}
    for n in notes:
        by_string.setdefault(_note_string(n), []).append(dict(n))

    merged_all: list[dict[str, Any]] = []
    merged_count = 0
    for s, s_notes in by_string.items():
        s_notes.sort(key=_note_time)
        cur = s_notes[0]
        for nxt in s_notes[1:]:
            t_cur = _note_time(cur)
            d_cur = _note_dur(cur)
            t_nxt = _note_time(nxt)
            d_nxt = _note_dur(nxt)
            gap = t_nxt - (t_cur + d_cur)
            rise = float(nxt.get("attack_rise_db", 5.0))
            if (
                _note_fret(cur) == _note_fret(nxt)
                and gap <= max_gap_sec
                and ((t_nxt - t_cur) <= 0.085 or (d_cur <= 0.095 and gap <= 0.020))
                and rise < max_attack_rise_db
            ):
                new_dur = max(d_cur, (t_nxt + d_nxt) - t_cur)
                cur = _set_time_dur_sf(cur, t_cur, new_dur, s, _note_fret(cur))
                merged_count += 1
            else:
                merged_all.append(cur)
                cur = nxt
        merged_all.append(cur)

    merged_all.sort(key=lambda x: (_note_time(x), _note_string(x), _note_fret(x)))
    return sanitize_same_string_intervals(merged_all), merged_count


def suppress_isolated_open_string_glitches(
    notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    window_half_sec: float = 1.6,
    high_box_threshold: float = 10.0,
) -> tuple[list[dict[str, Any]], int]:
    """Re-fret isolated open-string (fret 0) glitches inside high-neck solo phrases."""
    if not notes:
        return [], 0

    ordered = sorted(
        (dict(n) for n in notes),
        key=lambda n: (_note_time(n), _note_string(n)),
    )
    times = [_note_time(n) for n in ordered]
    frets = [_note_fret(n) for n in ordered]
    fixed_count = 0
    out: list[dict[str, Any]] = []

    for i, n in enumerate(ordered):
        if frets[i] == 0:
            local_fretted = [
                frets[j]
                for j in range(len(ordered))
                if j != i
                and frets[j] > 0
                and abs(times[j] - times[i]) <= window_half_sec
            ]
            if len(local_fretted) >= 2:
                local_med = float(np.median(local_fretted))
                if local_med >= high_box_threshold and min(local_fretted) >= 7:
                    p = _note_pitch(n, open_midi)
                    fretted_pos = [
                        (s, f) for s, f in valid_guitar_positions(p, open_midi) if f > 0
                    ]
                    if fretted_pos:
                        best_s, best_f = min(
                            fretted_pos,
                            key=lambda sf: abs(float(sf[1]) - local_med),
                        )
                        n = _set_time_dur_sf(
                            n, _note_time(n), _note_dur(n), best_s, best_f
                        )
                        n["midi"] = p
                        fixed_count += 1
        out.append(n)

    return sanitize_same_string_intervals(out), fixed_count


_PITCH_CLASS_NAMES: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "Eb",
    "E",
    "F",
    "F#",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)


def generate_fret_hand_anchors(
    notes: list[dict[str, Any]],
    min_interval_sec: float = 0.40,
) -> list[dict[str, Any]]:
    """Generate 4-fret left-hand position anchors for FeedBack's 2D/3D highway."""
    if not notes:
        return []
    ordered = sorted(notes, key=_note_time)
    anchors: list[dict[str, Any]] = []
    cur_anchor: int | None = None
    last_t = -10.0

    for i, n in enumerate(ordered):
        t = _note_time(n)
        f = _note_fret(n)
        if f <= 0:
            continue
        if cur_anchor is not None and cur_anchor <= f <= cur_anchor + 3:
            continue
        if (t - last_t) < min_interval_sec and anchors:
            low_f = min(f, anchors[-1]["fret"])
            anchors[-1]["fret"] = max(1, min(20, low_f))
            cur_anchor = anchors[-1]["fret"]
            continue
        window_frets = [
            _note_fret(m)
            for m in ordered[i : min(len(ordered), i + 6)]
            if _note_fret(m) > 0
        ]
        min_w = min(window_frets) if window_frets else f
        max_w = max(window_frets) if window_frets else f
        box_f = max(1, min(20, min_w if (max_w - min_w) <= 3 else max(1, f - 1)))
        if box_f != cur_anchor:
            anchors.append(
                {
                    "time": round(t, 3),
                    "fret": int(box_f),
                    "width": 4,
                }
            )
            cur_anchor = box_f
            last_t = t

    return anchors


def detect_chord_shapes(
    notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Identify chord templates and timed chord shapes from simultaneous note clusters."""
    from src.formatting.chord_shapes import recognize_chord_shapes

    templates, shapes = recognize_chord_shapes(notes, open_midi)
    return templates, [
        {key: value for key, value in shape.items() if key != "note_indices"}
        for shape in shapes
    ]


def _compute_sliding_fret_anchors(
    notes: list[dict[str, Any]],
    window_half_sec: float = 2.0,
    default_center: float = 5.0,
) -> dict[int, float]:
    """Compute a sliding-window (+/- 2.0s) median fret trajectory across Pass-1 notes."""
    times = [_note_time(n) for n in notes]
    frets = [_note_fret(n) for n in notes]
    anchors: dict[int, float] = {}
    for i, t in enumerate(times):
        local_frets = [
            frets[j]
            for j in range(len(notes))
            if frets[j] > 0 and abs(times[j] - t) <= window_half_sec
        ]
        anchors[i] = (
            float(np.median(local_frets)) if local_frets else float(default_center)
        )
    return anchors


def refine_lead_tab(
    notes: list[dict[str, Any]],
    guitar_audio: np.ndarray,
    sample_rate: int,
    lead_audio: np.ndarray | None = None,
    rhythm_audio: np.ndarray | None = None,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    extract_lead_only: bool = True,
    preferred_fret_center: float | None = None,
    monophonic_looper_mode: bool = False,
    num_passes: int = 2,
    auxiliary_candidates: list[Any] | None = None,
    use_spectrogram_gate: bool = False,
    detect_techniques: bool = False,
    corroborated_events: list[tuple[float, int]] | None = None,
    secondary_tart_notes: list[dict[str, Any]] | None = None,
    muscriptor_notes: list[dict[str, Any]] | None = None,
    onset_shift_sec: float = 0.0,
    protect_repeated_attacks: bool = False,
    *,
    technique_head_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the multi-stage Lead-Tab refinement pipeline with optional 2-pass smoothing."""
    repaired, pitch_repairs = repair_pitch_mismatches_and_chord_swaps(
        notes, open_midi=open_midi
    )
    consensus_notes, consensus_stats = merge_multidetector_candidates(
        repaired,
        auxiliary_candidates,
        guitar_audio,
        sample_rate,
        open_midi=open_midi,
    )
    muscriptor_consensus_stats = {
        "agreed_notes": 0,
        "pruned_uncorroborated_masked": 0,
        "rescued_gap_notes": 0,
    }
    effective_corroborated = corroborated_events
    if muscriptor_notes and guitar_audio.size > 0:
        (
            consensus_notes,
            muscriptor_consensus_stats,
            ms_corr_events,
        ) = fuse_muscriptor_and_stage1_consensus(
            consensus_notes,
            muscriptor_notes,
            guitar_audio,
            sample_rate,
            rhythm_audio=rhythm_audio,
            open_midi=open_midi,
        )
        if effective_corroborated is None and ms_corr_events:
            effective_corroborated = ms_corr_events
    dual_recovered = 0
    if secondary_tart_notes and effective_corroborated and guitar_audio.size > 0:
        consensus_notes, dual_recovered = recover_dual_consensus_notes(
            consensus_notes,
            secondary_tart_notes,
            effective_corroborated,
            guitar_audio,
            sample_rate,
            open_midi=open_midi,
        )
    vibrato_stats = {"merged_vibrato": 0, "merged_wobbles": 0}
    black_space_pruned = 0
    stage_notes = consensus_notes
    if use_spectrogram_gate and guitar_audio.size > 0:
        stage_notes, vibrato_stats = merge_vibrato_splinters_and_wobbles(
            stage_notes, guitar_audio, sample_rate, open_midi=open_midi
        )
        stage_notes, black_space_pruned = prune_black_space_phantoms(
            stage_notes,
            guitar_audio,
            sample_rate,
            open_midi=open_midi,
            corroborated_events=effective_corroborated,
        )
    semitone_fixed, semitone_repairs = verify_and_correct_semitone_bleed(
        stage_notes, guitar_audio, sample_rate, open_midi=open_midi
    )
    de_echoed, filter_stats = suppress_delay_echoes_and_harmonic_ghosts(
        semitone_fixed,
        guitar_audio,
        sample_rate,
        open_midi=open_midi,
        corroborated_events=effective_corroborated,
        protect_repeated_attacks=protect_repeated_attacks,
    )
    attributed = score_lead_voice_attribution(
        de_echoed,
        guitar_audio,
        sample_rate,
        lead_audio=lead_audio,
        rhythm_audio=rhythm_audio,
        open_midi=open_midi,
        monophonic_looper_mode=monophonic_looper_mode,
    )
    working = filter_lead_arrangement(attributed) if extract_lead_only else attributed
    if guitar_audio.size > 0 and working:
        working = annotate_pre_viterbi_technique_cues(
            working,
            guitar_audio,
            sample_rate,
            open_midi=open_midi,
        )
    decoded = viterbi_decode_fretboard(
        working,
        open_midi=open_midi,
        preferred_fret_center=preferred_fret_center,
    )

    pass2_echoes_removed = 0
    open_glitches_fixed = 0
    retriggers_merged = 0
    if num_passes >= 2 and len(decoded) >= 4:
        anchors = _compute_sliding_fret_anchors(
            decoded,
            window_half_sec=2.0,
            default_center=preferred_fret_center or 5.0,
        )
        reanchored: list[dict[str, Any]] = []
        chord_member_idxs: set[int] = set()
        c_i = 0
        while c_i < len(decoded):
            c_j = c_i + 1
            while (
                c_j < len(decoded)
                and abs(_note_time(decoded[c_j]) - _note_time(decoded[c_i])) <= 0.022
            ):
                c_j += 1
            if c_j - c_i >= 2:
                grp = decoded[c_i:c_j]
                grp_pos = [_note_fret(m) for m in grp if _note_fret(m) > 0]
                grp_span = (max(grp_pos) - min(grp_pos)) if grp_pos else 0
                has_open = any(_note_fret(m) == 0 for m in grp)
                local_c = anchors.get(c_i, 5.0)
                if grp_span <= 3 and (not has_open or local_c < 10.0):
                    chord_member_idxs.update(range(c_i, c_j))
            c_i = c_j

        for idx, n in enumerate(decoded):
            item = dict(n)
            if idx in chord_member_idxs:
                reanchored.append(item)
                continue
            cur_f = _note_fret(item)
            local_box = anchors.get(idx, float(cur_f))
            if (cur_f > 0 and abs(float(cur_f) - local_box) > 4.5) or (
                cur_f == 0 and local_box >= 10.0
            ):
                p = _note_pitch(item, open_midi)
                candidates = [
                    (s, f)
                    for s, f in valid_guitar_positions(p, open_midi)
                    if f > 0 or local_box < 10.0
                ]
                if candidates:
                    best_s, best_f = min(
                        candidates, key=lambda sf: abs(float(sf[1]) - local_box)
                    )
                    item = _set_time_dur_sf(
                        item, _note_time(item), _note_dur(item), best_s, best_f
                    )
                    item["local_box_anchor"] = round(float(local_box), 2)
            reanchored.append(item)
        decoded = viterbi_decode_fretboard(
            reanchored,
            open_midi=open_midi,
            preferred_fret_center=preferred_fret_center,
        )
        decoded, open_glitches_fixed = suppress_isolated_open_string_glitches(
            decoded, open_midi=open_midi
        )
        decoded, retriggers_merged = consolidate_micro_retriggers(decoded)

    if onset_shift_sec != 0.0:
        shifted: list[dict[str, Any]] = []
        for n in decoded:
            new_t = max(0.0, round(_note_time(n) + float(onset_shift_sec), 4))
            shifted.append(
                _set_time_dur_sf(n, new_t, _note_dur(n), _note_string(n), _note_fret(n))
            )
        decoded = sanitize_same_string_intervals(shifted)

    technique_counts: dict[str, int] = {}
    head_receipt: dict[str, str] = {}
    if detect_techniques and guitar_audio.size > 0:
        override: dict[str, Any] = (
            {"technique_head_path": technique_head_path, "head_receipt": head_receipt}
            if technique_head_path
            else {}
        )
        decoded, technique_counts = detect_guitar_techniques(
            decoded, guitar_audio, sample_rate, open_midi=open_midi, **override
        )

    report = {
        "input_note_count": len(notes),
        "pitch_repairs": pitch_repairs,
        "consensus_stats": consensus_stats,
        "muscriptor_consensus_stats": muscriptor_consensus_stats,
        "dual_consensus_recovered": dual_recovered,
        "vibrato_stats": vibrato_stats,
        "black_space_pruned": black_space_pruned,
        "semitone_bleed_repairs": semitone_repairs,
        "filter_stats": filter_stats,
        "pass2_echoes_removed": pass2_echoes_removed,
        "open_glitches_fixed": open_glitches_fixed,
        "retriggers_merged": retriggers_merged,
        "technique_counts": technique_counts,
        "technique_head": head_receipt,
        "num_passes": max(1, int(num_passes)),
        "onset_shift_sec": round(float(onset_shift_sec), 4),
        "post_filter_note_count": len(de_echoed),
        "output_note_count": len(decoded),
    }
    return decoded, report
