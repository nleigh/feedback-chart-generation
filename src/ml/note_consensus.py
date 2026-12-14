"""Multi-detector note consensus, vibrato splinter merging, and phantom pruning."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.ml.guitar_acoustics import (
    STANDARD_OPEN_MIDI,
    _cqt_and_flux_note_metrics,
    compute_stereo_cqt_and_flux,
)
from src.ml.tab_note_acoustics import (
    _is_corroborated_event,
    _note_dur,
    _note_fret,
    _note_pitch,
    _note_string,
    _note_time,
    _set_time_dur_sf,
    annotate_note_acoustics,
    valid_guitar_positions,
)


def merge_multidetector_candidates(
    primary_notes: list[dict[str, Any]],
    auxiliary_candidates: list[Any] | None,
    audio: np.ndarray,
    sample_rate: int,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    onset_tolerance_sec: float = 0.055,
    replacement_margin_db: float = 6.5,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Fuse primary TART notes with auxiliary Basic Pitch / detector candidates.

    Verifies candidate notes against the 139 ms H1 + 70 ms H2 stereo-power spectrum:
    1. If a primary note and an auxiliary candidate share an onset (within
       ``onset_tolerance_sec``) with different pitches, replaces the primary pitch
       when the auxiliary pitch's ``H1 + 0.5 * H2`` exceeds the primary's by at
       least ``replacement_margin_db`` (e.g., recovering a mis-pitched G3 vs D4).
    2. If an auxiliary candidate falls in an unpredicted gap and exhibits strong
       fundamental + harmonic attack (``h1_db >= -35 dB``, ``h2_db >= -44 dB``,
       ``attack_rise_db >= 2.5 dB``), inserts it into the note stream.
    """
    stats = {"replaced_pitches": 0, "inserted_notes": 0}
    if not auxiliary_candidates or audio.size == 0:
        return [dict(n) for n in primary_notes], stats

    norm_aux: list[dict[str, Any]] = []
    for item in auxiliary_candidates:
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            t_start = float(item[0])
            t_stop = float(item[1])
            pitch = int(round(float(item[2])))
            strength = float(item[3]) if len(item) >= 4 else 0.7
            dur = max(0.05, t_stop - t_start)
        elif isinstance(item, dict):
            t_start = _note_time(item)
            dur = _note_dur(item)
            pitch = _note_pitch(item, open_midi)
            raw_strength = item.get("strength")
            raw_conf = item.get("confidence")
            strength = float(
                raw_strength
                if raw_strength is not None
                else (raw_conf if raw_conf is not None else 0.7)
            )
        else:
            continue
        pos = valid_guitar_positions(pitch, open_midi)
        if not pos:
            continue
        s0, f0 = pos[len(pos) // 2]
        norm_aux.append(
            {
                "t": round(t_start, 4),
                "d": round(dur, 4),
                "string": s0,
                "fret": f0,
                "midi": pitch,
                "strength": strength,
            }
        )

    if not norm_aux:
        return [dict(n) for n in primary_notes], stats

    ann_prim = annotate_note_acoustics(primary_notes, audio, sample_rate, open_midi)
    ann_aux = annotate_note_acoustics(norm_aux, audio, sample_rate, open_midi)

    merged = [dict(n) for n in ann_prim]
    for aux in ann_aux:
        t_aux = _note_time(aux)
        p_aux = _note_pitch(aux, open_midi)
        aux_score = float(aux.get("h1_db", -60.0)) + 0.5 * float(
            aux.get("h2_db", -60.0)
        )

        # Check if already matched in pitch and time
        if any(
            abs(_note_time(m) - t_aux) <= onset_tolerance_sec
            and _note_pitch(m, open_midi) == p_aux
            for m in merged
        ):
            continue

        # Check for single-note pitch replacement at identical onset
        coincident = [
            (idx, m)
            for idx, m in enumerate(merged)
            if abs(_note_time(m) - t_aux) <= onset_tolerance_sec
        ]
        if len(coincident) == 1:
            c_idx, c_note = coincident[0]
            prim_h1 = float(c_note.get("h1_db", -60.0))
            prim_h2 = float(c_note.get("h2_db", -60.0))
            prim_score = prim_h1 + 0.5 * prim_h2
            if (
                prim_h1 < -40.0
                and prim_h2 < -42.0
                and (aux_score - prim_score) >= replacement_margin_db
                and float(aux.get("h1_db", -60.0)) >= -36.0
                and abs(p_aux - _note_pitch(c_note, open_midi)) != 12
            ):
                pos = valid_guitar_positions(p_aux, open_midi)
                if pos:
                    cur_f = _note_fret(c_note)
                    best_s, best_f = min(pos, key=lambda sf: abs(sf[1] - cur_f))
                    updated = _set_time_dur_sf(
                        c_note,
                        _note_time(c_note),
                        _note_dur(c_note),
                        best_s,
                        best_f,
                    )
                    updated["midi"] = p_aux
                    updated.pop("audiofret_probs", None)
                    merged[c_idx] = updated
                    stats["replaced_pitches"] += 1
            continue

        if not coincident:
            sustaining_same_or_sub = any(
                _note_time(m) < t_aux < (_note_time(m) + _note_dur(m))
                and _note_pitch(m, open_midi) in (p_aux, p_aux - 12)
                for m in merged
            )
            min_rise = 4.5 if sustaining_same_or_sub else 4.2
            if (
                float(aux.get("h1_db", -60.0)) >= -31.0
                and float(aux.get("h2_db", -60.0)) >= -42.0
                and float(aux.get("attack_rise_db", 0.0)) >= min_rise
                and float(aux.get("strength", 0.7)) >= 0.65
            ):
                merged.append(dict(aux))
                stats["inserted_notes"] += 1

    merged.sort(key=lambda n: (_note_time(n), _note_pitch(n, open_midi)))
    return merged, stats


def merge_vibrato_splinters_and_wobbles(
    notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    max_gap_sec: float = 0.070,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Merge sustained vibrato splits and semitone decay wobbles before filtering."""
    if len(notes) < 2 or audio.size == 0:
        return [dict(n) for n in notes], {
            "merged_vibrato": 0,
            "merged_wobbles": 0,
        }

    annotated = annotate_note_acoustics(notes, audio, sample_rate, open_midi=open_midi)
    db, flux, hop_sec = compute_stereo_cqt_and_flux(audio, sample_rate)
    for n in annotated:
        ndb, spk, cr, fr = _cqt_and_flux_note_metrics(
            db, flux, hop_sec, _note_time(n), _note_dur(n), _note_pitch(n, open_midi)
        )
        n["cqt_db"] = round(ndb, 2)
        n["cqt_sim_peak_db"] = round(spk, 2)
        n["cqt_rise_db"] = round(cr, 2)
        n["flux_ratio"] = round(fr, 2)

    ordered = sorted(
        annotated, key=lambda x: (_note_time(x), _note_pitch(x, open_midi))
    )
    cluster_sizes: list[int] = []
    for i, n in enumerate(ordered):
        ti = _note_time(n)
        c_sz = sum(1 for m in ordered if abs(_note_time(m) - ti) <= 0.035)
        cluster_sizes.append(c_sz)

    merged_out: list[dict[str, Any]] = []
    merged_cluster_sizes: list[int] = []
    merged_vib = 0
    merged_wob = 0

    for idx_ord, n in enumerate(ordered):
        t_cur = _note_time(n)
        d_cur = _note_dur(n)
        p_cur = _note_pitch(n, open_midi)
        c_cur = cluster_sizes[idx_ord]
        did_merge = False
        for prev_idx in range(len(merged_out) - 1, -1, -1):
            prev = merged_out[prev_idx]
            t_prev = _note_time(prev)
            if t_cur - t_prev > 1.45:
                break
            d_prev = _note_dur(prev)
            prev_end = t_prev + d_prev
            gap = t_cur - prev_end
            p_prev = _note_pitch(prev, open_midi)
            if (
                p_cur == p_prev
                and gap <= max_gap_sec
                and c_cur == 1
                and merged_cluster_sizes[prev_idx] == 1
            ):
                atk_cur = float(n.get("attack_rise_db", 0.0))
                cr_cur = float(n.get("cqt_rise_db", 0.0))
                fr_cur = float(n.get("flux_ratio", 0.0))
                h1_cur = float(n.get("h1_db", -90.0))
                h1_prev = float(prev.get("h1_db", -90.0))
                is_decay_splinter = (
                    atk_cur < 0.8
                    and cr_cur < 1.8
                    and fr_cur < 2.4
                    and h1_cur <= h1_prev + 0.5
                )
                if is_decay_splinter:
                    new_d = round(max(prev_end, t_cur + d_cur) - t_prev, 4)
                    merged_out[prev_idx] = _set_time_dur_sf(
                        prev, t_prev, new_d, _note_string(prev), _note_fret(prev)
                    )
                    merged_vib += 1
                    did_merge = True
                    break
            if (
                abs(p_cur - p_prev) == 1
                and gap <= 0.045
                and c_cur == 1
                and merged_cluster_sizes[prev_idx] == 1
                and float(n.get("flux_ratio", 0.0)) < 2.0
                and float(n.get("attack_rise_db", 0.0)) < 0.8
                and float(n.get("cqt_db", -60.0))
                < float(prev.get("cqt_db", -60.0)) - 2.5
            ):
                new_d = round(max(prev_end, t_cur + d_cur) - t_prev, 4)
                merged_out[prev_idx] = _set_time_dur_sf(
                    prev, t_prev, new_d, _note_string(prev), _note_fret(prev)
                )
                merged_wob += 1
                did_merge = True
                break
        if not did_merge:
            merged_out.append(dict(n))
            merged_cluster_sizes.append(c_cur)

    return merged_out, {
        "merged_vibrato": merged_vib,
        "merged_wobbles": merged_wob,
    }


def prune_black_space_phantoms(
    notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    corroborated_events: list[tuple[float, int]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Prune floating detector notes sitting over empty CQT background."""
    if not notes or audio.size == 0:
        return [dict(n) for n in notes], 0

    annotated = annotate_note_acoustics(notes, audio, sample_rate, open_midi=open_midi)
    db, flux, hop_sec = compute_stereo_cqt_and_flux(audio, sample_rate)
    rms_val = float(np.sqrt(np.mean(np.square(audio.astype(np.float64))) + 1e-12))
    stem_rms_db = 20.0 * math.log10(rms_val + 1e-12)
    kept: list[dict[str, Any]] = []
    dropped = 0

    for n in annotated:
        p = _note_pitch(n, open_midi)
        t_n = _note_time(n)
        ndb, spk, cr, fr = _cqt_and_flux_note_metrics(
            db, flux, hop_sec, t_n, _note_dur(n), p
        )
        n["cqt_db"] = round(ndb, 2)
        n["cqt_sim_peak_db"] = round(spk, 2)
        n["cqt_rise_db"] = round(cr, 2)
        n["flux_ratio"] = round(fr, 2)

        if _is_corroborated_event(t_n, p, corroborated_events):
            kept.append(dict(n))
            continue

        hi_bonus = min(4.5, max(0.0, (p - 70) * 0.55))
        cqt_floor = -36.0 - hi_bonus
        rel_gap_limit = 17.0 + 0.5 * hi_bonus
        h1_db = float(n.get("h1_db", -90.0))
        h2_db = float(n.get("h2_db", -90.0))
        best_harmonic_db = max(h1_db, h2_db - 4.0)
        rel_h_floor = min(-48.0, stem_rms_db - 26.0) - hi_bonus

        is_dark_cqt = (ndb < cqt_floor) or (
            ndb < -30.0 - hi_bonus and (spk - ndb) > rel_gap_limit
        )
        if is_dark_cqt and best_harmonic_db < rel_h_floor:
            dropped += 1
            continue
        kept.append(dict(n))

    return kept, dropped


def recover_dual_consensus_notes(
    primary_notes: list[dict[str, Any]],
    secondary_notes: list[dict[str, Any]] | None,
    corroborated_events: list[tuple[float, int]] | None,
    audio: np.ndarray,
    sample_rate: int,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    *,
    gap_tolerance_sec: float = 0.045,
    min_cqt_db: float = -26.0,
    max_rel_gap_db: float = 16.0,
) -> tuple[list[dict[str, Any]], int]:
    """Recover gap notes detected by both a secondary stem and a third neural model."""
    if not secondary_notes or not corroborated_events or audio.size == 0:
        return [dict(n) for n in primary_notes], 0

    db, flux, hop_sec = compute_stereo_cqt_and_flux(audio, sample_rate)
    out = [dict(n) for n in primary_notes]
    recovered = 0
    for cand in secondary_notes:
        ct = _note_time(cand)
        cp = _note_pitch(cand, open_midi)
        if any(
            abs(ct - _note_time(existing)) <= 0.060
            and cp == _note_pitch(existing, open_midi)
            for existing in out
        ):
            continue
        if any(abs(ct - _note_time(existing)) <= gap_tolerance_sec for existing in out):
            continue
        if not _is_corroborated_event(ct, cp, corroborated_events, tol_sec=0.065):
            continue
        ndb, spk, _cr, _fr = _cqt_and_flux_note_metrics(
            db, flux, hop_sec, ct, _note_dur(cand), cp
        )
        if ndb >= min_cqt_db and (spk - ndb) <= max_rel_gap_db:
            out.append(dict(cand))
            recovered += 1

    out.sort(key=lambda n: (_note_time(n), _note_pitch(n, open_midi)))
    return out, recovered


def fuse_muscriptor_and_stage1_consensus(
    primary_notes: list[dict[str, Any]],
    muscriptor_notes: list[dict[str, Any]] | None,
    audio: np.ndarray,
    sample_rate: int,
    *,
    rhythm_audio: np.ndarray | None = None,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    onset_tolerance_sec: float = 0.055,
    gap_tolerance_sec: float = 0.045,
    prune_uncorroborated_cqt_gap_db: float = 8.5,
    rescue_gap_notes: bool = True,
    rescue_min_flux_ratio: float = 1.35,
    rescue_min_cqt_db: float = -22.0,
    rescue_max_cqt_gap_db: float = 8.0,
    rescue_min_h1_db: float = -40.0,
    rescue_min_lead_rhythm_diff_db: float = -2.0,
) -> tuple[list[dict[str, Any]], dict[str, int], list[tuple[float, int]]]:
    """Perform acoustic-gated Stage-1 and MuScriptor note-level consensus.

    Prunes uncorroborated Stage-1 notes that sit deeply masked underneath a louder
    simultaneous pitch (suppressing overtone and bleed false positives), rescues
    high-prominence MuScriptor-only notes in unpredicted gaps when Lead-stem CQT,
    onset flux, and fundamental energy confirm a real attack, and returns a
    prominence-filtered corroboration event list safe for downstream ghost gates.
    """
    stats = {
        "agreed_notes": 0,
        "pruned_uncorroborated_masked": 0,
        "rescued_gap_notes": 0,
    }
    if not muscriptor_notes or audio.size == 0:
        return [dict(n) for n in primary_notes], stats, []

    norm_ms: list[dict[str, Any]] = []
    for item in muscriptor_notes:
        pitch = _note_pitch(item, open_midi)
        pos = valid_guitar_positions(pitch, open_midi)
        if not pos:
            continue
        t_start = _note_time(item)
        dur = max(0.04, _note_dur(item))
        s0, f0 = pos[len(pos) // 2]
        norm_ms.append(
            {
                "t": round(t_start, 4),
                "d": round(dur, 4),
                "string": s0,
                "fret": f0,
                "midi": pitch,
                "strength": float(item.get("strength", 0.85)),
            }
        )
    if not norm_ms:
        return [dict(n) for n in primary_notes], stats, []

    db, flux, hop_sec = compute_stereo_cqt_and_flux(audio, sample_rate)
    ann_prim = annotate_note_acoustics(primary_notes, audio, sample_rate, open_midi)
    ann_ms = annotate_note_acoustics(norm_ms, audio, sample_rate, open_midi)
    has_rhythm = rhythm_audio is not None and rhythm_audio.size > 0
    ann_ms_rhythm = (
        annotate_note_acoustics(norm_ms, rhythm_audio, sample_rate, open_midi)
        if has_rhythm and rhythm_audio is not None
        else None
    )

    ms_by_pitch: dict[int, list[float]] = {}
    for m in ann_ms:
        ms_by_pitch.setdefault(_note_pitch(m, open_midi), []).append(_note_time(m))

    kept: list[dict[str, Any]] = []
    for n in ann_prim:
        t_n = _note_time(n)
        p_n = _note_pitch(n, open_midi)
        is_corr = any(
            abs(t_m - t_n) <= onset_tolerance_sec for t_m in ms_by_pitch.get(p_n, ())
        )
        if is_corr:
            stats["agreed_notes"] += 1
            kept.append(dict(n))
            continue
        ndb, spk, _cr, _fr = _cqt_and_flux_note_metrics(
            db, flux, hop_sec, t_n, _note_dur(n), p_n
        )
        if (spk - ndb) >= prune_uncorroborated_cqt_gap_db:
            stats["pruned_uncorroborated_masked"] += 1
            continue
        kept.append(dict(n))

    filtered_corr_events: list[tuple[float, int]] = []
    existing_times = [_note_time(n) for n in kept]
    for idx_m, m in enumerate(ann_ms):
        t_m = _note_time(m)
        p_m = _note_pitch(m, open_midi)
        ndb, spk, _cr, fr = _cqt_and_flux_note_metrics(
            db, flux, hop_sec, t_m, _note_dur(m), p_m
        )
        cqt_gap = spk - ndb
        h1_lead = float(m.get("h1_db", -90.0))
        if cqt_gap <= 10.0 and h1_lead >= -42.0:
            filtered_corr_events.append((t_m, p_m))

        if not rescue_gap_notes:
            continue
        if any(abs(t_e - t_m) <= gap_tolerance_sec for t_e in existing_times):
            continue
        if (
            fr < rescue_min_flux_ratio
            or ndb < rescue_min_cqt_db
            or cqt_gap > rescue_max_cqt_gap_db
            or h1_lead < rescue_min_h1_db
        ):
            continue
        if ann_ms_rhythm is not None:
            h1_rhythm = float(ann_ms_rhythm[idx_m].get("h1_db", -90.0))
            if (h1_lead - h1_rhythm) < rescue_min_lead_rhythm_diff_db:
                continue
        rescued = dict(m)
        rescued["source"] = "muscriptor_consensus"
        kept.append(rescued)
        existing_times.append(t_m)
        stats["rescued_gap_notes"] += 1

    kept.sort(key=lambda n: (_note_time(n), _note_pitch(n, open_midi)))
    return kept, stats, filtered_corr_events
