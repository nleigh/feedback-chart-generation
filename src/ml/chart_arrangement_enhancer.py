"""Multi-arrangement, section segmentation, tone switching, DD leveling, and XML/MusicXML I/O."""

from __future__ import annotations

import bisect
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from src.formatting.interchange_techniques import slide_destinations
from src.models.technique_flags import expanded_techniques
from src.models.tuning import base_open_midi
from src.ml.biomechanical_decoder import (
    directional_physical_fret_distance,
    physical_fret_distance,
)
from src.ml.lead_tab_refiner import (
    annotate_note_acoustics,
    compute_stereo_cqt_and_flux,
    detect_guitar_techniques,
    estimate_delay_tap_sec,
    sanitize_same_string_intervals,
    viterbi_decode_fretboard,
)
from src.ml.tab_note_acoustics import valid_guitar_positions
from src.ml.tab_note_utils import (
    STANDARD_OPEN_MIDI,
    clip_note_bend,
    note_dur as _note_dur,
    note_fret as _note_fret,
    note_pitch as _note_midi,
    note_string as _note_string,
    note_time as _note_time,
)

BASS_STANDARD_OPEN_MIDI: tuple[int, ...] = (28, 33, 38, 43, 47, 52)
BASS_TUNING_OFFSETS_6STR: list[int] = [-12, -12, -12, -12, -12, -12]

ACCENT_VELOCITY_THRESHOLD = 108
GHOST_VELOCITY_THRESHOLD = 28
ACCENT_LOCAL_PROMINENCE_DB = 6.0


def segment_song_sections(
    notes: list[dict[str, Any]],
    beats: list[dict[str, Any]] | None = None,
    duration: float = 0.0,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
) -> list[dict[str, Any]]:
    """Segment a song into musical sections (intro, verse, chorus, solo, bridge, riff, outro).

    Uses downbeat-aligned phrase windows, 12-bin pitch-class chroma self-similarity,
    note density, register height, polyphony ratio, and articulation density.
    """
    if duration <= 0.0 and notes:
        duration = max(_note_time(n) + _note_dur(n) for n in notes) + 1.0
    if duration <= 10.0 or not notes:
        return [{"name": "intro", "number": 1, "time": 0.0}]

    downbeats = [
        float(b["time"])
        for b in (beats or [])
        if isinstance(b, dict) and int(b.get("measure", 0)) > 0
    ]
    boundaries: list[float] = [0.0]
    target_phrase_sec = 12.0 if duration >= 48.0 else max(6.0, duration / 4.0)
    if downbeats:
        last_t = 0.0
        for db_t in downbeats:
            if db_t - last_t >= target_phrase_sec and duration - db_t >= 5.0:
                boundaries.append(round(db_t, 4))
                last_t = db_t
    else:
        t_cur = target_phrase_sec
        while t_cur < duration - 5.0:
            boundaries.append(round(t_cur, 4))
            t_cur += target_phrase_sec
    boundaries.append(float(duration))

    n_seg = len(boundaries) - 1
    if n_seg <= 1:
        return [{"name": "intro", "number": 1, "time": 0.0}]

    chromas: list[np.ndarray] = []
    densities: list[float] = []
    med_pitches: list[float] = []
    p90_pitches: list[float] = []
    med_frets: list[float] = []
    mono_ratios: list[float] = []
    lead_tech_counts: list[int] = []
    pm_ratios: list[float] = []

    for i in range(n_seg):
        t0, t1 = boundaries[i], boundaries[i + 1]
        span = max(1.0, t1 - t0)
        w_notes = [n for n in notes if t0 <= _note_time(n) < t1]
        chroma = np.zeros(12, dtype=np.float32)
        if not w_notes:
            chromas.append(chroma)
            densities.append(0.0)
            med_pitches.append(50.0)
            p90_pitches.append(52.0)
            med_frets.append(3.0)
            mono_ratios.append(1.0)
            lead_tech_counts.append(0)
            pm_ratios.append(0.0)
            continue

        pitches = [_note_midi(n, open_midi) for n in w_notes]
        frets = [_note_fret(n) for n in w_notes if _note_fret(n) > 0]
        for p, n in zip(pitches, w_notes):
            chroma[p % 12] += float(_note_dur(n))
        norm = float(np.linalg.norm(chroma))
        if norm > 1e-6:
            chroma /= norm
        chromas.append(chroma)
        densities.append(len(w_notes) / span)
        med_pitches.append(float(np.median(pitches)))
        p90_pitches.append(float(np.percentile(pitches, 90)))
        med_frets.append(float(np.median(frets)) if frets else 2.0)
        unique_t = len({round(_note_time(n), 2) for n in w_notes})
        mono_ratios.append(float(unique_t) / float(len(w_notes)))
        lead_techs = sum(
            1
            for n in w_notes
            if any(
                t_name in (n.get("techniques") or [])
                for t_name in ("bend", "slide", "vibrato", "hammer_on", "pull_off")
            )
        )
        lead_tech_counts.append(lead_techs)
        pms = sum(1 for n in w_notes if "palm_mute" in (n.get("techniques") or []))
        pm_ratios.append(float(pms) / float(len(w_notes)))

    med_density = float(np.median(densities)) if densities else 1.0
    raw_labels: list[str] = []
    for i in range(n_seg):
        t0_i, t1_i = boundaries[i], boundaries[i + 1]
        w_notes_i = [n for n in notes if t0_i <= _note_time(n) < t1_i]
        build_rhythm_cnt = sum(
            1 for n in w_notes_i if n.get("layer") == "loop_build_rhythm"
        )
        build_bass_cnt = sum(
            1 for n in w_notes_i if n.get("layer") == "loop_build_bass"
        )
        if w_notes_i and (build_rhythm_cnt + build_bass_cnt) * 2 >= len(w_notes_i):
            if build_bass_cnt > build_rhythm_cnt:
                raw_labels.append("loop_build_bass")
            else:
                raw_labels.append("loop_build_rhythm")
            continue

        if i == 0:
            if (
                n_seg >= 3
                and mono_ratios[i] >= 0.80
                and (med_pitches[i] >= 62.0 or med_frets[i] >= 9.0)
                and lead_tech_counts[i] >= 2
            ):
                raw_labels.append("solo")
            else:
                raw_labels.append("intro")
            continue
        if i == n_seg - 1 and n_seg >= 3:
            if (
                mono_ratios[i] >= 0.80
                and (med_pitches[i] >= 62.0 or med_frets[i] >= 9.0)
                and lead_tech_counts[i] >= 2
            ):
                raw_labels.append("solo")
            else:
                raw_labels.append("outro")
            continue

        # Compute chroma similarity to other non-endpoint sections
        sims = [
            float(np.dot(chromas[i], chromas[j]))
            for j in range(n_seg)
            if j != i and np.linalg.norm(chromas[j]) > 1e-6
        ]
        max_sim = max(sims) if sims else 0.0

        is_solo = mono_ratios[i] >= 0.78 and (
            med_pitches[i] >= 61.0
            or p90_pitches[i] >= 66.0
            or (med_frets[i] >= 8.5 and lead_tech_counts[i] >= 2)
        )
        if is_solo:
            raw_labels.append("solo")
        elif pm_ratios[i] >= 0.35 or (
            med_pitches[i] <= 48.0 and densities[i] >= med_density
        ):
            raw_labels.append("riff")
        elif max_sim >= 0.78 and densities[i] >= med_density * 1.05:
            raw_labels.append("chorus")
        elif i >= n_seg // 2 and max_sim < 0.62 and densities[i] > 0.2:
            raw_labels.append("bridge")
        else:
            raw_labels.append("verse")

    # Build numbered section list, coalescing consecutive identical non-chorus sections if short
    sections: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for i, label in enumerate(raw_labels):
        t_start = round(float(boundaries[i]), 4)
        if (
            sections
            and sections[-1]["name"] == label
            and label in ("solo", "riff", "bridge")
            and (t_start - float(sections[-1]["time"])) < 16.0
        ):
            continue
        counts[label] = counts.get(label, 0) + 1
        sections.append(
            {
                "name": label,
                "number": counts[label],
                "time": t_start,
            }
        )
    return sections


def detect_section_guitar_tones(
    notes: list[dict[str, Any]],
    sections: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
) -> list[dict[str, Any]]:
    """Classify per-section guitar amp/effect tone presets from harmonic and transient acoustics."""
    if not sections:
        sections = [{"name": "intro", "number": 1, "time": 0.0}]
    if audio.size == 0 or not notes:
        return [
            {
                "time": float(sec["time"]),
                "section": f"{sec['name']}_{sec['number']}",
                "preset": "crunch_rhythm",
                "gain_db": 12.0,
                "delay_ms": 0.0,
                "reverb_mix": 0.15,
            }
            for sec in sections
        ]

    annotated = annotate_note_acoustics(notes, audio, sample_rate, open_midi=open_midi)
    delay_tap = estimate_delay_tap_sec(annotated, open_midi=open_midi)
    delay_ms = round(float(delay_tap) * 1000.0, 1) if delay_tap is not None else 0.0
    duration = float(audio.shape[-1] if audio.ndim == 1 else max(audio.shape)) / float(
        sample_rate
    )

    tones: list[dict[str, Any]] = []
    for idx, sec in enumerate(sections):
        t0 = float(sec["time"])
        t1 = (
            float(sections[idx + 1]["time"])
            if idx + 1 < len(sections)
            else max(t0 + 4.0, duration)
        )
        sec_notes = [n for n in annotated if t0 <= _note_time(n) < t1]
        sec_name = str(sec.get("name", "verse"))

        if not sec_notes:
            preset = (
                "clean_chorus" if sec_name in ("intro", "outro") else "crunch_rhythm"
            )
            tones.append(
                {
                    "time": round(t0, 4),
                    "section": f"{sec_name}_{sec.get('number', 1)}",
                    "preset": preset,
                    "gain_db": 6.0 if preset == "clean_chorus" else 12.0,
                    "delay_ms": delay_ms if sec_name == "solo" else 0.0,
                    "reverb_mix": 0.20,
                }
            )
            continue

        h2_minus_h1 = float(
            np.median([float(n.get("h2_minus_h1_db", -8.0)) for n in sec_notes])
        )
        hf_minus_h1 = float(
            np.median(
                [
                    float(n.get("hf_db", -50.0)) - float(n.get("h1_db", -25.0))
                    for n in sec_notes
                ]
            )
        )
        pm_ratio = sum(
            1 for n in sec_notes if "palm_mute" in (n.get("techniques") or [])
        ) / float(len(sec_notes))

        if (sec_name == "solo" and h2_minus_h1 >= -6.5) or (
            h2_minus_h1 >= -4.5
            and any("bend" in (n.get("techniques") or []) for n in sec_notes)
        ):
            preset = "delay_solo_lead" if delay_ms >= 140.0 else "high_gain_lead"
            gain_db = 22.0
            rev = 0.28
            sec_delay = (
                max(delay_ms, 280.0) if preset == "delay_solo_lead" else delay_ms
            )
        elif (
            (h2_minus_h1 >= -3.5 and hf_minus_h1 >= -24.0)
            or hf_minus_h1 >= -16.5
            or pm_ratio >= 0.25
        ):
            preset = "high_gain_distortion"
            gain_db = 18.0
            rev = 0.14
            sec_delay = 0.0
        elif h2_minus_h1 >= -8.5 or hf_minus_h1 >= -26.0:
            preset = "crunch_rhythm"
            gain_db = 12.0
            rev = 0.16
            sec_delay = 0.0
        else:
            preset = "clean_chorus"
            gain_db = 4.0
            rev = 0.24
            sec_delay = delay_ms

        tones.append(
            {
                "time": round(t0, 4),
                "section": f"{sec_name}_{sec.get('number', 1)}",
                "preset": preset,
                "gain_db": round(gain_db, 1),
                "delay_ms": round(sec_delay, 1),
                "reverb_mix": round(rev, 2),
                "h2_minus_h1_db": round(h2_minus_h1, 2),
            }
        )
    return tones


def build_guitarless_backing_audio(
    mix_audio: np.ndarray,
    guitar_audio: np.ndarray,
    stems_map: dict[str, str] | None = None,
    sample_rate: int = 44100,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct a 'Minus-One' guitarless play-along backing track from non-guitar stems or STFT subtraction."""
    import librosa
    import soundfile as sf

    mix_arr = np.asarray(mix_audio, dtype=np.float32)
    if mix_arr.ndim == 1:
        mix_arr = np.stack([mix_arr, mix_arr], axis=-1)
    elif mix_arr.shape[0] <= 2 and mix_arr.shape[1] > mix_arr.shape[0]:
        mix_arr = mix_arr.T
    if mix_arr.shape[1] == 1:
        mix_arr = np.repeat(mix_arr, 2, axis=1)
    n_samples = len(mix_arr)

    used_stems: list[str] = []
    if isinstance(stems_map, dict):
        acc = np.zeros_like(mix_arr, dtype=np.float32)
        for s_name in ("drums", "bass", "vocals", "piano", "other"):
            s_path = stems_map.get(s_name)
            if not s_path or not Path(s_path).is_file():
                continue
            s_data, s_sr = sf.read(str(s_path), dtype="float32", always_2d=True)
            if int(s_sr) != int(sample_rate):
                l_ch = librosa.resample(
                    s_data[:, 0], orig_sr=int(s_sr), target_sr=int(sample_rate)
                )
                r_ch = librosa.resample(
                    s_data[:, 1 if s_data.shape[1] > 1 else 0],
                    orig_sr=int(s_sr),
                    target_sr=int(sample_rate),
                )
                s_data = np.stack([l_ch, r_ch], axis=-1).astype(np.float32)
            elif s_data.shape[1] == 1:
                s_data = np.repeat(s_data, 2, axis=1)
            m = min(n_samples, len(s_data))
            acc[:m] += s_data[:m, :2]
            used_stems.append(s_name)
        if len(used_stems) >= 2:
            pk = float(np.max(np.abs(acc)))
            if pk > 0.98:
                acc = (acc * (0.98 / pk)).astype(np.float32)
            return acc, {"mode": "non_guitar_stem_sum", "stems_summed": used_stems}

    g_arr = np.asarray(guitar_audio, dtype=np.float32)
    if g_arr.ndim == 1:
        g_arr = np.stack([g_arr, g_arr], axis=-1)
    elif g_arr.shape[0] <= 2 and g_arr.shape[1] > g_arr.shape[0]:
        g_arr = g_arr.T
    if g_arr.shape[1] == 1:
        g_arr = np.repeat(g_arr, 2, axis=1)

    m = min(n_samples, len(g_arr))
    out = mix_arr.copy()
    n_fft = 2048
    hop = 512
    for ch in range(min(2, out.shape[1])):
        sm = librosa.stft(mix_arr[:m, ch], n_fft=n_fft, hop_length=hop)
        sg = librosa.stft(g_arr[:m, ch], n_fft=n_fft, hop_length=hop)
        cross = np.mean(sm * np.conj(sg), axis=1, keepdims=True)
        pg = np.mean(np.abs(sg) ** 2, axis=1, keepdims=True) + 1e-8
        gain = np.clip(np.real(cross / pg), 0.0, 1.15)
        sub_stft = sm - gain * sg
        out[:m, ch] = librosa.istft(sub_stft, hop_length=hop, length=m).astype(
            np.float32
        )
    pk = float(np.max(np.abs(out)))
    if pk > 0.98:
        out = (out * (0.98 / pk)).astype(np.float32)
    return out, {"mode": "spectral_guitar_subtraction", "stems_summed": []}


def generate_dynamic_difficulty_levels(
    notes: list[dict[str, Any]],
    beats: list[dict[str, Any]] | None = None,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    *,
    duration: float | None = None,
) -> list[dict[str, Any]]:
    """Synthesize 5 monotonic Dynamic Difficulty (DD) tiers for Riff Repeater progression."""
    ordered = sorted(
        (dict(n) for n in notes),
        key=lambda x: (_note_time(x), _note_midi(x, open_midi)),
    )
    if not ordered:
        return [
            {
                "level": lvl,
                "difficulty": round(lvl * 0.2, 2),
                "name": label,
                "note_count": 0,
                "notes": [],
            }
            for lvl, label in (
                (1, "Root Anchor"),
                (2, "Quarter Skeleton"),
                (3, "Eighth Phrasing"),
                (4, "Main Transcription"),
                (5, "Full Mastery"),
            )
        ]

    # Group simultaneous chord clusters within 30ms
    clusters: list[list[int]] = []
    for idx, n in enumerate(ordered):
        if (
            clusters
            and abs(_note_time(n) - _note_time(ordered[clusters[-1][0]])) <= 0.030
        ):
            clusters[-1].append(idx)
        else:
            clusters.append([idx])

    beat_times = sorted(
        float(b["time"]) for b in (beats or []) if isinstance(b, dict) and "time" in b
    )

    def _near_beat(t_val: float, tol: float = 0.075) -> bool:
        if not beat_times:
            return True
        pos = bisect.bisect_left(beat_times, t_val)
        if pos < len(beat_times) and abs(beat_times[pos] - t_val) <= tol:
            return True
        return pos > 0 and abs(beat_times[pos - 1] - t_val) <= tol

    lvl_indices: dict[int, set[int]] = {
        1: set(),
        2: set(),
        3: set(),
        4: set(),
        5: set(range(len(ordered))),
    }

    def _pick_smooth_cluster_note(c_idxs: list[int], prev_fret: int | None) -> int:
        if len(c_idxs) == 1 or prev_fret is None:
            return c_idxs[0]

        def _score(idx: int) -> tuple[float, int]:
            f_val = _note_fret(ordered[idx])
            jump = (
                0.0
                if (f_val == 0 or prev_fret == 0)
                else physical_fret_distance(float(prev_fret), float(f_val))
            )
            root_bonus = -0.35 if idx == c_idxs[0] else 0.0
            return (jump + root_bonus, idx)

        return min(c_idxs, key=_score)

    last_t1 = -10.0
    last_f1: int | None = None
    for c_pos, c_idxs in enumerate(clusters):
        t_c = _note_time(ordered[c_idxs[0]])
        if t_c - last_t1 >= 0.85 and (_near_beat(t_c, 0.09) or t_c - last_t1 >= 1.35):
            cand_idx = _pick_smooth_cluster_note(c_idxs, last_f1)
            cand_f = _note_fret(ordered[cand_idx])
            if (
                last_f1 is not None
                and cand_f > 0
                and last_f1 > 0
                and physical_fret_distance(float(last_f1), float(cand_f)) > 5.0
                and (t_c - last_t1) < 1.30
                and c_pos + 1 < len(clusters)
            ):
                nxt_idxs = clusters[c_pos + 1]
                t_nxt = _note_time(ordered[nxt_idxs[0]])
                nxt_cand = _pick_smooth_cluster_note(nxt_idxs, last_f1)
                nxt_f = _note_fret(ordered[nxt_cand])
                if (t_nxt - t_c) <= 0.35 and (
                    nxt_f == 0
                    or physical_fret_distance(float(last_f1), float(nxt_f)) <= 3.0
                ):
                    continue
            lvl_indices[1].add(cand_idx)
            last_t1 = t_c
            if cand_f > 0:
                last_f1 = cand_f
    if not lvl_indices[1]:
        lvl_indices[1].add(clusters[0][0])

    lvl_indices[2].update(lvl_indices[1])
    last_t2 = -10.0
    last_f2: int | None = None
    for c_idxs in clusters:
        t_c = _note_time(ordered[c_idxs[0]])
        already_in_l2 = [i for i in c_idxs if i in lvl_indices[2]]
        if already_in_l2 or (t_c - last_t2 >= 0.40):
            if already_in_l2:
                picked = list(already_in_l2)
                remaining = [i for i in c_idxs if i not in lvl_indices[2]]
                if len(picked) < 2 and remaining:
                    picked.append(_pick_smooth_cluster_note(remaining, last_f2))
            else:
                first_i = _pick_smooth_cluster_note(c_idxs, last_f2)
                picked = [first_i]
                remaining = [i for i in c_idxs if i != first_i]
                if remaining:
                    picked.append(_pick_smooth_cluster_note(remaining, last_f2))
            for i in picked[:2]:
                lvl_indices[2].add(i)
            last_t2 = t_c
            fretted_p = [
                _note_fret(ordered[i]) for i in picked[:2] if _note_fret(ordered[i]) > 0
            ]
            if fretted_p:
                last_f2 = fretted_p[0]

    # Level 3: Superset of Level 2; eighth-note phrasing (>= 0.18s) + full chords
    lvl_indices[3].update(lvl_indices[2])
    last_t3 = -10.0
    for c_idxs in clusters:
        t_c = _note_time(ordered[c_idxs[0]])
        if any(i in lvl_indices[3] for i in c_idxs) or (t_c - last_t3 >= 0.18):
            lvl_indices[3].update(c_idxs)
            last_t3 = t_c

    # Level 4: Superset of Level 3; sixteenth-note runs (>= 0.095s)
    lvl_indices[4].update(lvl_indices[3])
    last_t4 = -10.0
    for c_idxs in clusters:
        t_c = _note_time(ordered[c_idxs[0]])
        if any(i in lvl_indices[4] for i in c_idxs) or (t_c - last_t4 >= 0.095):
            lvl_indices[4].update(c_idxs)
            last_t4 = t_c

    level_specs = (
        (1, 0.20, "Root Anchor", False),
        (2, 0.40, "Quarter Skeleton", False),
        (3, 0.60, "Eighth Phrasing", True),
        (4, 0.80, "Main Transcription", True),
        (5, 1.00, "Full Mastery", True),
    )
    levels_out: list[dict[str, Any]] = []
    for lvl_num, diff_val, lvl_name, keep_techs in level_specs:
        chosen = sorted(lvl_indices[lvl_num])
        lvl_notes: list[dict[str, Any]] = []
        for idx in chosen:
            src = ordered[idx]
            item: dict[str, Any] = {
                "t": round(_note_time(src), 4),
                "d": round(_note_dur(src), 4),
                "string": _note_string(src),
                "fret": _note_fret(src),
                "midi": _note_midi(src, open_midi),
            }
            for opt_key in ("layer", "chord_id", "noteName"):
                if src.get(opt_key) is not None:
                    item[opt_key] = src[opt_key]
            if keep_techs:
                techs = list(src.get("techniques") or [])
                if techs:
                    item["techniques"] = techs
                for tech_key in (
                    "slide_to_fret",
                    "bend_value",
                    "bend_points",
                    "ho",
                    "po",
                    "pm",
                    "vb",
                    "sl",
                    "bn",
                ):
                    if src.get(tech_key) is not None:
                        val = src[tech_key]
                        item[tech_key] = (
                            [dict(p) if isinstance(p, dict) else p for p in val]
                            if tech_key == "bend_points" and isinstance(val, list)
                            else val
                        )
            lvl_notes.append(item)
        from src.ml.tab_note_utils import (
            finalize_arrangement_notes,
            serialize_feedback_arrangement_notes,
        )

        finalized_lvl = finalize_arrangement_notes(lvl_notes, duration=duration)
        wire_notes = serialize_feedback_arrangement_notes(
            finalized_lvl, open_midi=open_midi, duration=duration, include_layer=False
        )
        by_identity = {(n["t"], n["string"], n["fret"]): n for n in finalized_lvl}
        for note_idx, w_note in enumerate(wire_notes):
            source = by_identity[(w_note["t"], w_note["string"], w_note["fret"])]
            w_note["id"] = f"dd-L{lvl_num}-{note_idx}"
            w_note["d"] = w_note["sus"]
            w_note["midi"] = w_note["expectedMidi"]
            for opt_key in ("layer", "chord_id"):
                if source.get(opt_key) is not None:
                    w_note[opt_key] = source[opt_key]
            if keep_techs:
                if "sl" in w_note:
                    w_note["slide_to_fret"] = w_note["sl"]
                elif source.get("slide_to_fret") is not None:
                    w_note["slide_to_fret"] = source["slide_to_fret"]
                if "bn" in w_note:
                    w_note["bend_value"] = w_note["bn"]
                if curve := w_note.get("bnv"):
                    w_note["bend_points"] = [
                        {"t": round(w_note["t"] + point["t"], 4), "v": point["v"]}
                        for point in curve
                    ]
        levels_out.append(
            {
                "level": lvl_num,
                "difficulty": diff_val,
                "name": lvl_name,
                "note_count": len(wire_notes),
                "notes": wire_notes,
            }
        )
    return levels_out


def simplify_tab_for_beginners(
    notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    *,
    preferred_max_fret: int = 9,
    max_fret: int = 22,
    keep_chord_max_notes: int = 2,
    strip_advanced_techniques: bool = True,
) -> list[dict[str, Any]]:
    """Re-fret a standalone beginner arrangement minimizing physical hand jumps."""
    if not notes:
        return []

    ordered = sorted(
        (dict(n) for n in notes),
        key=lambda x: (_note_time(x), _note_midi(x, open_midi)),
    )
    clusters: list[list[dict[str, Any]]] = []
    for n in ordered:
        if clusters and abs(_note_time(n) - _note_time(clusters[-1][0])) <= 0.025:
            clusters[-1].append(n)
        else:
            clusters.append([n])

    thinned_clusters: list[list[dict[str, Any]]] = []
    for cl in clusters:
        unique_p: dict[int, dict[str, Any]] = {}
        for item in sorted(cl, key=lambda x: _note_midi(x, open_midi)):
            unique_p[_note_midi(item, open_midi)] = item
        vals = list(unique_p.values())
        if len(vals) > keep_chord_max_notes:
            vals = [vals[0], vals[-1]][: max(1, keep_chord_max_notes)]
        thinned_clusters.append(vals)

    cluster_states: list[list[tuple[tuple[int, int], ...]]] = []
    for cl in thinned_clusters:
        per_note = [
            valid_guitar_positions(_note_midi(n, open_midi), open_midi, max_fret)
            for n in cl
        ]
        voicings: list[tuple[tuple[int, int], ...]] = []

        def _bt(
            depth: int,
            used_s: set[int],
            cur: list[tuple[int, int]],
        ) -> None:
            if depth == len(per_note):
                fretted = [f for _, f in cur if f > 0]
                if len(fretted) >= 2 and (max(fretted) - min(fretted)) > 4:
                    return
                voicings.append(tuple(cur))
                return
            for s_i, f_i in per_note[depth]:
                if s_i in used_s:
                    continue
                used_s.add(s_i)
                cur.append((s_i, f_i))
                _bt(depth + 1, used_s, cur)
                cur.pop()
                used_s.remove(s_i)

        _bt(0, set(), [])
        if not voicings:
            fallback: list[tuple[int, int]] = []
            used: set[int] = set()
            for idx_n, pos_list in enumerate(per_note):
                if not pos_list:
                    fallback.append((_note_string(cl[idx_n]), _note_fret(cl[idx_n])))
                    continue
                best = min(
                    pos_list,
                    key=lambda sf: (1 if sf[0] in used else 0, sf[1]),
                )
                used.add(best[0])
                fallback.append(best)
            voicings = [tuple(fallback)]
        cluster_states.append(voicings)

    def _unary(voicing: tuple[tuple[int, int], ...]) -> float:
        cost = 0.0
        frets = [f for _, f in voicing]
        fretted = [f for f in frets if f > 0]
        for f_v in frets:
            if f_v == 0:
                cost -= 0.35
            elif f_v > preferred_max_fret:
                cost += 0.55 * float(f_v - preferred_max_fret)
            else:
                cost += 0.06 * float(f_v)
        if len(fretted) >= 2:
            span = max(fretted) - min(fretted)
            cost += 0.75 * float(span**1.4)
        return cost

    def _anchor(voicing: tuple[tuple[int, int], ...]) -> tuple[float, float]:
        fretted = [f for _, f in voicing if f > 0]
        mean_f = float(np.mean(fretted)) if fretted else 0.0
        mean_s = float(np.mean([s for s, _ in voicing]))
        return mean_f, mean_s

    dp: list[list[float]] = [[_unary(v) for v in cluster_states[0]]]
    backptr: list[list[int]] = [[-1] * len(cluster_states[0])]

    for t_i in range(1, len(thinned_clusters)):
        prev_anchors = [_anchor(v) for v in cluster_states[t_i - 1]]
        cur_costs: list[float] = []
        cur_ptrs: list[int] = []
        for v_cur in cluster_states[t_i]:
            u_c = _unary(v_cur)
            f_c, s_c = _anchor(v_cur)
            best_v = 1e18
            best_p = 0
            for p_i, (f_p, s_p) in enumerate(prev_anchors):
                jump = (
                    0.0
                    if (f_p == 0.0 or f_c == 0.0)
                    else directional_physical_fret_distance(f_p, f_c)
                )
                trans = (
                    1.20 * jump
                    + 0.50 * (max(0.0, jump - 2.0) ** 1.5)
                    + 0.20 * abs(s_c - s_p)
                )
                total = dp[t_i - 1][p_i] + trans + u_c
                if total < best_v:
                    best_v = total
                    best_p = p_i
            cur_costs.append(best_v)
            cur_ptrs.append(best_p)
        dp.append(cur_costs)
        backptr.append(cur_ptrs)

    chosen = [0] * len(thinned_clusters)
    chosen[-1] = int(np.argmin(dp[-1]))
    for t_i in range(len(thinned_clusters) - 1, 0, -1):
        chosen[t_i - 1] = backptr[t_i][chosen[t_i]]

    advanced = {"bend", "vibrato", "tap", "harmonic_pinch"}
    simplified: list[dict[str, Any]] = []
    for idx_c, (cl, v_i) in enumerate(zip(thinned_clusters, chosen)):
        voicing = cluster_states[idx_c][v_i]
        for orig, (s_new, f_new) in zip(cl, voicing):
            item = dict(orig)
            item["string"] = int(s_new)
            item["fret"] = int(f_new)
            item["midi"] = int(open_midi[s_new]) + int(f_new)
            if strip_advanced_techniques:
                techs = [
                    t_name
                    for t_name in (item.get("techniques") or [])
                    if t_name not in advanced
                ]
                if techs:
                    item["techniques"] = techs
                else:
                    item.pop("techniques", None)
                for k in ("bend_value", "bend_points", "bn", "vb"):
                    item.pop(k, None)
            simplified.append(item)

    return sanitize_same_string_intervals(simplified)


def apply_predicted_velocity_rules(
    notes: list[dict[str, Any]],
    *,
    accent_velocity: int = ACCENT_VELOCITY_THRESHOLD,
    ghost_velocity: int = GHOST_VELOCITY_THRESHOLD,
    accent_gain_db: float = ACCENT_LOCAL_PROMINENCE_DB,
    drop_ghosts: bool = True,
) -> list[dict[str, Any]]:
    """Apply predicted-velocity accent and ghost-suppression rules.

    Wires Stage-1 predicted note velocities ``[1..127]`` (arXiv:2606.24912)
    into arrangement decisions:

    - **Accent**: notes with ``velocity >= accent_velocity`` whose local
      prominence (``local_prominence_db``, dB above the neighborhood median)
      is at least ``accent_gain_db`` receive ``accent=True`` and
      ``salience_gain_db=accent_gain_db`` (+6 dB local prominence).
    - **Ghost suppression**: notes with ``velocity <= ghost_velocity`` that
      are explicitly uncorroborated (``corroborated`` is ``False``) are
      dropped when ``drop_ghosts``, otherwise flagged ``ghost_suppressed``.

    Notes without a usable velocity in ``[1, 127]`` pass through unchanged;
    missing corroboration data is treated conservatively (kept, unaccented).

    Args:
        notes: Note dicts optionally carrying ``velocity``, ``corroborated``,
            and ``local_prominence_db`` keys.
        accent_velocity: Minimum predicted velocity for accent eligibility.
        ghost_velocity: Maximum predicted velocity for ghost eligibility.
        accent_gain_db: Local prominence (dB) required to mark an accent.
        drop_ghosts: Remove suppressed ghosts instead of flagging them.

    Returns:
        New note dicts with accent/ghost annotations applied.
    """
    out: list[dict[str, Any]] = []
    for note in notes:
        enriched = dict(note)
        velocity = note.get("velocity")
        if velocity is None:
            out.append(enriched)
            continue
        try:
            velocity_int = int(velocity)
        except (TypeError, ValueError):
            out.append(enriched)
            continue
        if not (1 <= velocity_int <= 127):
            out.append(enriched)
            continue
        if velocity_int >= int(accent_velocity):
            prominence = enriched.get("local_prominence_db")
            if prominence is not None and float(prominence) >= float(accent_gain_db):
                enriched["accent"] = True
                enriched["salience_gain_db"] = float(accent_gain_db)
                techs = list(enriched.get("techniques") or [])
                if "accent" not in techs:
                    techs.append("accent")
                enriched["techniques"] = techs
        if (
            velocity_int <= int(ghost_velocity)
            and enriched.get("corroborated") is False
        ):
            if drop_ghosts:
                continue
            enriched["ghost_suppressed"] = True
        out.append(enriched)
    return out


def build_rhythm_arrangement_notes(
    raw_notes: list[dict[str, Any]],
    rhythm_audio: np.ndarray,
    sample_rate: int,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
) -> list[dict[str, Any]]:
    """Build a playable Rhythm Guitar arrangement from rhythm stem audio and candidate notes."""
    if not raw_notes:
        return []
    min_playable = min(int(p) for p in open_midi)
    max_playable = max(int(p) for p in open_midi) + 24
    candidates = [
        dict(n)
        for n in raw_notes
        if min_playable <= _note_midi(n, open_midi) <= max_playable
    ]
    if not candidates:
        return []
    if rhythm_audio.size > 0 and sample_rate > 0:
        from src.ml.guitar_acoustics import _cqt_and_flux_note_metrics

        db, flux, hop_sec = compute_stereo_cqt_and_flux(rhythm_audio, sample_rate)
        if db.shape[1] >= 4:
            note_scores: list[tuple[dict[str, Any], float, bool]] = []
            for cand in candidates:
                t_c = _note_time(cand)
                d_c = _note_dur(cand)
                m_c = _note_midi(cand, open_midi)
                ndb, spk, _cr, _fr = _cqt_and_flux_note_metrics(
                    db, flux, hop_sec, t_c, d_c, m_c
                )
                corroborated = bool(ndb >= -37.0 or (spk - ndb) <= 12.0)
                note_scores.append((cand, float(ndb), corroborated))
            has_velocity = any("velocity" in cand for cand in candidates)
            if has_velocity:
                all_ndb = [s_ndb for _, s_ndb, _ in note_scores]
                for cand, ndb, corroborated in note_scores:
                    cand["corroborated"] = corroborated
                    t_cand = _note_time(cand)
                    local_ndb = [
                        s_ndb
                        for s_cand, s_ndb, _ in note_scores
                        if s_cand is not cand
                        and 0.02 < abs(_note_time(s_cand) - t_cand) <= 0.5
                    ]
                    if not local_ndb:
                        local_ndb = [
                            s_ndb
                            for s_cand, s_ndb, _ in note_scores
                            if s_cand is not cand
                            and 0.02 < abs(_note_time(s_cand) - t_cand) <= 2.0
                        ]
                    ref_pool = local_ndb or all_ndb
                    if ref_pool:
                        cand["local_prominence_db"] = float(
                            ndb - float(np.median(ref_pool))
                        )
                ruled_all = apply_predicted_velocity_rules(candidates, drop_ghosts=True)
                if ruled_all:
                    candidates = ruled_all
                supported = [cand for cand in candidates if cand.get("corroborated")]
                if supported:
                    candidates = supported
            else:
                supported = [cand for cand, _ndb, ok in note_scores if ok]
                if supported:
                    candidates = supported
    decoded = viterbi_decode_fretboard(
        candidates,
        open_midi=open_midi,
        preferred_fret_center=3.5,
        audiofret_prior_weight=0.0,
    )
    sanitized = sanitize_same_string_intervals(decoded)
    if rhythm_audio.size > 0:
        sanitized, _ = detect_guitar_techniques(
            sanitized, rhythm_audio, sample_rate, open_midi=open_midi
        )
    return sanitized


def _signal_rms_dbfs(audio: np.ndarray) -> float:
    """Return absolute RMS level in dBFS for a 1D or 2D audio slice."""
    if audio.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64, copy=False)))))
    if rms <= 1e-12:
        return -120.0
    return float(20.0 * np.log10(rms))


def _max_window_rms_dbfs(
    audio: np.ndarray, sample_rate: int, window_sec: float = 1.0
) -> float:
    """Return the loudest fixed-window absolute RMS in dBFS across the stem."""
    if audio.size == 0 or sample_rate <= 0:
        return -120.0
    mono = audio if audio.ndim == 1 else np.mean(audio, axis=-1)
    win = max(1, int(round(window_sec * sample_rate)))
    if len(mono) <= win:
        return _signal_rms_dbfs(mono)
    step = max(1, win // 2)
    best = -120.0
    for start in range(0, len(mono) - win + 1, step):
        lvl = _signal_rms_dbfs(mono[start : start + win])
        if lvl > best:
            best = lvl
    return best


def transcribe_bass_arrangement_from_stem(
    bass_audio: np.ndarray,
    sample_rate: int,
    *,
    duration: float | None = None,
    mix_audio: np.ndarray | None = None,
    bpm: float = 120.0,
    beats: list[dict[str, Any]] | None = None,
    min_stem_rms_dbfs: float = -65.0,
    min_note_rms_dbfs: float = -60.0,
    alt_bass_mode: str = "off",
    monophonic: bool = False,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Transcribe a 4-string Bass Guitar arrangement (down to B0) from an isolated bass stem.

    Delegates to ``src.ml.bass_transcriber.transcribe_bass_stem()`` while preserving the
    2-tuple ``(notes, tuning_offsets_6str)`` return contract for existing callers.
    """
    from src.ml.bass_transcriber import transcribe_bass_stem

    notes, tuning_offsets, _meta = transcribe_bass_stem(
        bass_audio,
        sample_rate,
        duration=duration,
        mix_audio=mix_audio,
        bpm=bpm,
        beats=beats,
        min_stem_rms_dbfs=min_stem_rms_dbfs,
        min_note_rms_dbfs=min_note_rms_dbfs,
        alt_bass_mode=alt_bass_mode,
        monophonic=monophonic,
    )
    return notes, tuning_offsets


def transcribe_loop_build_intro_notes(
    existing_notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    *,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    loop_report: dict[str, Any] | None = None,
    build_clean_audio: np.ndarray | None = None,
    stems_map: dict[str, str] | None = None,
    stems_audio: dict[str, np.ndarray] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Populate or tag the Loop-Building Intro (Rhythm -> Bass/Overdub) before the Lead Solo.

    When a looper song builds its loop across Cycles 0..K before the Lead/Solo enters:
    - Cycle 0 is tagged/transcribed as ``loop_build_rhythm`` (foundational rhythm chords/groove).
    - Cycle 1 is tagged/transcribed as ``loop_build_bass`` (overdubbed bassline / counter-rhythm).
    - Subsequent build cycles are tagged/transcribed as ``loop_build_rhythm``.
    - All existing Lead/Solo notes after the loop build are preserved as ``lead_foreground``.
    """
    from src.audio.multimodal_stem_fusion import cancel_exact_hardware_loop

    ordered_existing = sorted(
        (dict(n) for n in existing_notes),
        key=lambda x: (_note_time(x), _note_string(x), _note_fret(x)),
    )
    if audio.size == 0:
        return ordered_existing, []

    first_lead_t = (
        min(_note_time(n) for n in ordered_existing) if ordered_existing else 0.0
    )
    if loop_report is None and first_lead_t >= 10.0:
        n_cycles = 3 if first_lead_t >= 36.0 else 2
        p_sec = first_lead_t / float(n_cycles)
        loop_report = {
            "loop_detected": True,
            "loop_period_sec": round(p_sec, 5),
            "build_cycles": list(range(n_cycles)),
        }
    elif loop_report is None or (
        build_clean_audio is None and not loop_report.get("loop_detected")
    ):
        lead_clean, _loop_rec, detected_rep = cancel_exact_hardware_loop(
            audio,
            sample_rate=int(sample_rate),
            preserve_loop_build_intro=True,
        )
        if loop_report is None:
            loop_report = detected_rep
        if build_clean_audio is None:
            build_clean_audio = lead_clean

    raw_build_wins = loop_report.get("build_layer_windows")
    build_windows: list[dict[str, Any]] = (
        [dict(w) for w in raw_build_wins if isinstance(w, dict)]
        if isinstance(raw_build_wins, list)
        else []
    )
    if not build_windows:
        first_lead_t = (
            min(_note_time(n) for n in ordered_existing) if ordered_existing else 0.0
        )
        raw_period = loop_report.get("loop_period_sec")
        period_sec = float(raw_period) if isinstance(raw_period, (int, float)) else 0.0
        if period_sec >= 3.5 and loop_report.get("loop_detected"):
            raw_cycles = loop_report.get("build_cycles")
            build_cycles = (
                [int(c) for c in raw_cycles if isinstance(c, (int, float))]
                if isinstance(raw_cycles, list) and raw_cycles
                else [0]
            )
            for k_c in build_cycles:
                t0_w = round(float(k_c) * period_sec, 4)
                t1_w = round(float(k_c + 1) * period_sec, 4)
                role = "loop_build_bass" if int(k_c) == 1 else "loop_build_rhythm"
                build_windows.append(
                    {
                        "cycle": int(k_c),
                        "start_sec": t0_w,
                        "end_sec": t1_w,
                        "layer": role,
                    }
                )
        elif first_lead_t >= 8.0:
            mid_t = round(first_lead_t * 0.5, 4)
            build_windows = [
                {
                    "cycle": 0,
                    "start_sec": 0.0,
                    "end_sec": mid_t,
                    "layer": "loop_build_rhythm",
                },
                {
                    "cycle": 1,
                    "start_sec": mid_t,
                    "end_sec": round(first_lead_t, 4),
                    "layer": "loop_build_bass",
                },
            ]

    if not build_windows:
        return ordered_existing, []

    wav_src = (
        build_clean_audio.copy()
        if build_clean_audio is not None
        else np.asarray(audio, dtype=np.float32).copy()
    )
    if (
        wav_src.ndim == 2
        and wav_src.shape[0] <= 2
        and wav_src.shape[1] > wav_src.shape[0]
    ):
        wav_src = wav_src.T
    n_total_samples = len(wav_src)

    # When build_clean_audio was not pre-differenced, isolate differential overdubs per cycle
    if build_clean_audio is None and len(build_windows) >= 2:
        raw_ref = np.asarray(audio, dtype=np.float32)
        if (
            raw_ref.ndim == 2
            and raw_ref.shape[0] <= 2
            and raw_ref.shape[1] > raw_ref.shape[0]
        ):
            raw_ref = raw_ref.T
        for w_i in range(1, len(build_windows)):
            prev_w = build_windows[w_i - 1]
            cur_w = build_windows[w_i]
            p0 = max(0, int(round(float(prev_w["start_sec"]) * sample_rate)))
            p1 = min(
                n_total_samples, int(round(float(prev_w["end_sec"]) * sample_rate))
            )
            c0 = max(0, int(round(float(cur_w["start_sec"]) * sample_rate)))
            c1 = min(n_total_samples, int(round(float(cur_w["end_sec"]) * sample_rate)))
            m_len = min(p1 - p0, c1 - c0)
            if m_len > int(0.4 * sample_rate):
                ovd = raw_ref[c0 : c0 + m_len] - raw_ref[p0 : p0 + m_len]
                rms_c = float(
                    np.sqrt(np.mean(np.square(raw_ref[c0 : c0 + m_len])) + 1e-12)
                )
                rms_o = float(np.sqrt(np.mean(np.square(ovd)) + 1e-12))
                if rms_o >= 0.16 * rms_c:
                    wav_src[c0 : c0 + m_len] = ovd

    from src.ml.intro_and_sustain_review import (
        _slice_audio,
        load_stems_audio_map,
        screen_loop_build_window,
    )

    loaded_stems: dict[str, tuple[np.ndarray, int]] = load_stems_audio_map(stems_map)
    if isinstance(stems_audio, dict):
        for role_k, arr_v in stems_audio.items():
            if arr_v is not None and arr_v.size > 0:
                loaded_stems[role_k] = (
                    np.asarray(arr_v, dtype=np.float32),
                    int(sample_rate),
                )

    build_end_sec = max(float(w["end_sec"]) for w in build_windows)
    generated_build_notes: list[dict[str, Any]] = []
    tagged_existing_ids: set[int] = set()

    for win in build_windows:
        t_start = float(win["start_sec"])
        t_end = float(win["end_sec"])
        role = str(win.get("layer") or "loop_build_rhythm")

        in_win_idxs = [
            idx
            for idx, n in enumerate(ordered_existing)
            if t_start - 0.05 <= _note_time(n) < t_end - 0.15
        ]
        min_existing_density = max(6, int(round((t_end - t_start) * 1.2)))
        if len(in_win_idxs) >= min_existing_density:
            for idx in in_win_idxs:
                ordered_existing[idx]["layer"] = role
                tagged_existing_ids.add(idx)
            continue

        s0 = max(0, int(round(t_start * sample_rate)))
        s1 = min(n_total_samples, int(round(t_end * sample_rate)))
        if s1 - s0 < int(0.4 * sample_rate):
            continue
        seg_audio = wav_src[s0:s1]

        def _stem_slice(
            role_name: str, _t0: float = t_start, _t1: float = t_end
        ) -> np.ndarray | None:
            pair = loaded_stems.get(role_name)
            if pair is None:
                return None
            return _slice_audio(pair[0], pair[1], _t0, _t1)

        screen = screen_loop_build_window(
            seg_audio,
            int(sample_rate),
            open_midi=open_midi,
            guitar_seg=_stem_slice("guitar"),
            drums_seg=_stem_slice("drums"),
            vocals_seg=_stem_slice("vocals"),
            piano_seg=_stem_slice("piano"),
            other_seg=_stem_slice("other"),
            mix_seg=_slice_audio(
                np.asarray(audio, dtype=np.float32), int(sample_rate), t_start, t_end
            ),
        )
        win["screen"] = screen
        if not screen["allow_guitar_build"]:
            win["suppressed_reason"] = screen["classification"]
            continue
        fmin_m = int(open_midi[0])
        db, flux, hop_sec = compute_stereo_cqt_and_flux(
            seg_audio,
            int(sample_rate),
            fmin_midi=fmin_m,
            n_bins=42,
            hop_length=256,
        )
        if db.shape[1] < 4:
            continue

        flux_med = float(np.median(flux)) + 0.10
        flux_thresh = max(flux_med * 1.35, float(np.percentile(flux, 64)))
        n_frames = min(db.shape[1], len(flux))
        min_gap_frames = max(
            3, int(round((0.14 if role == "loop_build_bass" else 0.11) / hop_sec))
        )
        last_onset = -10
        win_raw_notes: list[dict[str, Any]] = []

        for f_idx in range(1, n_frames - 2):
            if f_idx - last_onset < min_gap_frames:
                continue
            if not (
                flux[f_idx] >= flux_thresh
                and flux[f_idx] >= flux[f_idx - 1]
                and flux[f_idx] >= flux[f_idx + 1]
            ):
                continue

            w_end = min(db.shape[1], f_idx + max(3, int(round(0.08 / hop_sec))))
            col = np.median(db[:, f_idx:w_end], axis=1)
            t_abs = round(t_start + float(f_idx) * hop_sec, 4)
            if t_abs >= t_end - 0.08:
                break

            if role == "loop_build_bass":
                # Track monophonic bass / low-register overdub on strings 0..2
                bass_bins = col[:20]
                best_b = int(np.argmax(bass_bins))
                pk_db = float(bass_bins[best_b])
                if pk_db < -28.0:
                    continue
                if best_b >= 12 and float(bass_bins[best_b - 12]) >= pk_db - 6.0:
                    best_b -= 12
                    pk_db = float(bass_bins[best_b])
                midi_p = fmin_m + best_b
                f_end = f_idx + 2
                max_f = min(db.shape[1], f_idx + int(round(1.1 / hop_sec)))
                while f_end < max_f and float(db[best_b, f_end]) >= pk_db - 11.0:
                    f_end += 1
                d_sec = round(
                    min(
                        max(0.10, float(f_end - f_idx) * hop_sec), t_end - t_abs - 0.02
                    ),
                    4,
                )
                s_g = min(2, max(0, (midi_p - fmin_m) // 5))
                f_g = max(0, midi_p - int(open_midi[s_g]))
                win_raw_notes.append(
                    {
                        "t": t_abs,
                        "d": d_sec,
                        "string": s_g,
                        "fret": f_g,
                        "midi": midi_p,
                        "layer": "loop_build_bass",
                    }
                )
                last_onset = f_idx
            else:
                # Extract up to 2 chord/groove tones separated by >= 3 semitones (harmonic sieved)
                ranked_bins = [
                    int(b_i)
                    for b_i in np.argsort(col[:36])[::-1]
                    if float(col[int(b_i)]) >= -25.0
                ]
                if not ranked_bins:
                    continue
                top_db = float(col[ranked_bins[0]])
                picked_bins: list[int] = []
                for b_cand in ranked_bins:
                    if float(col[b_cand]) < top_db - 9.5:
                        break
                    if any(abs(b_cand - b_exist) < 3 for b_exist in picked_bins):
                        continue
                    if any((b_cand - b_exist) == 12 for b_exist in picked_bins):
                        continue
                    picked_bins.append(b_cand)
                    if len(picked_bins) >= 2:
                        break

                picked_bins.sort()
                f_end = f_idx + 2
                max_f = min(db.shape[1], f_idx + int(round(1.0 / hop_sec)))
                b_ref = picked_bins[0]
                while (
                    f_end < max_f
                    and float(db[b_ref, f_end]) >= float(col[b_ref]) - 11.0
                ):
                    f_end += 1
                d_sec = round(
                    min(
                        max(0.10, float(f_end - f_idx) * hop_sec), t_end - t_abs - 0.02
                    ),
                    4,
                )
                for b_sel in picked_bins:
                    midi_p = fmin_m + b_sel
                    s_g = min(5, max(0, (midi_p - fmin_m) // 5))
                    f_g = max(0, midi_p - int(open_midi[s_g]))
                    win_raw_notes.append(
                        {
                            "t": t_abs,
                            "d": d_sec,
                            "string": s_g,
                            "fret": f_g,
                            "midi": midi_p,
                            "layer": "loop_build_rhythm",
                        }
                    )
                last_onset = f_idx

        if win_raw_notes:
            pref_box = 3.5 if role == "loop_build_bass" else 5.5
            decoded_win = viterbi_decode_fretboard(
                win_raw_notes,
                open_midi=open_midi,
                preferred_fret_center=pref_box,
                audiofret_prior_weight=0.0,
            )
            for dn in decoded_win:
                dn["layer"] = role
            generated_build_notes.extend(decoded_win)

    post_build_notes = [
        n
        for idx, n in enumerate(ordered_existing)
        if idx in tagged_existing_ids or _note_time(n) >= build_end_sec - 0.15
    ]
    combined = sanitize_same_string_intervals(generated_build_notes + post_build_notes)
    combined.sort(key=lambda x: (_note_time(x), _note_string(x), _note_fret(x)))
    return combined, build_windows


def export_musicxml(
    notes: list[dict[str, Any]],
    beats: list[dict[str, Any]] | None = None,
    *,
    title: str = "Untitled",
    artist: str = "Unknown Artist",
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    meter_map: dict[str, Any] | None = None,
) -> str:
    """Export four-string bass or six-string guitar tablature as MusicXML 4.0."""
    strings = len(open_midi)
    if strings not in (4, 6):
        raise ValueError("MusicXML requires four or six open strings")
    ordered = sorted(
        (dict(n) for n in notes),
        key=lambda x: (_note_time(x), _note_string(x), _note_fret(x)),
    )
    slides = slide_destinations(ordered)
    destinations = set(slides.values())
    score = ET.Element("score-partwise", {"version": "4.0"})
    work = ET.SubElement(score, "work")
    ET.SubElement(work, "work-title").text = str(title)
    ident = ET.SubElement(score, "identification")
    creator = ET.SubElement(ident, "creator", {"type": "composer"})
    creator.text = str(artist)

    part_list = ET.SubElement(score, "part-list")
    sp = ET.SubElement(part_list, "score-part", {"id": "P1"})
    ET.SubElement(sp, "part-name").text = (
        "Bass (Tab)" if strings == 4 else "Lead Guitar (Tab)"
    )

    from src.formatting.meter import MAX_GRID_PULSES, signature_pair

    part = ET.SubElement(score, "part", {"id": "P1"})
    base_meter = (
        max(2, min(MAX_GRID_PULSES, int(meter_map.get("base_meter", 4))))
        if isinstance(meter_map, dict)
        else 4
    )
    db_indices = [
        idx
        for idx, b in enumerate(beats or [])
        if isinstance(b, dict) and int(b.get("measure", 0)) > 0
    ]
    signatures = sorted(
        (float(e.get("time", 0)), pair)
        for e in (meter_map or {}).get("time_signature_events", [])
        if (pair := signature_pair(e, base_meter=base_meter)) is not None
    )
    measure_times: list[float] = []
    measure_beats: list[int] = []
    if db_indices and beats is not None and len(beats) >= 2:
        if float(beats[db_indices[0]]["time"]) > 0.05:
            pickup_count = (
                max(1, min(MAX_GRID_PULSES, db_indices[0]))
                if db_indices[0] > 0
                else base_meter
            )
            measure_times.append(0.0)
            measure_beats.append(pickup_count)
        for k, db_idx in enumerate(db_indices):
            measure_times.append(float(beats[db_idx]["time"]) if measure_times else 0.0)
            if k + 1 < len(db_indices):
                span = db_indices[k + 1] - db_idx
                bar_len = (
                    base_meter if span <= 1 else max(2, min(MAX_GRID_PULSES, span))
                )
            else:
                rem = len(beats) - db_idx
                active_meter = next(
                    (
                        pair[0]
                        for when, pair in reversed(signatures)
                        if when <= measure_times[-1] + 1e-5
                    ),
                    measure_beats[-1] if k else base_meter,
                )
                bar_len = min(MAX_GRID_PULSES, max(active_meter, rem))
            measure_beats.append(bar_len)
        last = float(beats[-1]["time"])
        step = last - float(beats[-2]["time"])
        measure_times.append(
            max(
                last + step * (measure_beats[-1] - rem + 1),
                max((_note_time(n) + _note_dur(n) for n in ordered), default=last),
                last + 1e-6,
            )
        )
    else:
        max_t = max(
            (_note_time(n) + max(_note_dur(n), 1e-6) for n in ordered), default=0.0
        )
        bar_sec = 0.5 * float(base_meter)
        n_bars = max(1, math.ceil((max_t - 1e-8) / bar_sec))
        measure_times = [i * bar_sec for i in range(n_bars + 1)]
        measure_beats = [base_meter] * n_bars

    step_names = ("C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B")
    alter_vals = (0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0)
    previous_signature: tuple[int, int] | None = None

    for m_idx in range(len(measure_times) - 1):
        t0, t1 = measure_times[m_idx], measure_times[m_idx + 1]
        beats_in_bar = (
            measure_beats[m_idx] if m_idx < len(measure_beats) else base_meter
        )
        denominator = next(
            (pair[1] for when, pair in reversed(signatures) if when <= t0 + 1e-5),
            signatures[0][1][1] if signatures else 4,
        )
        if denominator not in (1, 2, 4, 8, 16):
            raise ValueError("Unsupported MusicXML beat unit")
        m_el = ET.SubElement(part, "measure", {"number": str(m_idx + 1)})
        if m_idx == 0:
            attrs = ET.SubElement(m_el, "attributes")
            ET.SubElement(attrs, "divisions").text = "4"
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = str(beats_in_bar)
            ET.SubElement(time_el, "beat-type").text = str(denominator)
            clef = ET.SubElement(attrs, "clef")
            ET.SubElement(clef, "sign").text = "TAB"
            ET.SubElement(clef, "line").text = "5"
            sd = ET.SubElement(attrs, "staff-details")
            ET.SubElement(sd, "staff-lines").text = str(strings)
            for s_idx in range(strings):
                st = ET.SubElement(sd, "staff-tuning", {"line": str(s_idx + 1)})
                p_open = int(open_midi[s_idx])
                ET.SubElement(st, "tuning-step").text = step_names[p_open % 12]
                if alter_vals[p_open % 12]:
                    ET.SubElement(st, "tuning-alter").text = str(
                        alter_vals[p_open % 12]
                    )
                ET.SubElement(st, "tuning-octave").text = str((p_open // 12) - 1)
        elif previous_signature != (beats_in_bar, denominator):
            attrs = ET.SubElement(m_el, "attributes")
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = str(beats_in_bar)
            ET.SubElement(time_el, "beat-type").text = str(denominator)
        previous_signature = (beats_in_bar, denominator)
        total_divs = 16 * beats_in_bar // denominator
        div_sec = max(1e-6, (t1 - t0) / total_divs)
        spans = []
        for source_index, note in enumerate(ordered):
            onset = _note_time(note)
            release = onset + max(_note_dur(note), 1e-6)
            if onset >= t1 - 1e-8 or release <= t0 + 1e-8:
                continue
            start = max(0, min(total_divs - 1, round((onset - t0) / div_sec)))
            stop = max(start + 1, min(total_divs, round((release - t0) / div_sec)))
            spans.append((start, stop, source_index))
        edges = sorted(
            {0, total_divs}
            | {tick for start, stop, _ in spans for tick in (start, stop)}
        )
        for cursor_div, end_div in zip(edges, edges[1:]):
            slot_divs = end_div - cursor_div
            active = [
                (start, stop, n)
                for start, stop, n in spans
                if start <= cursor_div < stop
            ]
            if not active:
                rest = ET.SubElement(m_el, "note")
                ET.SubElement(rest, "rest")
                ET.SubElement(rest, "duration").text = str(slot_divs)
            for n_i, (start, stop, source_index) in enumerate(active):
                n = ordered[source_index]
                t_n = _note_time(n)
                d_n = _note_dur(n)
                s_n = _note_string(n)
                f_n = _note_fret(n)
                if not 0 <= s_n < strings:
                    raise ValueError("MusicXML string outside the supplied tuning")
                p_n = _note_midi(n, open_midi)
                n_el = ET.SubElement(m_el, "note")
                if n_i > 0:
                    ET.SubElement(n_el, "chord")

                pitch_el = ET.SubElement(n_el, "pitch")
                ET.SubElement(pitch_el, "step").text = step_names[p_n % 12]
                if alter_vals[p_n % 12]:
                    ET.SubElement(pitch_el, "alter").text = str(alter_vals[p_n % 12])
                ET.SubElement(pitch_el, "octave").text = str((p_n // 12) - 1)
                ET.SubElement(n_el, "duration").text = str(slot_divs)

                ties = []
                if start < cursor_div or (m_idx and t_n < t0 - 1e-8):
                    ties.append("stop")
                if stop > end_div or t_n + max(d_n, 1e-6) > t1 + 1e-8:
                    ties.append("start")
                for kind in ties:
                    ET.SubElement(n_el, "tie", {"type": kind})
                notations = ET.SubElement(n_el, "notations")
                for kind in ties:
                    ET.SubElement(notations, "tied", {"type": kind})
                tech_el = ET.SubElement(notations, "technical")
                xml_string = str(strings - s_n)
                ET.SubElement(tech_el, "string").text = xml_string
                ET.SubElement(tech_el, "fret").text = str(f_n)
                ET.SubElement(
                    tech_el, "other-technical"
                ).text = f"t={t_n:.4f};d={d_n:.4f}"
                techs = set() if "stop" in ties else set(expanded_techniques(n))
                if "hammer_on" in techs:
                    ET.SubElement(tech_el, "hammer-on", {"type": "start"}).text = "H"
                if "pull_off" in techs:
                    ET.SubElement(tech_el, "pull-off", {"type": "start"}).text = "P"
                if "bend" in techs:
                    bend_el = ET.SubElement(tech_el, "bend")
                    ET.SubElement(bend_el, "bend-alter").text = str(
                        float(n.get("bend_value", n.get("bn", 1.0)))
                    )
                if "stop" not in ties:
                    if source_index in destinations:
                        ET.SubElement(
                            notations, "slide", {"type": "stop", "number": xml_string}
                        )
                    if source_index in slides:
                        ET.SubElement(
                            notations,
                            "slide",
                            {"type": "start", "number": xml_string},
                        )

    ET.indent(score, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(
        score, encoding="unicode"
    )


def import_and_align_external_tab(
    xml_path: str | Path,
    audio: np.ndarray | None = None,
    sample_rate: int = 44100,
    *,
    max_lag_sec: float = 0.60,
    snap_window_sec: float = 0.045,
) -> dict[str, Any]:
    """Import an external MusicXML tab and auto-align timestamps to audio."""
    path = Path(xml_path)
    tree = ET.parse(path)
    root = tree.getroot()
    staff = root.find("./part/measure/attributes/staff-details")
    strings = 4 if staff is not None and staff.findtext("staff-lines") == "4" else 6
    open_midi = list(base_open_midi(strings))
    if staff is not None:
        for tuning in staff.findall("staff-tuning"):
            index = int(tuning.get("line", "0")) - 1
            step = tuning.findtext("tuning-step", "")
            octave = tuning.findtext("tuning-octave")
            if 0 <= index < strings and step in tuple("ABCDEFG") and octave is not None:
                open_midi[index] = (
                    12 * (int(octave) + 1)
                    + "C D EF G A B".index(step)
                    + int(tuning.findtext("tuning-alter", "0"))
                )
    capo = 0
    raw_notes: list[dict[str, Any]] = []

    if root.tag != "score-partwise":
        raise ValueError(
            f"Unsupported tab XML root element '{root.tag}'; expected MusicXML <score-partwise>"
        )

    if True:
        # MusicXML <score-partwise> reader
        cur_time = 0.0
        for m_idx, m_el in enumerate(root.findall(".//measure")):
            m_base = float(m_idx) * 2.0
            cur_time = m_base
            for n_el in m_el.findall("note"):
                dur_divs = float((n_el.findtext("duration") or "4"))
                if n_el.find("rest") is not None:
                    cur_time += dur_divs * 0.125
                    continue
                s_el = n_el.find(".//technical/string")
                f_el = n_el.find(".//technical/fret")
                if s_el is None or f_el is None or not s_el.text or not f_el.text:
                    if n_el.find("chord") is None:
                        cur_time += dur_divs * 0.125
                    continue
                s0 = max(0, min(strings - 1, strings - int(s_el.text)))
                f0 = max(0, min(24, int(f_el.text)))
                t_attr = n_el.attrib.get("timestamp")
                d_attr = n_el.attrib.get("durationSec")
                other_tech = n_el.findtext(".//technical/other-technical") or ""
                if t_attr is None and "t=" in other_tech:
                    for part_tok in other_tech.split(";"):
                        if part_tok.startswith("t="):
                            t_attr = part_tok[2:]
                        elif part_tok.startswith("d="):
                            d_attr = part_tok[2:]
                d_sec = (
                    float(d_attr) if d_attr is not None else max(0.08, dur_divs * 0.125)
                )
                if t_attr is not None:
                    t_sec = float(t_attr)
                else:
                    t_sec = cur_time
                if n_el.find("chord") is None:
                    cur_time += dur_divs * 0.125
                techs: list[str] = []
                if n_el.find(".//technical/hammer-on") is not None:
                    techs.append("hammer_on")
                if n_el.find(".//technical/pull-off") is not None:
                    techs.append("pull_off")
                if n_el.find(".//technical/bend") is not None:
                    techs.append("bend")
                if n_el.find(".//notations/slide") is not None:
                    techs.append("slide")
                raw_notes.append(
                    {
                        "t": round(t_sec, 4),
                        "d": round(d_sec, 4),
                        "string": s0,
                        "fret": f0,
                        "midi": int(open_midi[s0]) + f0,
                        "techniques": techs,
                    }
                )

    raw_notes.sort(key=lambda x: (float(x["t"]), int(x["string"]), int(x["fret"])))
    lag_sec = 0.0
    z_score = 0.0
    snapped_count = 0

    if audio is not None and audio.size > 0 and len(raw_notes) >= 2:
        db, flux, hop_sec = compute_stereo_cqt_and_flux(audio, sample_rate)
        n_bins, n_frames = db.shape
        cs = np.concatenate(
            [np.zeros((n_bins, 1), dtype=np.float32), np.cumsum(db, axis=1)], axis=1
        )
        idx = np.arange(n_frames)
        p1 = np.clip(idx + 4, 0, n_frames)
        b0 = np.clip(idx - 4, 0, n_frames)
        post = (cs[:, p1] - cs[:, idx]) / np.maximum(1, p1 - idx)
        pre = (cs[:, idx] - cs[:, b0]) / np.maximum(1, idx - b0)
        smap = np.maximum(0.0, post - pre)

        note_frames = np.array(
            [int(round(float(n["t"]) / hop_sec)) for n in raw_notes], dtype=np.int32
        )
        note_bins = np.array([int(n["midi"]) - 36 for n in raw_notes], dtype=np.int32)
        valid_mask = (note_bins >= 0) & (note_bins < n_bins)
        v_frames = note_frames[valid_mask]
        v_bins = note_bins[valid_mask]

        if len(v_frames) >= 2 and n_frames >= 4:
            max_lf = max(1, int(round(max_lag_sec / hop_sec)))
            shifts = np.arange(-max_lf, max_lf + 1)
            curve = np.array(
                [
                    float(
                        np.mean(
                            smap[v_bins, np.clip(v_frames + sf_off, 0, n_frames - 1)]
                        )
                    )
                    for sf_off in shifts
                ],
                dtype=np.float32,
            )
            best_k = int(np.argmax(curve))
            best_shift_sec = float(shifts[best_k]) * hop_sec
            lag_sec = -best_shift_sec
            med = float(np.median(curve))
            mad = float(np.median(np.abs(curve - med))) + 1e-6
            z_score = float((curve[best_k] - med) / (1.4826 * mad))

        flux_med = float(np.median(flux)) + 0.1
        win_frames = max(1, int(round(snap_window_sec / hop_sec)))

        aligned: list[dict[str, Any]] = []
        for raw_note in raw_notes:
            t_shifted = max(0.0, float(raw_note["t"]) - lag_sec)
            c_frame = int(round(t_shifted / hop_sec))
            f0 = max(0, c_frame - win_frames)
            f1 = min(len(flux), c_frame + win_frames + 1)
            if f1 > f0:
                local_flux = flux[f0:f1]
                pk_rel = int(np.argmax(local_flux))
                if float(local_flux[pk_rel]) >= flux_med * 1.45:
                    t_snapped = round(float(f0 + pk_rel) * hop_sec, 4)
                    if abs(t_snapped - t_shifted) >= 0.004:
                        snapped_count += 1
                    t_shifted = t_snapped
            item = dict(raw_note)
            item["t"] = round(t_shifted, 4)
            points = raw_note.get("bend_points")
            if isinstance(points, list) and points:
                item["bend_points"] = [
                    {"t": item["t"] + (p["t"] - raw_note["t"]), "v": p["v"]}
                    for p in points
                ]
            aligned.append(item)
        raw_notes = sanitize_same_string_intervals(aligned)
        for note in raw_notes:
            clip_note_bend(note)

    return {
        "notes": raw_notes,
        "open_midi": open_midi,
        "capo": capo,
        "best_lag_sec": round(lag_sec, 4),
        "z_score": round(z_score, 3),
        "snapped_notes": snapped_count,
    }
