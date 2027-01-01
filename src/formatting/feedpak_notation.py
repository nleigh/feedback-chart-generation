"""Engraved staff and rhythmic notation serialization for FeedBack (``notation_<id>.json``)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.ml.lead_tab_refiner import STANDARD_OPEN_MIDI
from src.formatting.meter import signature_pair

_STANDARD_DURS: tuple[tuple[float, int, int], ...] = (
    (6.0, 1, 1),
    (4.0, 1, 0),
    (3.0, 2, 1),
    (2.0, 2, 0),
    (1.5, 4, 1),
    (1.0, 4, 0),
    (0.75, 8, 1),
    (0.5, 8, 0),
    (0.375, 16, 1),
    (0.25, 16, 0),
    (0.125, 32, 0),
)


def _quantize_duration_beats(dur_beats: float) -> tuple[int, int]:
    best_dur = 8
    best_dot = 0
    best_err = 1e9
    clamped = max(0.125, min(6.0, float(dur_beats)))
    for length, denom, dots in _STANDARD_DURS:
        err = abs(length - clamped)
        if err < best_err:
            best_err = err
            best_dur = denom
            best_dot = dots
    return best_dur, best_dot


def _detect_triplet_slots(
    onset_beats: list[float], tol_beats: float = 0.08
) -> set[int]:
    triplet_indices: set[int] = set()
    by_beat: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for idx, ob in enumerate(onset_beats):
        bi = int(ob)
        by_beat[bi].append((idx, ob - bi))
    for items in by_beat.values():
        if len(items) == 3:
            fracs = [f for _, f in items]
            targets = (0.0, 1.0 / 3.0, 2.0 / 3.0)
            if all(abs(f - tgt) <= tol_beats for f, tgt in zip(fracs, targets)):
                for idx, _ in items:
                    triplet_indices.add(idx)
    return triplet_indices


def build_feedback_notation_payload(
    notes: list[dict[str, Any]],
    beats: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    *,
    instrument: str = "guitar",
    clef: str = "G2",
    label: str = "Guitar",
    capo: int = 0,
    tuning_offsets: list[int] | None = None,
    time_signatures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Serialize beat-aligned notes into FeedBack's ``notation_<id>.json`` schema v1."""
    if not beats:
        return {
            "version": 1,
            "instrument": instrument,
            "staves": [{"id": "rh", "clef": clef, "label": label}],
            "measures": [],
        }

    ordered_beats = sorted(beats, key=lambda b: float(b.get("time", 0.0)))
    measure_starts: list[tuple[int, float, int]] = []
    for idx, b in enumerate(ordered_beats):
        m = int(b.get("measure", -1))
        if m >= 1:
            measure_starts.append((m, float(b["time"]), idx))
    if not measure_starts:
        measure_starts = [(1, float(ordered_beats[0]["time"]), 0)]
    elif measure_starts[0][2] > 0:
        measure_starts.insert(0, (0, float(ordered_beats[0]["time"]), 0))

    ts_map = sorted(
        time_signatures or [{"time": 0.0, "ts": [4, 4]}],
        key=lambda ev: float(ev.get("time", 0.0)),
    )

    def _ts_at(t_sec: float) -> list[int]:
        cur = list(signature_pair(ts_map[0]) or (4, 4))
        for ev in ts_map:
            if float(ev.get("time", 0.0)) <= t_sec + 1e-3:
                raw = signature_pair(ev)
                if raw is not None:
                    cur = list(raw)
        return cur

    parsed_notes: list[dict[str, Any]] = []
    for n in notes:
        t = float(n.get("t", n.get("time", 0.0)))
        d = max(0.03, float(n.get("d", n.get("sus", n.get("dur", 0.12)))))
        s = n.get("string", n.get("s"))
        f = n.get("fret", n.get("f"))
        midi = n.get("expectedMidi", n.get("midi", n.get("pitch")))
        if (
            midi is None
            and s is not None
            and f is not None
            and 0 <= int(s) < len(open_midi)
        ):
            midi = int(open_midi[int(s)]) + int(f)
        if midi is None:
            continue
        item: dict[str, Any] = {"t": t, "d": d, "midi": max(0, min(127, int(midi)))}
        if s is not None and f is not None:
            item["string"] = int(s)
            item["fret"] = int(f)
        techs = set(n.get("techniques") or [])
        if "hammer_on" in techs or n.get("ho"):
            item["ho"] = True
        if "pull_off" in techs or n.get("po"):
            item["po"] = True
        if "vibrato" in techs or n.get("vb"):
            item["vib"] = True
        if "palm_mute" in techs or n.get("pm"):
            item["pm"] = True
        if n.get("sl") is not None or n.get("slide_to_fret") is not None:
            item["sl"] = int(n["sl"] if n.get("sl") is not None else n["slide_to_fret"])
        if n.get("bn") is not None or n.get("bend_value") is not None:
            item["bn"] = round(
                float(n["bn"] if n.get("bn") is not None else n["bend_value"]), 2
            )
        parsed_notes.append(item)

    parsed_notes.sort(key=lambda x: (x["t"], x["midi"]))

    measures_out: list[dict[str, Any]] = []
    prev_ts: list[int] | None = None
    prev_tempo: float | None = None

    for m_pos, (m_num, m_start, beat_idx) in enumerate(measure_starts):
        ts = _ts_at(m_start)
        if m_pos + 1 < len(measure_starts):
            m_end = measure_starts[m_pos + 1][1]
            next_beat_idx = measure_starts[m_pos + 1][2]
        else:
            last = float(ordered_beats[-1]["time"])
            step = (
                last - float(ordered_beats[-2]["time"])
                if len(ordered_beats) > 1
                else 0.5
            )
            next_beat_idx = max(len(ordered_beats), beat_idx + ts[0])
            m_end = last + step * (next_beat_idx - len(ordered_beats) + 1)

        m_beats_count = max(1, next_beat_idx - beat_idx)
        m_dur = max(0.25, m_end - m_start)
        quarter_count = m_beats_count * 4.0 / ts[1]
        sec_per_beat = m_dur / quarter_count
        tempo = round(60.0 / max(0.15, sec_per_beat), 2)

        m_notes = [n for n in parsed_notes if m_start - 0.015 <= n["t"] < m_end - 0.015]
        grouped: list[list[dict[str, Any]]] = []
        for n in m_notes:
            if grouped and abs(n["t"] - grouped[-1][0]["t"]) <= 0.025:
                grouped[-1].append(n)
            else:
                grouped.append([n])

        voice_beats: list[dict[str, Any]] = []
        if not grouped:
            rest_dur, rest_dot = _quantize_duration_beats(quarter_count)
            rest_beat: dict[str, Any] = {
                "t": round(m_start, 3),
                "dur": rest_dur,
                "rest": True,
            }
            if rest_dot:
                rest_beat["dot"] = rest_dot
            voice_beats.append(rest_beat)
        else:
            onset_beats = [
                max(0.0, (grp[0]["t"] - m_start) / sec_per_beat) for grp in grouped
            ]
            triplets = _detect_triplet_slots(onset_beats)
            if onset_beats[0] >= 0.25:
                r_dur, r_dot = _quantize_duration_beats(onset_beats[0])
                lead_rest: dict[str, Any] = {
                    "t": round(m_start, 3),
                    "dur": r_dur,
                    "rest": True,
                }
                if r_dot:
                    lead_rest["dot"] = r_dot
                voice_beats.append(lead_rest)

            for g_idx, grp in enumerate(grouped):
                t_grp = round(max(0.0, grp[0]["t"]), 3)
                next_t = (
                    grouped[g_idx + 1][0]["t"] if g_idx + 1 < len(grouped) else m_end
                )
                span_beats = max(0.125, (next_t - grp[0]["t"]) / sec_per_beat)
                if g_idx in triplets:
                    dur_val, dot_val = 8, 0
                else:
                    dur_val, dot_val = _quantize_duration_beats(span_beats)

                beat_obj: dict[str, Any] = {"t": t_grp, "dur": dur_val}
                if dot_val:
                    beat_obj["dot"] = dot_val
                if g_idx in triplets:
                    beat_obj["tu"] = [3, 2]

                has_vib = any(n.get("vib") for n in grp)
                if has_vib:
                    beat_obj["vib"] = True

                beat_notes: list[dict[str, Any]] = []
                for n in grp:
                    nd: dict[str, Any] = {"midi": n["midi"]}
                    if "string" in n and "fret" in n:
                        nd["string"] = n["string"]
                        nd["fret"] = n["fret"]
                    for k in ("ho", "po", "pm", "sl", "bn"):
                        if k in n:
                            nd[k] = n[k]
                    beat_notes.append(nd)
                beat_obj["notes"] = beat_notes
                voice_beats.append(beat_obj)

        staff_entry: dict[str, Any] = {"voices": [{"v": 1, "beats": voice_beats}]}
        if m_pos == 0:
            staff_entry["clef"] = clef

        measure_obj: dict[str, Any] = {
            "idx": m_num,
            "t": round(m_start, 4),
            "staves": {"rh": staff_entry},
        }
        if ts != prev_ts:
            measure_obj["ts"] = ts
            prev_ts = ts
        if prev_tempo is None or abs(tempo - prev_tempo) >= 1.5:
            measure_obj["tempo"] = tempo
            prev_tempo = tempo
        measures_out.append(measure_obj)

    staff_def: dict[str, Any] = {"id": "rh", "clef": clef, "label": label}
    if tuning_offsets is not None:
        staff_def["tuning"] = list(tuning_offsets)
    if capo:
        staff_def["capo"] = int(capo)

    return {
        "version": 1,
        "instrument": instrument,
        "staves": [staff_def],
        "measures": measures_out,
    }
