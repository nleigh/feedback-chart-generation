"""Canonical note accessors, bend/technique sanitizers, and greedy F1 matching."""

from __future__ import annotations

from typing import Any

from src.models.chart import CanonicalBendPoint, CanonicalNote
from src.models.chord_events import flatten_chord_notes
from src.models.tuning import STANDARD_OPEN_MIDI as STANDARD_OPEN_MIDI
from src.models.tuning import resolve_open_midi


def note_time(n: dict[str, Any]) -> float:
    """Return canonical note onset timestamp in seconds."""
    return float(n.get("t", n.get("time", n.get("time_seconds", n.get("start", 0.0)))))


def note_dur(n: dict[str, Any], *, default: float = 0.12) -> float:
    """Read a sustain in seconds, including sub-30 ms notes clipped at reattack."""
    for key in ("dur", "d", "sus", "duration", "sustain", "duration_seconds"):
        if key in n:
            return max(0.0, float(n[key]))
    return default


def note_string(n: dict[str, Any]) -> int:
    """Return 0-indexed string index (0=lowest string)."""
    return int(n.get("string", n.get("s", 0)))


def note_fret(n: dict[str, Any]) -> int:
    """Return integer fret number (0..24)."""
    return int(n.get("fret", n.get("f", 0)))


def note_pitch(
    n: dict[str, Any],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
) -> int:
    """Prefer an explicit MIDI pitch, falling back to the string and fret."""
    for key in ("midi", "expectedMidi", "pitch"):
        value = n.get(key)
        if value is not None:
            return int(value)
    s = max(0, min(len(open_midi) - 1, note_string(n)))
    return int(open_midi[s]) + note_fret(n)


def pitched_notes(
    chart: dict[str, Any], entry: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Expand a chart into copies with sounding MIDI pitches for review.

    Prefer manifest tuning and capo over standalone chart metadata. The wire
    instrument determines the open strings even for a guitar playing a bass line.
    """
    entry = entry or {}
    _, open_midi = resolve_open_midi(
        entry.get("tuning", chart.get("tuning")),
        int(entry.get("capo", chart.get("capo")) or 0),
        is_bass=entry.get("type", chart.get("type")) == "bass",
    )
    notes = flatten_chord_notes(chart)
    for note in notes:
        if note.get("expectedMidi") is None:
            note["expectedMidi"] = note_pitch(note, open_midi)
        else:
            note["expectedMidi"] = int(note["expectedMidi"])
    return notes


def set_time_dur_sf(
    n: dict[str, Any],
    t_val: float,
    d_val: float,
    s_val: int,
    f_val: int,
) -> dict[str, Any]:
    """Return a shallow copy of note dict with updated timestamp, duration, string, and fret."""
    out = dict(n)
    out["t"] = round(float(t_val), 4)
    out["d"] = round(float(d_val), 4)
    out["string"] = int(s_val)
    out["fret"] = int(f_val)
    if "time" in out:
        out["time"] = out["t"]
    for key in ("dur", "sus", "duration", "sustain", "duration_seconds"):
        if key in out:
            out[key] = out["d"]
    if "s" in out:
        out["s"] = out["string"]
    if "f" in out:
        out["f"] = out["fret"]
    return out


def sanitize_note_bend_points(
    note: dict[str, Any],
    *,
    onset: float | None = None,
    sustain: float | None = None,
) -> list[dict[str, float]] | None:
    """Normalize ``bend_points`` / ``bnv`` into strictly increasing points inside ``[t, t + d]``."""
    raw = note.get("bend_points") or note.get("bnv")
    if not isinstance(raw, list) or not raw:
        return None
    t0 = note_time(note) if onset is None else float(onset)
    d0 = max(0.001, note_dur(note) if sustain is None else float(sustain))
    end = min(t0 + d0, round(t0 + d0, 4))
    pts: list[tuple[float, float]] = []
    for bp in raw:
        if isinstance(bp, dict) and "t" in bp and "v" in bp:
            pts.append((float(bp["t"]), float(bp["v"])))
    if not pts:
        return None
    if not note.get("bend_points") and note.get("bnv"):
        pts = [(t0 + bt, bv) for bt, bv in pts]
    cleaned: list[dict[str, float]] = []
    last_t = -1.0
    for bt, bv in sorted(pts, key=lambda x: x[0]):
        bt_c = min(t0 + d0, max(t0, round(max(t0, min(end, bt)), 4)))
        if bt_c <= last_t:
            continue
        cleaned.append({"t": bt_c, "v": round(max(0.0, bv), 4)})
        last_t = bt_c
    return cleaned if len(cleaned) >= 2 else None


def clip_note_bend(note: dict[str, Any]) -> None:
    """Trim a validated bend to the note's final interval in place."""
    if not note.get("bend_points"):
        return
    points = [CanonicalBendPoint.model_validate(p) for p in note["bend_points"]]
    if any(a.t >= b.t for a, b in zip(points, points[1:])):
        raise ValueError("Bend point times must be strictly increasing")
    start = note_time(note)
    end = round(start + note_dur(note), 4)
    retained = [p for p in points if start <= p.t <= end]
    for boundary in (start, end):
        for before, after in zip(points, points[1:]):
            if before.t < boundary < after.t:
                fraction = (boundary - before.t) / (after.t - before.t)
                value = before.v + fraction * (after.v - before.v)
                retained.append(CanonicalBendPoint(t=boundary, v=value))
                break
    note.pop("bn", None)
    peak_bend = max((p.v for p in retained), default=0.0)
    if retained and peak_bend >= 0.20:
        note["bend_points"] = [
            p.model_dump() for p in sorted(retained, key=lambda p: p.t)
        ]
        note["bend_value"] = peak_bend
    else:
        note.pop("bend_points")
        note.pop("bend_value", None)
        note["techniques"] = [
            tech for tech in (note.get("techniques") or []) if tech != "bend"
        ]


def clip_shortened_note_bend(original: dict[str, Any], updated: dict[str, Any]) -> None:
    """Validate an original bend curve and clip it when a note sustain shrinks."""
    points = updated.get("bend_points")
    if not points or note_dur(updated) >= note_dur(original):
        return
    CanonicalNote(
        t=note_time(original),
        d=note_dur(original),
        string=note_string(original),
        fret=note_fret(original),
        bend_points=points,
    )
    clip_note_bend(updated)


def finalize_arrangement_notes(
    notes: list[dict[str, Any]], *, duration: float | None = None
) -> list[dict[str, Any]]:
    """Preserve note metadata while resolving playable intervals for all exports."""
    normalized = []
    for n in notes:
        onset = max(0.0, note_time(n))
        t = round(onset, 4)
        remaining = (
            round(duration - t, 4) if duration is not None and duration > 0 else None
        )
        if remaining is not None and remaining <= 0:
            continue
        sustain = note_dur(n)
        d = max(0.03, sustain)
        if remaining is not None:
            d = min(d, remaining)
        item = set_time_dur_sf(
            n, t, d, max(0, min(5, note_string(n))), max(0, min(24, note_fret(n)))
        )
        if points := item.get("bend_points"):
            end_exact = onset + max(0.03, sustain)
            norm_pts: list[CanonicalBendPoint] = []
            for p in points:
                bp = CanonicalBendPoint.model_validate(p)
                if 0.0 < bp.t - end_exact <= 1e-7:
                    bp = CanonicalBendPoint(t=end_exact, v=bp.v)
                elif 0.0 < onset - bp.t <= 1e-7:
                    bp = CanonicalBendPoint(t=onset, v=bp.v)
                norm_pts.append(bp)
            CanonicalNote(
                t=onset,
                d=max(0.03, sustain),
                string=item["string"],
                fret=item["fret"],
                bend_points=norm_pts,
            )
            span = max(0.03, sustain)
            rounded_span = round(span, 4)
            item["bend_points"] = [
                {
                    "t": min(
                        round(t + rounded_span, 4),
                        t + (bp.t - onset) * rounded_span / span,
                    ),
                    "v": bp.v,
                }
                for bp in norm_pts
            ]
        elif item.get("bnv"):
            sanitized = sanitize_note_bend_points(item, onset=t, sustain=d)
            if sanitized is not None:
                item["bend_points"] = sanitized
                CanonicalNote(
                    t=t,
                    d=d,
                    string=item["string"],
                    fret=item["fret"],
                    bend_points=[
                        CanonicalBendPoint.model_validate(p) for p in sanitized
                    ],
                )
        normalized.append(item)

    normalized.sort(key=lambda n: (n["t"], n["string"], n["fret"]))
    result: list[dict[str, Any]] = []
    last: dict[int, int] = {}
    for n in normalized:
        string = n["string"]
        if string in last:
            index = last[string]
            previous = result[index]
            gap = round(n["t"] - previous["t"], 4)
            if gap <= 0.001:
                continue
            available = round(max(0.001, gap - 0.001), 4)
            if previous["d"] > available:
                result[index] = set_time_dur_sf(
                    previous, previous["t"], available, string, previous["fret"]
                )
        last[string] = len(result)
        result.append(n)
    for n in result:
        clip_note_bend(n)
    return result


def sanitize_post_fingering_techniques(
    notes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Strip physically impossible hammer-ons, pull-offs, and degenerate slides."""
    ordered = sorted(
        (dict(n) for n in notes),
        key=lambda n: (note_time(n), note_string(n), note_fret(n)),
    )
    prev_fret_by_string: dict[int, int] = {}
    for note in ordered:
        string = note_string(note)
        fret = note_fret(note)
        prev_fret = prev_fret_by_string.get(string)
        had_techniques = "techniques" in note
        techs = list(note.get("techniques") or [])

        if ("hammer_on" in techs or note.get("ho")) and (
            fret == 0 or prev_fret is None or fret <= prev_fret
        ):
            techs = [t for t in techs if t != "hammer_on"]
            note.pop("ho", None)

        if ("pull_off" in techs or note.get("po")) and (
            prev_fret is None or fret >= prev_fret
        ):
            techs = [t for t in techs if t != "pull_off"]
            note.pop("po", None)

        raw_slide = note.get("slide_to_fret", note.get("sl"))
        if raw_slide is not None:
            slide_target = int(raw_slide)
            if slide_target < 0 or slide_target == fret:
                note.pop("slide_to_fret", None)
                note.pop("sl", None)
                techs = [t for t in techs if t != "slide"]

        if had_techniques or techs:
            note["techniques"] = techs
        prev_fret_by_string[string] = fret
    return ordered


def enforce_capo_physical_fret_limit(
    notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    capo: int = 0,
    *,
    max_physical_fret: int = 24,
) -> list[dict[str, Any]]:
    """Revoice notes or slides that exceed ``max_physical_fret`` under ``capo``."""
    capo_int = int(capo)
    if capo_int <= 0:
        return [dict(n) for n in notes]
    max_fret = int(max_physical_fret) - capo_int
    if max_fret < 0:
        raise ValueError(
            f"Capo {capo_int} exceeds physical fret limit {max_physical_fret}"
        )
    result = [dict(n) for n in notes]
    for index, note in enumerate(result):
        string = note_string(note)
        fret = note_fret(note)
        raw_slide = note.get("slide_to_fret", note.get("sl"))
        slide = int(raw_slide) if raw_slide is not None else None
        if fret <= max_fret and (slide is None or slide <= max_fret):
            continue
        onset = note_time(note)
        end = onset + note_dur(note)
        occupied = {
            note_string(other)
            for j, other in enumerate(result)
            if j != index
            and note_time(other) < max(end, onset + 0.001)
            and max(note_time(other) + note_dur(other), note_time(other) + 0.001)
            > onset
        }
        pitch = int(open_midi[string]) + fret
        candidates = [
            (cand_string, pitch - int(open_pitch))
            for cand_string, open_pitch in enumerate(open_midi)
            if 0 <= pitch - int(open_pitch) <= max_fret
        ]
        for new_string, new_fret in sorted(
            candidates, key=lambda pair: (abs(pair[0] - string), pair[1])
        ):
            slide_to = (
                None
                if slide is None
                else slide + int(open_midi[string]) - int(open_midi[new_string])
            )
            if new_string in occupied or (
                slide_to is not None and not 0 <= slide_to <= max_fret
            ):
                continue
            updated = dict(note, string=new_string, fret=new_fret)
            for alias, value in (("s", new_string), ("f", new_fret), ("sl", slide_to)):
                if alias in updated and value is not None:
                    updated[alias] = value
            if slide_to is not None:
                updated["slide_to_fret"] = slide_to
            result[index] = updated
            break
        else:
            raise ValueError(
                f"No playable physical fret <= {max_physical_fret} position at "
                f"{onset:.4f}s for string/fret {string}/{fret} with capo {capo_int}"
            )
    return result


def match_notes_f1(
    pred_notes: list[dict[str, Any]],
    ref_notes: list[dict[str, Any]],
    *,
    onset_tol: float = 0.050,
    require_sf: bool = False,
) -> tuple[float, float, float]:
    """Compute one-to-one greedy (F1, precision, recall) on pitch or exact string+fret."""
    used: set[int] = set()
    tp = 0
    for pn in sorted(pred_notes, key=note_time):
        pt = note_time(pn)
        pm = int(pn.get("midi", pn.get("pitch", 0)))
        ps = note_string(pn)
        pf = note_fret(pn)
        best_i: int | None = None
        best_dt = onset_tol + 1.0
        for i, rn in enumerate(ref_notes):
            if i in used:
                continue
            rm = int(rn.get("midi", rn.get("pitch", 0)))
            if rm != pm:
                continue
            if require_sf and (note_string(rn) != ps or note_fret(rn) != pf):
                continue
            dt = abs(note_time(rn) - pt)
            if dt <= onset_tol and dt < best_dt:
                best_dt = dt
                best_i = i
        if best_i is not None:
            used.add(best_i)
            tp += 1
    prec = tp / max(1, len(pred_notes))
    rec = tp / max(1, len(ref_notes))
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return f1, prec, rec
