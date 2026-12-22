"""Shared note accessors, FeedBack wire serializers, F1 matching, and validated .feedpak writers."""

from __future__ import annotations

from src.models.technique_flags import TECHNIQUE_FLAGS

import json
import os
from pathlib import Path
import tempfile
from typing import Any
import zipfile

import yaml

from src.formatting.chart_serializer import midi_to_note_name
from src.models.chart import CanonicalBendPoint, CanonicalNote
from src.packaging.validation import validate_package

STANDARD_OPEN_MIDI: tuple[int, ...] = (40, 45, 50, 55, 59, 64)


def note_time(n: dict[str, Any]) -> float:
    """Return canonical note onset timestamp in seconds."""
    return float(n.get("t", n.get("time", n.get("start", 0.0))))


def note_dur(n: dict[str, Any], *, default: float = 0.12) -> float:
    """Read a sustain in seconds, including sub-30 ms notes clipped at reattack."""
    for key in ("dur", "d", "sus", "duration", "sustain", "duration_seconds"):
        if key in n:
            return max(0.0, float(n[key]))
    return default


def note_string(n: dict[str, Any]) -> int:
    """Return 0-indexed guitar string (0=Low E2 .. 5=High E4)."""
    return int(n.get("string", n.get("s", 0)))


def note_fret(n: dict[str, Any]) -> int:
    """Return integer fret number (0..24)."""
    return int(n.get("fret", n.get("f", 0)))


def note_pitch(
    n: dict[str, Any],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
) -> int:
    """Return MIDI pitch of a note given its string/fret or explicit midi field."""
    if "midi" in n:
        return int(n["midi"])
    if "expectedMidi" in n:
        return int(n["expectedMidi"])
    if "pitch" in n:
        return int(n["pitch"])
    s = max(0, min(len(open_midi) - 1, note_string(n)))
    return int(open_midi[s]) + note_fret(n)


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
            item["bend_points"] = [bp.model_dump() for bp in norm_pts]
            CanonicalNote(
                t=onset,
                d=max(0.03, sustain),
                string=item["string"],
                fret=item["fret"],
                bend_points=norm_pts,
            )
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
    """Strip physically impossible hammer-ons, pull-offs, and degenerate slides.

    Removes ``hammer_on`` on open strings or non-ascending same-string pairs,
    ``pull_off`` without a higher preceding fret on the same string, and
    slides whose target equals the note's own fret or is negative.
    """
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


def serialize_feedback_arrangement_notes(
    notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    *,
    duration: float | None = None,
    include_layer: bool = False,
) -> list[dict[str, Any]]:
    """Serialize internal notes to canonical FeedBack / .feedpak JSON arrangement notes."""
    serialized: list[dict[str, Any]] = []
    for n in finalize_arrangement_notes(notes, duration=duration):
        s = n["string"]
        f = n["fret"]
        midi = int(open_midi[s]) + f
        t_val = n["t"]
        item: dict[str, Any] = {
            "string": s,
            "fret": f,
            "time": t_val,
            "sus": n["d"],
            "expectedMidi": midi,
            "noteName": midi_to_note_name(midi),
            "t": t_val,
            "s": s,
            "f": f,
        }
        if "sourceMidi" in n:
            item["sourceMidi"] = n["sourceMidi"]
        if n.get("sourcePart") or n.get("source_part"):
            item["sourcePart"] = str(n.get("sourcePart") or n.get("source_part"))
        if include_layer:
            item["layer"] = str(n.get("layer") or "lead_foreground")
        techs = list(n.get("techniques") or [])
        if curve := n.get("bend_points"):
            canonical = CanonicalNote.model_validate(n)
            item["bn"] = n["bend_value"]
            item["bnv"] = [
                {"t": p.t - canonical.t, "v": p.v} for p in canonical.bend_points
            ]
        if techs:
            item["techniques"] = techs
            for k_name, wire in TECHNIQUE_FLAGS.items():
                if k_name in techs:
                    item[wire] = True
            if n.get("slide_to_fret") is not None and (
                "slide" in techs or not include_layer
            ):
                item["sl"] = int(n["slide_to_fret"])
            if (
                not curve
                and n.get("bend_value") is not None
                and ("bend" in techs or not include_layer)
            ):
                item["bn"] = float(n["bend_value"])
        serialized.append(item)

    return serialized


class _NoAliasSafeDumper(yaml.SafeDumper):
    """YAML SafeDumper that never emits anchor/alias references for shared objects."""

    def ignore_aliases(self, data: Any) -> bool:
        return True


def write_validated_feedpak(
    dest_path: Path,
    manifest: dict[str, Any],
    arrangements_by_path: dict[str, dict[str, Any]],
    *,
    stem_files: dict[str, Path] | None = None,
    stem_blobs: dict[str, bytes] | None = None,
    validate: bool = True,
    chord_display: bool = False,
    keep_revisions: bool = False,
) -> Path:
    """Write a .feedpak archive to a temp file, run validate_package(), and atomically publish."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=str(dest_path.parent), suffix=".feedpak.tmp", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)

    try:
        manifest_yaml = yaml.dump(
            manifest,
            Dumper=_NoAliasSafeDumper,
            sort_keys=False,
            allow_unicode=True,
        ).encode("utf-8")
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as out_zf:
            out_zf.writestr("manifest.yaml", manifest_yaml)
            for arr_path, arr_obj in arrangements_by_path.items():
                if chord_display and any(
                    entry.get("file") == arr_path
                    and entry.get("type", "lead") in {"lead", "rhythm"}
                    for entry in manifest.get("arrangements", [])
                ):
                    from src.formatting.chord_shapes import with_feedback_chords

                    arr_obj = with_feedback_chords(arr_obj)
                out_zf.writestr(
                    arr_path,
                    json.dumps(arr_obj, separators=(",", ":")).encode("utf-8"),
                )
            for arc_name, src_file in (stem_files or {}).items():
                out_zf.write(src_file, arc_name)
            for arc_name, blob in (stem_blobs or {}).items():
                out_zf.writestr(arc_name, blob)

        if validate:
            with zipfile.ZipFile(tmp_path) as check_zf:
                validate_package(check_zf)

        if keep_revisions:
            from itertools import count

            from src.packaging.publication import publish_new

            for version in count(1):
                target = (
                    dest_path
                    if version == 1
                    else dest_path.with_stem(f"{dest_path.stem} ({version})")
                )
                try:
                    publish_new(tmp_path, target)
                except FileExistsError:
                    continue
                tmp_path.unlink(missing_ok=True)
                return target
        else:
            os.replace(tmp_path, dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest_path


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
