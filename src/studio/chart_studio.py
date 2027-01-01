"""Collaborative Chart Studio engine for editing, propagating, and exporting .feedpak charts."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import re
from typing import Any
import zipfile

import numpy as np
import yaml

from src.formatting.chart_serializer import build_beat_grid, midi_to_note_name
from src.formatting.meter import grid_meter
from src.formatting.musicxml_report import inspect_musicxml
from src.ml.chart_arrangement_enhancer import (
    export_musicxml,
    generate_dynamic_difficulty_levels,
    import_and_align_external_tab,
    segment_song_sections,
)
from src.ml.chord_playability import audit_sounding_grips, natural_guitar_notes
from src.ml.lead_tab_refiner import (
    detect_chord_shapes,
    generate_fret_hand_anchors,
    valid_guitar_positions,
    viterbi_decode_fretboard,
)
from src.models.chart import CanonicalBendPoint
from src.models.chord_events import flatten_chord_notes
from src.models.note_events import clip_note_bend, note_dur, note_time
from src.models.technique_flags import expanded_techniques
from src.models.tuning import (
    BASS_STANDARD_OPEN_MIDI as BASS_STANDARD_OPEN_MIDI,
    STANDARD_OPEN_MIDI,
    base_open_midi,
    resolve_open_midi,
)
from src.packaging.feedpak_writer import (
    serialize_feedback_arrangement_notes,
    write_validated_feedpak,
)
from src.packaging.publication import publish_feedpak
from src.security.safepath import safe_join
from src.studio.musical_identity import recording_clock, revision
from src.studio.pulse import export_pulse, pulse_preview
from src.studio.repeat_voicing import repeat_voicing
from src.studio.studio_models import (
    StudioEditRequest as StudioEditRequest,
    StudioExportRequest as StudioExportRequest,
    StudioNote as StudioNote,
    StudioQARequest as StudioQARequest,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEEDBACK_LIBRARY = Path.home() / ".local" / "share" / "feedback" / "library"


def build_studio_qa_plan(request: StudioQARequest) -> dict[str, Any]:
    """Audit chart notes and emit a structured Stage 8-9 QA routing plan for Chart Studio."""
    notes = list(request.notes)
    r0 = r1 = None
    if request.region_start is not None and request.region_end is not None:
        r0 = min(float(request.region_start), float(request.region_end))
        r1 = max(float(request.region_start), float(request.region_end))
        scoped = [n for n in notes if r0 <= float(n.get("t", 0.0)) <= r1]
    else:
        scoped = notes
    base_open = base_open_midi(len(request.open_midi))
    grips = audit_sounding_grips(
        {
            "notes": notes,
            "tuning": [
                pitch - base
                for pitch, base in zip(request.open_midi, base_open, strict=True)
            ],
        },
        start=r0,
        end=r1,
    )

    muddy_wound = [
        {
            "id": str(n.get("id", "")),
            "t": round(float(n.get("t", 0.0)), 3),
            "string": int(n.get("string", 0)),
            "fret": int(n.get("fret", 0)),
            "midi": int(n.get("midi", 0)),
        }
        for n in scoped
        if int(n.get("string", 0)) in (0, 1) and int(n.get("fret", 0)) >= 11
    ]
    ordered = sorted(scoped, key=lambda item: float(item.get("t", 0.0)))
    large_jumps: list[dict[str, Any]] = []
    for prev, cur in zip(ordered, ordered[1:]):
        dt = float(cur.get("t", 0.0)) - float(prev.get("t", 0.0))
        pf = int(prev.get("fret", 0))
        cf = int(cur.get("fret", 0))
        if 0.02 < dt <= 0.35 and abs(cf - pf) >= 6 and pf > 0 and cf > 0:
            large_jumps.append(
                {
                    "t_prev": round(float(prev.get("t", 0.0)), 3),
                    "t_cur": round(float(cur.get("t", 0.0)), 3),
                    "fret_prev": pf,
                    "fret_cur": cf,
                }
            )
    technique_count = sum(
        len(n.get("techniques") or []) for n in scoped if isinstance(n, dict)
    )
    mode = request.qa_mode
    stages = {
        "local_task_b_voicing": mode in ("local", "both"),
        "local_task_c_techniques": mode in ("local", "both"),
        "frontier_global_box_audit": mode in ("frontier", "both"),
    }
    return {
        "qa_mode": mode,
        "title": request.title,
        "artist": request.artist,
        "scoped_note_count": len(scoped),
        "muddy_wound_count": len(muddy_wound),
        "muddy_wound_samples": muddy_wound[:25],
        "large_jump_count": len(large_jumps),
        "large_jump_samples": large_jumps[:25],
        "grip_flag_count": grips["flagged_attacks"],
        "grip_flags": grips["issues"][:25],
        "technique_tag_count": technique_count,
        "stages": stages,
        "cli_command": (
            f'python scripts/chart_song.py "<audio>" --title "{request.title}" '
            f'--artist "{request.artist}" --qa-mode {mode}'
        ),
    }


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return cleaned[:48] or "chart"


def _chart_id_for_path(path: Path) -> str:
    resolved = str(path.resolve()).lower().encode("utf-8")
    stat = path.stat()
    digest = hashlib.sha256(
        resolved + str((stat.st_size, stat.st_mtime_ns, stat.st_ino)).encode()
    ).hexdigest()[:16]
    return f"{_slugify(path.stem)}-{digest}"


def default_studio_roots(
    output_root: Path | None = None,
    *,
    include_feedback_library: bool = True,
) -> list[Path]:
    """Return ordered directories searched for editable .feedpak charts."""
    candidates: list[Path] = [REPO_ROOT / "output"]
    if output_root is not None:
        candidates.append(output_root)
    if include_feedback_library and DEFAULT_FEEDBACK_LIBRARY.is_dir():
        candidates.append(DEFAULT_FEEDBACK_LIBRARY)
    unique: list[Path] = []
    seen: set[str] = set()
    for root in candidates:
        if not root.is_dir():
            continue
        key = str(root.resolve()).lower()
        if key not in seen:
            seen.add(key)
            unique.append(root.resolve())
    return unique


def _iter_feedpak_files(search_roots: list[Path]) -> list[tuple[Path, Path]]:
    found: list[tuple[Path, Path]] = []
    seen_files: set[str] = set()
    for root in search_roots:
        if not root.is_dir():
            continue
        for pak in sorted(root.rglob("*.feedpak")):
            if not pak.is_file():
                continue
            key = str(pak.resolve()).lower()
            if key not in seen_files:
                seen_files.add(key)
                found.append((root, pak.resolve()))
    return found


def resolve_chart_path(chart_id: str, search_roots: list[Path]) -> Path:
    """Resolve a studio chart_id back to its validated .feedpak path."""
    if not chart_id or "/" in chart_id or "\\" in chart_id or ".." in chart_id:
        raise ValueError("Invalid chart_id")
    for root, pak in _iter_feedpak_files(search_roots):
        if _chart_id_for_path(pak) == chart_id:
            rel = str(pak.relative_to(root))
            return Path(safe_join(str(root), rel))
    raise FileNotFoundError(f"Studio chart not found: {chart_id}")


def discover_studio_charts(search_roots: list[Path]) -> list[dict[str, Any]]:
    """List available .feedpak charts with metadata for the Collaborative Chart Studio."""
    entries: list[dict[str, Any]] = []
    for root, pak in _iter_feedpak_files(search_roots):
        try:
            with zipfile.ZipFile(pak) as zf:
                if "manifest.yaml" not in zf.namelist():
                    continue
                manifest = (
                    yaml.safe_load(zf.read("manifest.yaml").decode("utf-8")) or {}
                )
                arrs = list(manifest.get("arrangements") or [])
                first_file = arrs[0].get("file") if arrs else "arrangements/lead.json"
                note_count = 0
                if first_file and first_file in zf.namelist():
                    arr_data = json.loads(zf.read(first_file).decode("utf-8"))
                    note_count = len(flatten_chord_notes(arr_data))
                stems = [
                    str(s.get("id"))
                    for s in (manifest.get("stems") or [])
                    if isinstance(s, dict) and s.get("id")
                ]
        except Exception:
            continue

        entries.append(
            {
                "chart_id": _chart_id_for_path(pak),
                "filename": pak.name,
                "source_dir": root.name,
                "title": str(manifest.get("title") or pak.stem),
                "artist": str(manifest.get("artist") or "Unknown Artist"),
                "duration": float(manifest.get("duration") or 0.0),
                "note_count": note_count,
                "arrangements": [
                    {
                        "id": str(a.get("id") or f"arr-{idx}"),
                        "name": str(a.get("name") or a.get("id") or "Lead"),
                        "file": str(a.get("file") or "arrangements/lead.json"),
                    }
                    for idx, a in enumerate(arrs)
                    if isinstance(a, dict)
                ],
                "stems": stems,
                "mtime": round(pak.stat().st_mtime, 1),
            }
        )
    entries.sort(key=lambda item: (-float(item["mtime"]), item["title"].lower()))
    return entries


def _normalize_studio_notes(
    raw_notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...],
    max_fret: int = 24,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    ordered = sorted(
        raw_notes,
        key=lambda n: (
            float(n.get("t", n.get("time", 0.0))),
            int(n.get("string", n.get("s", 0))),
            int(n.get("fret", n.get("f", 0))),
        ),
    )
    max_string = max(0, len(open_midi) - 1)
    for idx, n in enumerate(ordered):
        s = max(0, min(max_string, int(n.get("string", n.get("s", 0)))))
        f = max(0, min(max_fret, int(n.get("fret", n.get("f", 0)))))
        t_val = round(max(0.0, float(n.get("t", n.get("time", 0.0)))), 4)
        d_val = round(max(0.0, float(n.get("d", n.get("sus", n.get("dur", 0.12))))), 4)
        midi = int(open_midi[s]) + f
        pos = [
            [ps, pf]
            for ps, pf in valid_guitar_positions(midi, open_midi, max_fret=max_fret)
        ]
        item: dict[str, Any] = {
            "id": str(n.get("id") or f"n-{idx:04d}"),
            "t": t_val,
            "d": d_val,
            "string": s,
            "fret": f,
            "midi": midi,
            "noteName": midi_to_note_name(midi),
            "layer": str(n.get("layer") or "lead_foreground"),
            "techniques": expanded_techniques(n),
            "valid_positions": pos,
        }
        if n.get("slide_to_fret") is not None or n.get("sl") is not None:
            item["slide_to_fret"] = int(
                n["slide_to_fret"] if n.get("slide_to_fret") is not None else n["sl"]
            )
        if n.get("bend_value") is not None or n.get("bn") is not None:
            item["bend_value"] = float(
                n["bend_value"] if n.get("bend_value") is not None else n["bn"]
            )
        if points := n.get("bend_points"):
            item["bend_points"] = points
        elif wire_curve := n.get("bnv"):
            relative = [CanonicalBendPoint.model_validate(p) for p in wire_curve]
            item["bend_points"] = [{"t": t_val + p.t, "v": p.v} for p in relative]
        clip_note_bend(item)
        normalized.append(item)
    return normalized


def _source_tuning(
    arr_data: dict[str, Any], chosen_arr: dict[str, Any]
) -> tuple[list[int], int, list[int]]:
    tuning = arr_data.get("tuning") or chosen_arr.get("tuning")
    capo = int(arr_data.get("capo", chosen_arr.get("capo", 0)))
    offsets, opened = resolve_open_midi(
        tuning if isinstance(tuning, list) else None,
        capo,
        is_bass=chosen_arr.get("type") == "bass",
    )
    return offsets, capo, opened


def _meter_map(
    beats: list[dict[str, Any]],
    manifest: dict[str, Any],
    part: dict[str, Any],
    read: Callable[[str], bytes],
) -> dict[str, Any]:
    if len(beats) < 2:
        return {}
    timeline = manifest.get("song_timeline")
    signatures = json.loads(read(timeline)).get("time_signatures") if timeline else None
    if notation := part.get("notation"):
        measures = json.loads(read(notation)).get("measures", [])
        signatures = [
            {"time": m.get("t", 0), "ts": m["ts"]} for m in measures if m.get("ts")
        ] or signatures
    return grid_meter(beats, signatures)


def load_studio_chart(
    chart_id: str,
    search_roots: list[Path],
    *,
    arrangement_id: str | None = None,
) -> dict[str, Any]:
    """Load one .feedpak chart into a structured Studio workspace payload."""
    pak = resolve_chart_path(chart_id, search_roots)
    with pak.open("rb") as stream, zipfile.ZipFile(stream) as zf:
        stream.seek(0)
        source_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = yaml.safe_load(zf.read("manifest.yaml").decode("utf-8")) or {}
        arrs = [a for a in (manifest.get("arrangements") or []) if isinstance(a, dict)]
        editable = [
            a
            for a in arrs
            if a.get("file")
            and a.get("type", "lead") in {"lead", "rhythm", "bass", "guitar"}
        ]
        matches = [
            a
            for a in editable
            if not arrangement_id or str(a.get("id")) == arrangement_id
        ]
        if not matches or (arrangement_id and len(matches) != 1):
            raise ValueError("Missing, ambiguous or unsupported arrangement")
        chosen_arr = matches[0]
        arr_file = str(chosen_arr["file"])
        arr_data = json.loads(zf.read(arr_file).decode("utf-8"))

        clock = recording_clock(zf, manifest)
        beats = list(arr_data.get("beats") or [])
        meter = _meter_map(beats, manifest, chosen_arr, zf.read)
    tuning_offsets, capo, open_midi = _source_tuning(arr_data, chosen_arr)
    wire = flatten_chord_notes(arr_data)
    notes = _normalize_studio_notes(wire, open_midi)
    identity = revision(
        clock,
        str(chosen_arr.get("id") or "lead"),
        str(chosen_arr.get("type") or "lead"),
        open_midi,
        capo,
        arr_data.get("sections") or [],
        notes,
        wire,
        saved=arr_data.get("studioLineage"),
    )
    duration = float(manifest.get("duration") or 0.0)
    if duration <= 0.0 and notes:
        duration = round(max(n["t"] + n["d"] for n in notes) + 2.0, 2)
    if not beats and duration > 0.0:
        beats = build_beat_grid([], bpm=120.0, duration=duration, beats_per_measure=4)
        if len(beats) > 1:
            meter = grid_meter(beats)

    anchors = generate_fret_hand_anchors(notes)
    chord_templates, shapes = detect_chord_shapes(notes, open_midi=open_midi)
    sections = list(arr_data.get("sections") or [])
    if len(sections) <= 1 and notes:
        sections = segment_song_sections(
            notes, beats=beats, duration=duration, open_midi=open_midi
        )
    levels = generate_dynamic_difficulty_levels(notes, beats=beats, open_midi=open_midi)
    stems = [
        {
            "id": str(s.get("id")),
            "file": str(s.get("file")),
            "default": bool(s.get("default", False)),
        }
        for s in (manifest.get("stems") or [])
        if isinstance(s, dict) and s.get("id") and s.get("file")
    ]
    return {
        "chart_id": chart_id,
        "source_sha256": source_sha256,
        "musical_identity": identity,
        "meter_map": meter,
        "pulse": pulse_preview(arr_data.get("beats") or [], arr_data, manifest),
        "filename": pak.name,
        "title": str(manifest.get("title") or pak.stem),
        "artist": str(manifest.get("artist") or "Unknown Artist"),
        "duration": round(duration, 2),
        "capo": capo,
        "tuning_offsets": tuning_offsets,
        "open_midi": open_midi,
        "arrangement_id": str(chosen_arr.get("id") or "lead"),
        "arrangement_name": str(
            arr_data.get("name") or chosen_arr.get("name") or "Lead Guitar"
        ),
        "arrangements": [
            {"id": str(a.get("id")), "name": str(a.get("name") or a.get("id"))}
            for a in arrs
        ],
        "stems": stems,
        "beats": beats,
        "anchors": anchors,
        "sections": sections,
        "levels": levels,
        "chord_templates": chord_templates,
        "shapes": shapes,
        "notes": notes,
    }


def read_studio_stem_bytes(
    chart_id: str,
    stem_id: str,
    search_roots: list[Path],
) -> tuple[bytes, str]:
    """Read one embedded OGG audio stem from a studio .feedpak archive."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", stem_id):
        raise ValueError("Invalid stem_id")
    pak = resolve_chart_path(chart_id, search_roots)
    with zipfile.ZipFile(pak) as zf:
        manifest = yaml.safe_load(zf.read("manifest.yaml").decode("utf-8")) or {}
        stems = manifest.get("stems") or []
        target_file: str | None = None
        for entry in stems:
            if isinstance(entry, dict) and str(entry.get("id")) == stem_id:
                target_file = str(entry.get("file"))
                break
        if target_file is None:
            candidate = f"stems/{stem_id}.ogg"
            if candidate in zf.namelist():
                target_file = candidate
        if not target_file or target_file not in zf.namelist():
            raise FileNotFoundError(f"Stem '{stem_id}' not found in {pak.name}")
        media_type = "audio/ogg" if target_file.endswith(".ogg") else "audio/wav"
        return zf.read(target_file), media_type


def _selected_indices(
    notes: list[dict[str, Any]],
    note_ids: list[str],
    region_start: float | None,
    region_end: float | None,
) -> set[int]:
    if note_ids:
        requested = set(note_ids)
        selected = {i for i, n in enumerate(notes) if n["id"] in requested}
        if len(selected) != len(requested):
            return set()
        return selected
    if region_start is None or region_end is None:
        return set()
    lo, hi = sorted((region_start, region_end))
    return {i for i, n in enumerate(notes) if lo <= n["t"] < hi}


def _window_chroma_vector(
    notes: list[dict[str, Any]],
    t0: float,
    t1: float,
    open_midi: list[int] | tuple[int, ...],
) -> tuple[np.ndarray, list[int]]:
    vec = np.zeros(12, dtype=np.float64)
    idxs: list[int] = []
    for idx, n in enumerate(notes):
        t_val = float(n["t"])
        if t0 <= t_val <= t1:
            midi = int(open_midi[int(n["string"])]) + int(n["fret"])
            vec[midi % 12] += max(0.08, min(1.0, float(n["d"])))
            idxs.append(idx)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec, idxs


def _find_similar_windows(
    notes: list[dict[str, Any]],
    src_start: float,
    src_end: float,
    open_midi: list[int] | tuple[int, ...],
    *,
    similarity_threshold: float = 0.78,
) -> list[tuple[float, float, float]]:
    """Find non-overlapping windows matching the source phrase's pitch-class chroma."""
    src_vec, src_idxs = _window_chroma_vector(notes, src_start, src_end, open_midi)
    if not src_idxs or float(np.linalg.norm(src_vec)) < 1e-8:
        return [(round(src_start, 3), round(src_end, 3), 1.0)]

    src_times = [float(notes[i]["t"]) for i in src_idxs]
    tight_start = min(src_times)
    tight_end = max(src_times)
    phrase_span = max(0.4, tight_end - tight_start)
    pad = 0.08
    win_len = phrase_span + 2.0 * pad

    onset_starts = sorted({round(float(n["t"]) - pad, 3) for n in notes})
    candidates: list[tuple[float, float, float, float]] = []
    for t_cur in onset_starts:
        t_hi = t_cur + win_len
        if not (t_hi <= src_start or t_cur >= src_end):
            continue
        vec, idxs = _window_chroma_vector(notes, t_cur, t_hi, open_midi)
        if len(idxs) < max(2, len(src_idxs) // 2):
            continue
        sim = float(np.dot(src_vec, vec))
        if sim >= similarity_threshold:
            coverage = min(1.0, float(len(idxs)) / float(max(1, len(src_idxs))))
            rank_score = sim * (0.7 + 0.3 * coverage)
            candidates.append((rank_score, sim, t_cur, t_hi))

    ranked: list[tuple[float, float, float, float]] = [
        (2.0, 1.0, src_start, src_end),
        *candidates,
    ]
    ranked.sort(key=lambda item: (-item[0], item[2]))
    chosen: list[tuple[float, float, float]] = []
    for _rank, sim, a, b in ranked:
        if any(not (b <= ca or a >= cb) for ca, cb, _ in chosen):
            continue
        chosen.append((round(a, 3), round(b, 3), round(sim, 4)))
    chosen.sort(key=lambda item: item[0])
    return chosen


def _validated_export_notes(
    notes: list[dict[str, Any]], open_midi: list[int] | tuple[int, ...]
) -> list[dict[str, Any]]:
    from src.models.playability import validate_string_intervals

    for note in notes:
        raw_string = int(note.get("string", note.get("s", 0)))
        if not 0 <= raw_string < len(open_midi):
            raise ValueError(
                f"Note string {raw_string} out of range for {len(open_midi)}-string tuning"
            )
    clean = _normalize_studio_notes(notes, open_midi)
    if len({note["id"] for note in clean}) != len(clean):
        raise ValueError("Ambiguous note IDs")
    validate_string_intervals(clean)
    return clean


def apply_studio_edit(
    request: StudioEditRequest,
    *,
    chart_id: str | None = None,
    search_roots: list[Path] | None = None,
) -> dict[str, Any]:
    """Execute one collaborative musician edit and return sanitized chart + diff summary."""
    open_midi = list(request.open_midi)
    if len(open_midi) not in (4, 6):
        raise ValueError("Expected four or six strings")
    if request.target_string is not None and request.target_string >= len(open_midi):
        raise ValueError("String outside arrangement tuning")
    fret_limit = 24
    notes = _normalize_studio_notes(request.notes, open_midi, max_fret=fret_limit)
    before = [dict(n) for n in notes]
    if len({n["id"] for n in notes}) != len(notes):
        raise ValueError("Ambiguous note IDs")
    selected = _selected_indices(
        notes, request.note_ids, request.region_start, request.region_end
    )
    summary: dict[str, Any] = {
        "action": request.action,
        "selected_count": len(selected),
        "modified_count": 0,
    }

    if request.action == "remove_notes":
        kept = [n for idx, n in enumerate(notes) if idx not in selected]
        summary["modified_count"] = len(notes) - len(kept)
        notes = kept

    elif request.action == "delete_layer":
        kept = [n for n in notes if n.get("layer") != request.layer]
        summary["modified_count"] = len(notes) - len(kept)
        notes = kept

    elif request.action == "set_layer":
        for idx in selected:
            notes[idx]["layer"] = request.layer
            summary["modified_count"] += 1

    elif request.action == "shift_octave":
        delta = int(request.delta_semitones)
        for idx in selected:
            n = notes[idx]
            target_pitch = int(n["midi"]) + delta
            candidates = valid_guitar_positions(
                target_pitch, open_midi, max_fret=request.max_fret
            )
            if not candidates:
                continue
            ref_fret = (
                float(request.target_fret_center)
                if request.target_fret_center is not None
                else float(n["fret"])
            )
            best_s, best_f = min(candidates, key=lambda sf: abs(sf[1] - ref_fret))
            n["string"] = best_s
            n["fret"] = best_f
            n["midi"] = target_pitch
            summary["modified_count"] += 1

    elif request.action == "change_string_fret":
        for idx in selected:
            n = notes[idx]
            midi = int(n["midi"])
            candidates = valid_guitar_positions(
                midi, open_midi, max_fret=request.max_fret
            )
            if not candidates:
                continue
            if request.target_string is not None and request.target_fret is not None:
                if (
                    int(open_midi[request.target_string]) + int(request.target_fret)
                    == midi
                ):
                    n["string"] = int(request.target_string)
                    n["fret"] = int(request.target_fret)
                    summary["modified_count"] += 1
            else:
                cur_pair = (int(n["string"]), int(n["fret"]))
                if cur_pair in candidates and len(candidates) > 1:
                    next_pos = candidates[
                        (candidates.index(cur_pair) + 1) % len(candidates)
                    ]
                    n["string"], n["fret"] = next_pos
                    summary["modified_count"] += 1
                elif candidates:
                    n["string"], n["fret"] = candidates[0]
                    summary["modified_count"] += 1

    elif request.action == "naturalize_chords":
        scoped = (
            bool(request.note_ids)
            or request.region_start is not None
            or request.region_end is not None
        )
        if not scoped:
            selected = set(range(len(notes)))
        summary["selected_count"] = len(selected)
        summary["scope"] = "selection" if scoped else "arrangement"
        original = notes
        protected = {n["id"]: n for i, n in enumerate(notes) if i not in selected}
        voicing_input = [
            dict(n, _studio_locked=True) if i not in selected else dict(n)
            for i, n in enumerate(notes)
        ]
        notes, rep = natural_guitar_notes(
            voicing_input if selected else [],
            tuple(open_midi),
            allow_cluster_simplification=request.allow_cluster_simplification,
        )
        if not selected:
            notes = original
        for note in notes:
            note.pop("_studio_locked", None)
        summary["modified_count"] = len(rep["edits"]) + len(rep["simplified_clusters"])
        summary["idiomatic_revoiced"] = rep["idiomatic_revoiced"]
        summary["simplified_clusters"] = len(rep["simplified_clusters"])
        summary["pending_cluster_reviews"] = len(rep.get("pending_cluster_reviews", []))

    elif request.action == "repeat_voicing":
        if not chart_id or not search_roots or not request.source_sha256:
            raise ValueError("Open a saved chart to compare repeat voicings.")
        chart = load_studio_chart(
            chart_id, search_roots, arrangement_id=request.arrangement_id
        )
        if chart["source_sha256"] != request.source_sha256:
            raise ValueError("Source chart changed. Open the original version.")
        if chart["open_midi"] != open_midi:
            raise ValueError("Tuning changed. Open the original version.")
        if request.notes != notes:
            raise ValueError("Repeat preview requires normalized Studio notes.")
        summary.update(repeat_voicing(request, notes, selected, chart["sections"]))
        if not request.repeat_ids:
            return {"notes": notes, "summary": summary}

    elif request.action == "propagate_fret_anchor":
        if (
            not request.note_ids
            and request.region_start is not None
            and request.region_end is not None
        ):
            src_start, src_end = sorted(
                (float(request.region_start), float(request.region_end))
            )
        elif selected:
            sel_times = [float(notes[i]["t"]) for i in selected]
            src_start = min(sel_times)
            src_end = max(sel_times) + 0.15
        else:
            src_start, src_end = 0.0, 0.0

        if src_end > src_start and notes:
            sel_frets = [
                int(notes[i]["fret"]) for i in selected if int(notes[i]["fret"]) > 0
            ]
            center = (
                float(request.target_fret_center)
                if request.target_fret_center is not None
                else (float(np.median(sel_frets)) if sel_frets else 7.0)
            )
            windows = _find_similar_windows(
                notes,
                src_start,
                src_end,
                open_midi,
                similarity_threshold=request.similarity_threshold,
            )
            updated_total = 0
            for win_a, win_b, _sim in windows:
                w_idxs = [
                    i for i, n in enumerate(notes) if win_a <= float(n["t"]) < win_b
                ]
                if not w_idxs:
                    continue
                sub_notes = [dict(notes[i]) for i in w_idxs]
                decoded = viterbi_decode_fretboard(
                    sub_notes,
                    open_midi=open_midi,
                    max_fret=request.max_fret,
                    preferred_fret_center=center,
                )
                by_id = {note.get("id"): note for note in decoded}
                if len(decoded) != len(w_idxs) or set(by_id) != {
                    notes[i]["id"] for i in w_idxs
                }:
                    raise ValueError("Cannot identify revoiced notes")
                for orig_idx in w_idxs:
                    new_n = by_id[notes[orig_idx]["id"]]
                    old_sf = (
                        int(notes[orig_idx]["string"]),
                        int(notes[orig_idx]["fret"]),
                    )
                    new_sf = (int(new_n["string"]), int(new_n["fret"]))
                    notes[orig_idx]["string"] = new_sf[0]
                    notes[orig_idx]["fret"] = new_sf[1]
                    if new_sf != old_sf:
                        updated_total += 1
            summary["target_fret_center"] = round(center, 2)
            summary["propagated_windows"] = [
                {"start": a, "end": b, "similarity": sim} for a, b, sim in windows
            ]
            summary["modified_count"] = updated_total

    elif request.action == "propagate_loop_template":
        if (
            not request.note_ids
            and request.region_start is not None
            and request.region_end is not None
        ):
            src_start, src_end = sorted(
                (float(request.region_start), float(request.region_end))
            )
        elif selected:
            sel_times = [float(notes[i]["t"]) for i in selected]
            src_start = min(sel_times)
            src_end = max(sel_times) + 0.15
        else:
            src_start, src_end = 0.0, 0.0

        if src_end > src_start and notes:
            src_notes = [n for n in notes if src_start <= float(n["t"]) < src_end]
            pitch_ceiling = (
                int(np.percentile([int(n["midi"]) for n in src_notes], 85)) + 2
                if src_notes
                else 64
            )
            windows = _find_similar_windows(
                notes,
                src_start,
                src_end,
                open_midi,
                similarity_threshold=request.similarity_threshold,
            )
            loop_count = 0
            for win_a, win_b, _sim in windows:
                w_idxs = [
                    i for i, n in enumerate(notes) if win_a <= float(n["t"]) < win_b
                ]
                for i in w_idxs:
                    midi = int(notes[i]["midi"])
                    is_source = src_start <= float(notes[i]["t"]) < src_end
                    if is_source or midi <= pitch_ceiling:
                        notes[i]["layer"] = "loop_accompaniment"
                        loop_count += 1
            summary["pitch_ceiling_midi"] = pitch_ceiling
            summary["matched_loop_windows"] = [
                {"start": a, "end": b, "similarity": sim} for a, b, sim in windows
            ]
            summary["loop_note_count"] = sum(
                1 for n in notes if n.get("layer") == "loop_accompaniment"
            )
            summary["lead_note_count"] = sum(
                1 for n in notes if n.get("layer") != "loop_accompaniment"
            )
            summary["modified_count"] = loop_count

    elif request.action == "build_loop_intro":
        if notes:
            first_lead = next(
                (
                    float(n["t"])
                    for n in notes
                    if n.get("layer") == "lead_foreground" and int(n["midi"]) >= 60
                ),
                min(float(n["t"]) for n in notes) + 16.0,
            )
            cutoff = (
                float(request.region_end)
                if request.region_end is not None and request.region_end > 1.0
                else max(8.0, first_lead)
            )
            mid = cutoff * 0.5
            mod_cnt = 0
            for n in notes:
                t_n = float(n["t"])
                if t_n < cutoff:
                    new_layer = (
                        "loop_build_rhythm"
                        if (t_n < mid or int(n["midi"]) > 55)
                        else "loop_build_bass"
                    )
                    if n.get("layer") != new_layer:
                        n["layer"] = new_layer
                        mod_cnt += 1
            summary["modified_count"] = mod_cnt
            summary["loop_build_cutoff_sec"] = round(cutoff, 2)

    previous = {note["id"]: note for note in before}
    try:
        for note in notes:
            old = previous.get(note.get("id"))
            if not old:
                continue
            if (
                request.action in {"propagate_fret_anchor", "repeat_voicing"}
                and int(open_midi[note["string"]]) + note["fret"] != old["midi"]
            ):
                raise ValueError("Propagation changed pitch")
            if old.get("slide_to_fret") is not None:
                target = old["slide_to_fret"] + note["fret"] - old["fret"]
                if not 0 <= target <= fret_limit:
                    raise ValueError("Slide destination outside fretboard")
                note["slide_to_fret"] = target
        clean_notes = _validated_export_notes(notes, open_midi)
    except ValueError as exc:
        summary.update(modified_count=0, blocked_reason=str(exc))
        clean_notes = before
    if request.action == "naturalize_chords":
        after = {n["id"]: n for n in clean_notes}
        conflict = len(after) != len(clean_notes) or any(
            after.get(key) != value for key, value in protected.items()
        )
        if not request.allow_cluster_simplification:
            conflict |= len(original) != len(clean_notes) or any(
                n["id"] not in after
                or any(
                    n.get(field) != after[n["id"]].get(field)
                    for field in (
                        "t",
                        "d",
                        "midi",
                        "layer",
                        "techniques",
                        "bend_points",
                        "bend_value",
                        "slide_to_fret",
                    )
                )
                for n in original
            )
        if conflict or not selected:
            clean_notes = original
            summary.update(
                modified_count=0, idiomatic_revoiced=0, simplified_clusters=0
            )
            summary["blocked_reason"] = (
                "No notes matched the selection."
                if not selected
                else "Revoicing would change a protected note or its timing."
            )
    anchors = generate_fret_hand_anchors(clean_notes)
    chord_templates, shapes = detect_chord_shapes(clean_notes, open_midi=open_midi)

    return {
        "notes": clean_notes,
        "anchors": anchors,
        "chord_templates": chord_templates,
        "shapes": shapes,
        "summary": summary,
    }


def _serialize_arrangement_notes(
    notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...],
) -> list[dict[str, Any]]:
    rows = serialize_feedback_arrangement_notes(notes, open_midi, include_layer=True)
    for row, note in zip(rows, notes, strict=True):
        if (row["t"], row["string"], row["fret"]) != (
            note["t"],
            note["string"],
            note["fret"],
        ):
            raise ValueError("Cannot identify serialized event")
        row["id"] = note["id"]
    return rows


def export_studio_feedpak(
    chart_id: str,
    request: StudioExportRequest,
    search_roots: list[Path],
    *,
    export_dir: Path | None = None,
    feedback_library_dir: Path | None = DEFAULT_FEEDBACK_LIBRARY,
) -> dict[str, Any]:
    """Build, schema-validate, and atomically export an edited .feedpak archive."""
    src_pak = resolve_chart_path(chart_id, search_roots)
    out_dir = (export_dir or (REPO_ROOT / "output")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with src_pak.open("rb") as stream, zipfile.ZipFile(stream) as src_zf:
        stream.seek(0)
        source_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if request.source_sha256 and request.source_sha256 != source_digest:
            raise ValueError("Source chart changed. Reload before exporting.")
        if (
            request.event_parents or request.pulse_choice
        ) and not request.source_sha256:
            raise ValueError(
                "Event parents and pulse choices require the source digest"
            )
        orig_manifest = (
            yaml.safe_load(src_zf.read("manifest.yaml").decode("utf-8")) or {}
        )
        descriptors = orig_manifest.get("arrangements") or []
        clock = recording_clock(src_zf, orig_manifest)
        original_files = {
            part["file"]
            for part in descriptors
            if isinstance(part, dict) and part.get("file")
        }
        preserved_arr_payloads = {name: src_zf.read(name) for name in original_files}
        sidecars = {
            orig_manifest.get(key)
            for key in (
                "cover",
                "preview",
                "song_timeline",
                "keys",
                "lyrics",
                "vocal_pitch",
                "drum_tab",
            )
        }
        sidecars.update(stem.get("file") for stem in orig_manifest.get("stems", []))
        sidecars.update(
            part.get(key) for part in descriptors for key in ("notation", "drum_tab")
        )
        stem_blobs = {name: src_zf.read(name) for name in sidecars if name}

    target_arr_id = str(request.arrangement_id or "lead").strip() or "lead"
    orig_arrs = [
        dict(a)
        for a in (orig_manifest.get("arrangements") or [])
        if isinstance(a, dict)
    ]
    matched_orig_arr = next(
        (a for a in orig_arrs if str(a.get("id")) == target_arr_id), None
    )
    if (
        not matched_orig_arr
        or not matched_orig_arr.get("file")
        or matched_orig_arr.get("type", "lead")
        not in {"lead", "rhythm", "bass", "guitar"}
    ):
        raise ValueError("Unsupported or missing arrangement")
    raw_orig_type = str(matched_orig_arr.get("type") or "")
    target_arr_type = (
        raw_orig_type
        if raw_orig_type in {"lead", "rhythm", "bass", "guitar"}
        else ("rhythm" if target_arr_id in ("rhythm", "bass") else "lead")
    )
    target_arr_file = str(
        (matched_orig_arr or {}).get("file") or f"arrangements/{target_arr_id}.json"
    )
    original_payload = json.loads(preserved_arr_payloads[target_arr_file])
    _, original_capo, original_open = _source_tuning(original_payload, matched_orig_arr)
    original_wire = flatten_chord_notes(original_payload)
    original_notes = _normalize_studio_notes(original_wire, original_open)
    prior = revision(
        clock,
        target_arr_id,
        str(matched_orig_arr.get("type") or "lead"),
        original_open,
        original_capo,
        original_payload.get("sections") or [],
        original_notes,
        original_wire,
        saved=original_payload.get("studioLineage"),
    )
    expected_strings = len(original_open)
    base_open = base_open_midi(expected_strings)
    open_midi = (
        list(request.open_midi)
        if len(request.open_midi) == expected_strings
        else list(base_open)
    )
    tuning_offsets = [
        pitch - base - request.capo
        for pitch, base in zip(open_midi, base_open, strict=True)
    ]
    submitted = [
        note if note.get("id") else dict(note, id=f"new-{prior['revision_id']}-{index}")
        for index, note in enumerate(request.notes)
    ]
    clean_notes = _validated_export_notes(submitted, open_midi)

    title = str(request.title or orig_manifest.get("title") or src_pak.stem)
    artist = str(request.artist or orig_manifest.get("artist") or "Unknown Artist")
    duration = float(orig_manifest.get("duration") or 0.0)
    if duration <= 0.0 and clean_notes:
        duration = round(max(n["t"] + n["d"] for n in clean_notes) + 2.0, 2)

    beats = list(request.beats or original_payload.get("beats") or [])
    if not beats and duration > 0.0:
        beats = build_beat_grid([], bpm=120.0, duration=duration, beats_per_measure=4)

    lead_notes = (
        [n for n in clean_notes if n.get("layer") != "loop_accompaniment"]
        if request.include_loop_arrangement
        else clean_notes
    )
    loop_notes = [
        n
        for n in clean_notes
        if n.get("layer")
        in ("loop_accompaniment", "loop_build_rhythm", "loop_build_bass")
    ]
    if not lead_notes:
        lead_notes = clean_notes

    lead_templates, lead_shapes = detect_chord_shapes(lead_notes, open_midi=open_midi)
    lead_sections = list(
        original_payload.get("sections") or []
    ) or segment_song_sections(
        lead_notes, beats=beats, duration=duration, open_midi=open_midi
    )
    lead_levels = generate_dynamic_difficulty_levels(
        lead_notes, beats=beats, open_midi=open_midi
    )
    lead_anchors = generate_fret_hand_anchors(lead_notes)
    lead_payload: dict[str, Any] = {
        "name": request.arrangement_name,
        "tuning": tuning_offsets,
        "capo": int(request.capo),
        "notes": _serialize_arrangement_notes(lead_notes, open_midi),
        "beats": beats,
        "anchors": lead_anchors,
        "sections": lead_sections,
        "levels": lead_levels,
        "chord_templates": lead_templates,
        "shapes": lead_shapes,
    }
    original_by_id = {
        n["id"]: (n, row) for n, row in zip(original_notes, original_wire, strict=True)
    }
    if open_midi == original_open:
        for i, (note, row) in enumerate(
            zip(lead_notes, lead_payload["notes"], strict=True)
        ):
            source = original_by_id.get(note["id"])
            if source and source[0] == note:
                raw = source[1]
                if (
                    note_time(raw) == row["t"]
                    and note_dur(raw) == row["sus"]
                    and raw.get("noteName") == row["noteName"]
                ):
                    lead_payload["notes"][i] = dict(raw, id=note["id"])
                else:
                    for field in ("source", "uncertainty", "sourceMidi", "sourcePart"):
                        if field in raw:
                            row[field] = raw[field]
    export_pulse(
        request.pulse_choice, beats, original_payload, orig_manifest, lead_payload
    )
    meter = _meter_map(beats, orig_manifest, matched_orig_arr, stem_blobs.__getitem__)
    if "studioPulse" in lead_payload and meter:
        lead_payload["studioPulse"] = {
            **lead_payload["studioPulse"],
            "time_signature_events": meter["time_signature_events"],
        }
    if "tones" in original_payload:
        lead_payload["tones"] = original_payload["tones"]

    edited_entry: dict[str, Any] = {
        "id": target_arr_id,
        "name": request.arrangement_name,
        "type": target_arr_type,
        "file": target_arr_file,
        "tuning": tuning_offsets,
        "capo": int(request.capo),
    }
    if matched_orig_arr and matched_orig_arr.get("notation"):
        from src.formatting.feedpak_notation import build_feedback_notation_payload

        member = matched_orig_arr["notation"]
        edited_entry["notation"] = member
        staff = build_feedback_notation_payload(
            lead_notes,
            beats,
            open_midi,
            instrument="bass" if expected_strings == 4 else "guitar",
            clef="F4" if expected_strings == 4 else "G2",
            label=request.arrangement_name,
            capo=int(request.capo),
            tuning_offsets=tuning_offsets,
            time_signatures=meter.get("time_signature_events"),
        )
        stem_blobs[member] = json.dumps(staff).encode()
    if matched_orig_arr is not None and "tones" in matched_orig_arr:
        edited_entry["tones"] = matched_orig_arr["tones"]
    arrangements_manifest: list[dict[str, Any]] = [edited_entry]
    approved = {target_arr_id: lead_payload}
    extra_arrangements: dict[str, dict[str, Any]] = {}
    used_ids: set[str] = {target_arr_id.casefold()}
    used_names: set[str] = {request.arrangement_name.casefold()}
    used_files: set[str] = {target_arr_file}

    if request.include_loop_arrangement and loop_notes:
        loop_file = "arrangements/rhythm.json"
        loop_id = "rhythm"
        loop_name = "Looper Chords (Studio)"
        reserved_ids = used_ids | {str(a.get("id")).casefold() for a in orig_arrs}
        reserved_names = used_names | {str(a.get("name")).casefold() for a in orig_arrs}
        reserved_files = {
            name.casefold() for name in (*used_files, *preserved_arr_payloads)
        }
        index = 0
        while (
            loop_id in reserved_ids
            or loop_file in reserved_files
            or loop_name.casefold() in reserved_names
        ):
            index += 1
            loop_id = f"studio_loop_{index}"
            loop_file = f"arrangements/{loop_id}.json"
            loop_name = f"Looper Chords (Studio {index})"
        if (
            loop_id.casefold() not in used_ids
            and loop_name.casefold() not in used_names
            and loop_file not in used_files
        ):
            loop_templates, loop_shapes = detect_chord_shapes(
                loop_notes, open_midi=open_midi
            )
            loop_sections = segment_song_sections(
                loop_notes, beats=beats, duration=duration, open_midi=open_midi
            )
            extra_arrangements[loop_file] = {
                "name": loop_name,
                "tuning": tuning_offsets,
                "capo": int(request.capo),
                "notes": _serialize_arrangement_notes(loop_notes, open_midi),
                "beats": beats,
                "anchors": generate_fret_hand_anchors(loop_notes),
                "sections": loop_sections,
                "levels": generate_dynamic_difficulty_levels(
                    loop_notes, beats=beats, open_midi=open_midi
                ),
                "chord_templates": loop_templates,
                "shapes": loop_shapes,
            }
            arrangements_manifest.append(
                {
                    "id": loop_id,
                    "name": loop_name,
                    "type": "rhythm",
                    "file": loop_file,
                    "tuning": tuning_offsets,
                    "capo": int(request.capo),
                }
            )
            approved[loop_id] = extra_arrangements[loop_file]
            used_ids.add(loop_id.casefold())
            used_names.add(loop_name.casefold())
            used_files.add(loop_file)

    for orig_entry in orig_arrs:
        orig_id = str(orig_entry.get("id") or "").strip()
        orig_name = str(orig_entry.get("name") or "").strip()
        orig_file = str(orig_entry.get("file") or "").strip()
        if orig_entry is matched_orig_arr:
            continue
        if not orig_file and orig_entry.get("drum_tab"):
            arrangements_manifest.append(orig_entry)
            continue
        if (
            not orig_id
            or not orig_name
            or not orig_file
            or orig_id.casefold() in used_ids
            or orig_file in used_files
            or orig_file not in preserved_arr_payloads
        ):
            raise ValueError("Cannot preserve original arrangement identity")
        stem_blobs[orig_file] = preserved_arr_payloads[orig_file]
        arrangements_manifest.append(orig_entry)
        used_ids.add(orig_id.casefold())
        used_names.add(orig_name.casefold())
        used_files.add(orig_file)

    if request.event_parents.keys() - {n["id"] for n in clean_notes}:
        raise ValueError("Missing child event")
    for part_id, payload in approved.items():
        descriptor = next(a for a in arrangements_manifest if a["id"] == part_id)
        published = flatten_chord_notes(payload)
        local = _normalize_studio_notes(published, open_midi)
        links = {
            n["id"]: request.event_parents[n["id"]]
            for n in local
            if n["id"] in request.event_parents
        }
        if part_id != target_arr_id:
            for n in local:
                if n["id"] in prior["events"]:
                    links.setdefault(n["id"], [n["id"]])
        payload["studioLineage"] = revision(
            clock,
            part_id,
            str(descriptor.get("type") or "lead"),
            open_midi,
            request.capo,
            payload["sections"],
            local,
            published,
            prior=prior,
            parent_artifact=source_digest,
            parents=links,
        )

    new_manifest = dict(orig_manifest)
    new_manifest["title"] = title
    new_manifest["artist"] = artist
    new_manifest["duration"] = round(duration, 2)
    new_manifest["arrangements"] = arrangements_manifest
    if "format_version" not in new_manifest:
        new_manifest["feedpak_version"] = str(
            orig_manifest.get("feedpak_version") or "1.2.0"
        )

    raw_stem = request.output_stem or f"{artist} - {title} (Studio)"
    safe_name = re.sub(r'[<>:"/\\|?*]+', "_", raw_stem).strip(" .") or "studio-chart"
    dest_path = Path(safe_join(str(out_dir), f"{safe_name}.feedpak"))
    tab_exports = export_studio_tab_formats(
        request.model_copy(
            update={
                "notes": flatten_chord_notes(lead_payload),
                "title": title,
                "artist": artist,
                "beats": beats,
                "open_midi": open_midi,
            }
        ),
        meter_map=meter,
    )

    dest_path = write_validated_feedpak(
        dest_path,
        new_manifest,
        {target_arr_file: lead_payload, **extra_arrangements},
        stem_blobs=stem_blobs,
        chord_display=True,
        keep_revisions=True,
    )

    sync_error: str | None = None
    synced_path: str | None = None
    if (
        request.sync_feedback
        and feedback_library_dir is not None
        and feedback_library_dir.is_dir()
    ):
        lib_dest = Path(safe_join(str(feedback_library_dir), dest_path.name))
        try:
            publish_feedpak(dest_path, lib_dest)
            synced_path = str(lib_dest)
        except FileExistsError:
            sync_error = "Library name already in use. Choose a different output name."
        except OSError:
            sync_error = "Library sync failed. Check destination access and free space."
    elif request.sync_feedback:
        sync_error = "FeedBack library is unavailable for this session."

    return {
        "chart_id": _chart_id_for_path(dest_path),
        "filename": dest_path.name,
        "output_path": str(dest_path),
        "synced_feedback_path": synced_path,
        "sync_error": sync_error,
        "validated": True,
        "note_count": len(lead_notes),
        "loop_note_count": len(loop_notes) if request.include_loop_arrangement else 0,
        "beat_count": len(beats),
        "anchor_count": len(lead_anchors),
        "section_count": len(lead_sections),
        "dd_level_count": len(lead_levels),
        "musicxml": tab_exports["musicxml"],
        "musicxml_report": tab_exports["musicxml_report"],
        "revision_ids": {
            key: part["studioLineage"]["revision_id"] for key, part in approved.items()
        },
        "identity_losses": {
            key: part["studioLineage"]["losses"] for key, part in approved.items()
        },
        "bytes": dest_path.stat().st_size,
    }


def export_studio_tab_formats(
    request: StudioExportRequest,
    *,
    meter_map: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export an edited studio chart to Guitar Tab MusicXML."""
    open_midi = (
        list(request.open_midi)
        if len(request.open_midi) in (4, 6)
        else list(STANDARD_OPEN_MIDI)
    )
    clean_notes = _validated_export_notes(request.notes, open_midi)
    title = str(request.title or "Studio Chart")
    artist = str(request.artist or "Unknown Artist")
    musicxml = export_musicxml(
        clean_notes,
        request.beats,
        meter_map=meter_map,
        title=title,
        artist=artist,
        open_midi=open_midi,
    )
    report = inspect_musicxml(musicxml, clean_notes, open_midi)
    report["interchange"]["parts"][0]["name"] = request.arrangement_name
    return {
        "musicxml": musicxml,
        "musicxml_report": report,
        "import_helper": import_and_align_external_tab.__name__,
    }
