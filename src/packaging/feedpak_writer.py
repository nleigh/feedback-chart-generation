"""FeedBack arrangement wire serializer, alias-free YAML dumper, and atomic .feedpak writer."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any
import zipfile

import yaml

from src.formatting.chart_serializer import midi_to_note_name
from src.models.chart import CanonicalNote
from src.models.note_events import finalize_arrangement_notes
from src.models.technique_flags import TECHNIQUE_FLAGS
from src.models.tuning import STANDARD_OPEN_MIDI
from src.packaging.validation import validate_package


class _NoAliasSafeDumper(yaml.SafeDumper):
    """YAML SafeDumper that never emits anchor/alias references for shared objects."""

    def ignore_aliases(self, data: Any) -> bool:
        return True


def dump_feedpak_yaml(data: dict[str, Any]) -> str:
    """Serialize a FeedPak manifest dictionary to alias-free UTF-8 YAML."""
    return yaml.dump(
        data,
        Dumper=_NoAliasSafeDumper,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True,
    )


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
        manifest_yaml = dump_feedpak_yaml(manifest).encode("utf-8")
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
