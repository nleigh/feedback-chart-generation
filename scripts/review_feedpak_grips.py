"""Audit sustained grips and optionally export a separate exact-pitch preview."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Literal
from zipfile import ZipFile

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml.chord_playability import (
    preserve_existing_arrangement_beats,
    revoice_loop_grips,
    revoice_natural_guitar_chords,
)
from src.ml.tab_note_utils import (
    STANDARD_OPEN_MIDI,
    note_fret,
    note_string,
    write_validated_feedpak,
)
from src.models.chord_events import flatten_chord_notes


def _identity(arrangement: dict, opened: tuple[int, ...]) -> Counter[str]:
    return Counter(
        json.dumps(
            {
                k: v
                for k, v in n.items()
                if k not in {"s", "f", "string", "fret", "t", "time"}
            }
            | {
                "time": n.get("time", n.get("t", 0)),
                "coordinate_midi": opened[note_string(n)] + note_fret(n),
            },
            sort_keys=True,
        )
        for n in flatten_chord_notes(arrangement)
    )


def review(
    source: Path,
    destination: Path | None = None,
    *,
    scope: Literal["loop", "guitar", "natural"] = "loop",
    allow_cluster_simplification: bool = False,
    preserve_beats_from: Path | None = None,
) -> dict:
    """Retain all note metadata/audio and refuse to replace the reviewed source."""
    if destination is not None and (
        source.resolve() == destination.resolve() or destination.exists()
    ):
        raise ValueError(
            "Choose a new preview output; existing artifacts are preserved"
        )
    live_arrangements: dict[str, dict] = {}
    live_timeline_beats: list[dict] | None = None
    if preserve_beats_from is not None and preserve_beats_from.is_file():
        with ZipFile(preserve_beats_from) as live_zip:
            live_manifest = yaml.safe_load(live_zip.read("manifest.yaml"))
            live_arrangements = {
                e["file"]: json.loads(live_zip.read(e["file"]))
                for e in live_manifest.get("arrangements", [])
                if e.get("file") and e["file"] in live_zip.namelist()
            }
            tl_name = live_manifest.get("song_timeline")
            if isinstance(tl_name, str) and tl_name in live_zip.namelist():
                tl_doc = json.loads(live_zip.read(tl_name))
                if isinstance(tl_doc.get("beats"), list):
                    live_timeline_beats = tl_doc["beats"]
    with ZipFile(source) as archive:
        manifest = yaml.safe_load(archive.read("manifest.yaml"))
        arrangements = {
            e["file"]: json.loads(archive.read(e["file"]))
            for e in manifest["arrangements"]
            if e.get("file")
        }
        blobs = {
            n: archive.read(n)
            for n in archive.namelist()
            if n not in {"manifest.yaml", *arrangements} and not n.endswith("/")
        }
    reports = {}
    for entry in manifest["arrangements"]:
        if entry.get("type") not in {"lead", "rhythm"} or entry["id"] == "bass":
            continue
        name = entry["file"]
        before = arrangements[name]
        if scope == "natural":
            after, report = revoice_natural_guitar_chords(
                before,
                allow_cluster_simplification=allow_cluster_simplification,
            )
        else:
            after, report = revoice_loop_grips(before, scope=scope)
        if name in live_arrangements:
            after = preserve_existing_arrangement_beats(after, live_arrangements[name])
        opened = tuple(
            base + int(offset) + int(before.get("capo", 0))
            for base, offset in zip(
                STANDARD_OPEN_MIDI, before.get("tuning", [0] * 6), strict=True
            )
        )
        if scope != "natural" or not allow_cluster_simplification:
            if _identity(before, opened) != _identity(after, opened):
                raise ValueError("Grip changes altered note identity")
            for old, new in zip(
                before.get("levels", []), after.get("levels", []), strict=True
            ):
                if _identity(old, opened) != _identity(new, opened):
                    raise ValueError("Grip changes altered difficulty note identity")
        arrangements[name] = after
        reports[name] = report
    if (
        live_timeline_beats is not None
        and isinstance(manifest.get("song_timeline"), str)
        and manifest["song_timeline"] in blobs
    ):
        tl_payload = json.loads(blobs[manifest["song_timeline"]].decode("utf-8"))
        tl_payload["beats"] = live_timeline_beats
        blobs[manifest["song_timeline"]] = json.dumps(
            tl_payload, separators=(",", ":")
        ).encode("utf-8")
    result = dict(
        source=str(source.resolve()),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        arrangements=reports,
        allow_cluster_simplification=allow_cluster_simplification,
        qa_completed=False,
        scope=(
            "Natural guitar chord and cluster simplification preview, not audio or player qualification"
            if scope == "natural" and allow_cluster_simplification
            else "Exact-pitch natural guitar chord preview (cluster reductions sent to review)"
            if scope == "natural"
            else "Structural exact-pitch preview, not audio or player qualification"
        ),
    )
    if destination is not None:
        manifest["title"] += (
            " - Natural Chord Preview"
            if scope == "natural"
            else " - Exact Guitar Grip Preview"
            if scope == "guitar"
            else " - Compact Grip Preview"
        )
        write_validated_feedpak(destination, manifest, arrangements, stem_blobs=blobs)
        with ZipFile(destination) as archive:
            if any(archive.read(n) != data for n, data in blobs.items()):
                raise ValueError("Audio or companion assets changed")
        result.update(
            output=str(destination.resolve()),
            output_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
            package_validation="passed",
            audio_unchanged=True,
        )
    return result


def main() -> None:
    """Write detailed review evidence without enabling automatic model promotion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--scope", choices=("loop", "guitar", "natural"), default="loop"
    )
    parser.add_argument(
        "--simplify-impossible-clusters",
        action="store_true",
        help="Allow pitch-changing reductions on physically impossible >=3-note clusters.",
    )
    parser.add_argument(
        "--preserve-beats-from",
        type=Path,
        default=None,
        help="Optional live FeedBack .feedpak whose customized beats array should be retained.",
    )
    args = parser.parse_args()
    if args.report.exists() or args.report.resolve() in {
        args.source.resolve(),
        args.output.resolve() if args.output else None,
    }:
        raise ValueError("Choose a new report path")
    result = review(
        args.source,
        args.output,
        scope=args.scope,
        allow_cluster_simplification=args.simplify_impossible_clusters,
        preserve_beats_from=args.preserve_beats_from,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                name: {
                    "changed_notes": len(r["edits"]),
                    "flagged_before": r["before"]["flagged_attacks"],
                    "flagged_after": r["after"]["flagged_attacks"],
                }
                for name, r in result["arrangements"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
