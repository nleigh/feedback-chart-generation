"""Join blind rhythm findings to a specific chart for manual follow-up."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import yaml

from src.audio.rhythm_listening_packet import (
    LISTENING_FINDINGS,
    rhythm_packet_id,
    select_listening_cases,
)
from src.ml.tab_note_utils import note_dur, note_fret, note_string, note_time
from src.models.chord_events import flatten_chord_notes
from src.packaging.validation import validate_package


def _follow_up(kind: str, finding: str | None) -> str | None:
    if kind == "off_chart_peak" and finding in {
        "Muted strum",
        "Pitched attack",
        "Both",
    }:
        return "inspect_uncharted_attack"
    if kind == "chart_attack" and finding in {"No distinct attack", "Percussion only"}:
        return "inspect_charted_attack"
    if kind == "chart_attack" and finding in {"Muted strum", "Both"}:
        return "inspect_articulation"
    return None


def compile_rhythm_listening_receipt(
    report: dict, submission: dict, chart_path: Path, *, reviewer: str
) -> dict:
    """Bind listener findings to a FeedPak without changing it or completing QA."""
    if not reviewer.strip():
        raise ValueError("A reviewer name or identifier is required")
    source = report["candidate_source"]
    if source["kind"] != "feedpak":
        raise ValueError("This receipt requires a local FeedPak listening packet")
    version = report.get("packet_version", 1)
    if version not in {1, 2}:
        raise ValueError("Unsupported listening packet version")
    inputs, cases = report["input_sha256"], report["cases"]
    packet_id = rhythm_packet_id(inputs, cases, source if version == 2 else None)
    if packet_id != report["packet_id"] or packet_id != submission["packet_id"]:
        raise ValueError(
            "The report and findings must belong to the same listening packet"
        )
    selected = select_listening_cases(cases)
    ids = [f"R{i + 1:02d}" for i in range(len(selected))]
    findings = submission["findings"]
    if not ids or not isinstance(findings, dict) or set(findings) != set(ids):
        raise ValueError("Findings must include the packet's case IDs exactly once")
    if report["listening_cases"] != selected or any(
        row.get("review_id") != case_id
        for case_id, row in zip(ids, selected, strict=True)
    ):
        raise ValueError("Listening case assignments differ from the packet")
    if any(
        label is not None and label not in LISTENING_FINDINGS
        for label in findings.values()
    ):
        raise ValueError("Findings contain an unknown listening response")

    chart_hashes = [
        digest
        for path, digest in inputs.items()
        if Path(path).suffix.lower() == ".feedpak"
    ]
    with chart_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if chart_hashes != [digest]:
            raise ValueError("The FeedPak bytes do not match the reviewed chart")
        with ZipFile(stream) as archive:
            validate_package(archive)
            manifest = yaml.safe_load(archive.read("manifest.yaml"))
            entry = next(
                (
                    item
                    for item in manifest["arrangements"]
                    if item["id"] == source["arrangement"]
                ),
                None,
            )
            if entry is None:
                raise ValueError("The reviewed arrangement is absent from the FeedPak")
            arrangement = json.loads(archive.read(entry["file"]))
            notes = flatten_chord_notes(arrangement)

    rows = []
    for case in sorted(selected, key=lambda row: row["t"]):
        time = case["t"]
        if not math.isfinite(time) or not 0 <= time < float(manifest["duration"]):
            raise ValueError("A listening case is outside the chart timeline")
        case_id = case["review_id"]
        finding = findings[case_id]
        section = max(
            (item for item in arrangement.get("sections", []) if item["time"] <= time),
            key=lambda item: item["time"],
            default=None,
        )
        context = []
        for note in notes:
            onset, sustain = note_time(note), note_dur(note)
            if abs(onset - time) <= 0.07 or onset < time < onset + sustain:
                context.append(
                    dict(
                        t=onset,
                        sustain=sustain,
                        string=note_string(note),
                        fret=note_fret(note),
                        layer=note.get("layer"),
                        techniques=note.get("techniques", []),
                    )
                )
        rows.append(
            dict(
                id=case_id,
                t=time,
                kind=case["kind"],
                screen_status=case["status"],
                finding=finding,
                follow_up=_follow_up(case["kind"], finding),
                section=section,
                chart_notes=context,
            )
        )
    answered = sum(label is not None for label in findings.values())
    return dict(
        reviewer=reviewer.strip(),
        packet_id=packet_id,
        feedpak_sha256=digest,
        arrangement=source["arrangement"],
        reviewed_cases=answered,
        total_cases=len(rows),
        abstentions=sum(label == "Unclear" for label in findings.values()),
        follow_up_cases=sum(row["follow_up"] is not None for row in rows),
        listening_complete=answered == len(rows),
        qa_completed=False,
        cases=rows,
    )
