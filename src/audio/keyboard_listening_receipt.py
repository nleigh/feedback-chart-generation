"""Bind keyboard listening findings to the guides and original chart attacks."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import yaml

from src.audio.keyboard_listening_packet import (
    KEYBOARD_ARRANGEMENTS,
    KEYBOARD_FINDINGS,
    keyboard_packet_id,
)
from src.ml.tab_note_utils import note_time
from src.models.chord_events import flatten_chord_notes
from src.packaging.validation import MAX_DOCUMENT_BYTES, validate_package


def _verify_clips(archive: ZipFile, case: dict) -> None:
    labels = {"Recording", "Isolated keys", "Guide A", "Guide B"}
    clips = case["clips"]
    hashes = case["clip_sha256"]
    if (
        set(clips) != labels
        or len(set(clips.values())) != 4
        or set(clips.values()) != set(hashes)
    ):
        raise ValueError("Listening case must identify its four distinct audio clips")
    for name, digest in hashes.items():
        if (
            archive.getinfo(name).file_size > MAX_DOCUMENT_BYTES
            or archive.namelist().count(name) != 1
        ):
            raise ValueError("Invalid listening-packet clip size or membership")
        with archive.open(name) as stream:
            if hashlib.sha256(stream.read()).hexdigest() != digest:
                raise ValueError(f"Listening clip bytes changed: {name}")


def compile_keyboard_listening_receipt(
    packet_path: Path, submission: dict, chart_path: Path, *, reviewer: str
) -> dict:
    """Reveal guide votes against the exact packet and chart, leaving QA pending."""
    if not reviewer.strip():
        raise ValueError("A reviewer name or identifier is required")
    with ZipFile(packet_path) as packet:
        if (
            packet.getinfo("report.json").file_size > MAX_DOCUMENT_BYTES
            or packet.namelist().count("report.json") != 1
        ):
            raise ValueError("Invalid listening packet report size or membership")
        report = json.loads(packet.read("report.json"))
        packet_id = keyboard_packet_id(report)
        if packet_id != report["packet_id"] or packet_id != submission["packet_id"]:
            raise ValueError(
                "The findings must belong to the same keyboard listening packet"
            )
        cases = report["cases"]
        if report.get("packet_version", 1) not in {1, 2} or not 1 <= len(cases) <= 12:
            raise ValueError("Unsupported keyboard listening packet")
        ids = [f"K{i:02d}" for i in range(1, len(cases) + 1)]
        findings = submission["findings"]
        if (
            [case["id"] for case in cases] != ids
            or not isinstance(findings, dict)
            or set(findings) != set(ids)
        ):
            raise ValueError("Findings must include exactly the packet's case IDs")
        if any(
            label is not None and label not in KEYBOARD_FINDINGS
            for label in findings.values()
        ):
            raise ValueError("Findings contain an unknown keyboard listening response")
        for case in cases:
            if sorted(case["guides"]) != sorted(KEYBOARD_ARRANGEMENTS):
                raise ValueError("Invalid keyboard guide assignments")
            _verify_clips(packet, case)

    with chart_path.open("rb") as stream:
        chart_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if chart_hash != report["feedpak_sha256"]:
            raise ValueError("The FeedPak bytes do not match the reviewed chart")
        with ZipFile(stream) as archive:
            validate_package(archive)
            duration = float(yaml.safe_load(archive.read("manifest.yaml"))["duration"])
            lead, preview = (
                flatten_chord_notes(
                    json.loads(archive.read(f"arrangements/{name}.json"))
                )
                for name in KEYBOARD_ARRANGEMENTS
            )

    preview_times = {note_time(note) for note in preview}
    rows = []
    for case in cases:
        decision = case["decision"]
        start, end = decision["start"], decision["end"]
        if not decision["applied"] or not 0 <= start < end <= duration:
            raise ValueError("A keyboard case is outside the chart timeline")
        finding = findings[case["id"]]
        preferred = (
            case["guides"][KEYBOARD_FINDINGS.index(finding)]
            if finding in ("Guide A", "Guide B")
            else None
        )
        omitted: dict[float, list[int]] = defaultdict(list)
        for note in lead:
            onset = note_time(note)
            if start <= onset < end and onset not in preview_times:
                omitted[onset].append(note["expectedMidi"])
        rows.append(
            dict(
                id=case["id"],
                start=start,
                end=end,
                chord=decision["name"],
                finding=finding,
                preferred_arrangement=preferred,
                inspect_omitted_attacks=preferred == "lead" and bool(omitted),
                omitted_chart_attacks=[
                    {"time": time, "midi": sorted(notes)}
                    for time, notes in sorted(omitted.items())
                ],
            )
        )
    answered = sum(finding is not None for finding in findings.values())
    return dict(
        reviewer=reviewer.strip(),
        packet_id=packet_id,
        feedpak_sha256=chart_hash,
        reviewed_cases=answered,
        total_cases=len(rows),
        abstentions=sum(finding == "Unclear" for finding in findings.values()),
        follow_up_cases=sum(row["inspect_omitted_attacks"] for row in rows),
        listening_complete=answered == len(rows),
        qa_completed=False,
        cases=rows,
    )
