"""Verify vocal-octave listening findings and localize follow-up in the chart."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from src.audio.vocal_pitch_listening import (
    VOCAL_OCTAVE_FINDINGS,
    vocal_chart_coordinates,
)
from src.models.crnn_contract import canonical_sha256
from src.packaging.validation import MAX_DOCUMENT_BYTES, validate_package


def _check_member(packet: ZipFile, names: Counter[str], name: str) -> None:
    if names[name] != 1 or packet.getinfo(name).file_size > MAX_DOCUMENT_BYTES:
        raise ValueError(f"Invalid listening-packet size or membership: {name}")


def compile_vocal_octave_receipt(
    packet_path: Path, submission: dict, chart_path: Path, *, reviewer: str
) -> dict:
    """Bind attributed votes to the exact chart and guides while leaving QA pending."""
    if not reviewer.strip():
        raise ValueError("A reviewer name or identifier is required")
    with ZipFile(packet_path) as packet:
        names = Counter(packet.namelist())
        _check_member(packet, names, "report.json")
        report = json.loads(packet.read("report.json"))
        packet_id = report.pop("packet_id")
        if (
            packet_id != canonical_sha256(report)
            or packet_id != submission["packet_id"]
        ):
            raise ValueError("The findings must belong to the same vocal octave packet")
        cases = report["cases"]
        warning_count = report["warning_count"]
        if (
            report["packet_version"] != 1
            or len(cases) != min(warning_count, 12)
            or not cases
        ):
            raise ValueError("Unsupported vocal octave packet")
        ids = [f"V{i:02d}" for i in range(1, len(cases) + 1)]
        findings = submission["findings"]
        if (
            [case["id"] for case in cases] != ids
            or not isinstance(findings, dict)
            or set(findings) != set(ids)
        ):
            raise ValueError("Findings must include exactly the packet's case IDs")
        for case in cases:
            case_id = case["id"]
            expected = {
                "Vocal only": f"{case_id}-vocal-only.wav",
                "A": f"{case_id}-a.wav",
                "B": f"{case_id}-b.wav",
            }
            hashes = case["clip_sha256"]
            if case["clips"] != expected or set(expected.values()) != set(hashes):
                raise ValueError("Listening case must identify its three audio clips")
            for name, digest in hashes.items():
                _check_member(packet, names, name)
                with packet.open(name) as stream:
                    if hashlib.sha256(stream.read()).hexdigest() != digest:
                        raise ValueError(f"Listening clip bytes changed: {name}")

    with chart_path.open("rb") as stream:
        chart_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if chart_hash != report["feedpak_sha256"]:
            raise ValueError("The FeedPak bytes do not match the reviewed chart")
        with ZipFile(stream) as chart:
            validate_package(chart)
            coordinates = vocal_chart_coordinates(chart)

    rows = []
    for case in cases:
        warning = case["warning"]
        onset, string, fret, chart_midi = (
            warning[key] for key in ("onset", "string", "fret", "chart_midi")
        )
        if (onset, string, fret, chart_midi) not in coordinates:
            raise ValueError("Vocal warning does not match the exported chart")
        original, lower = warning["source_midi"], warning["candidate_source_midi"]
        guides = case["guide_source_midi"]
        if (
            not 0 <= lower == original - 12 <= 115
            or set(guides) != {"A", "B"}
            or set(guides.values()) != {original, lower}
        ):
            raise ValueError("Invalid source pitches or vocal guide assignments")
        response = findings[case["id"]]
        if response is not None and response not in VOCAL_OCTAVE_FINDINGS:
            raise ValueError("Findings contain an unknown vocal listening response")
        preferred = guides[response] if response in ("A", "B") else None
        rows.append(
            dict(
                id=case["id"],
                onset=onset,
                string=string,
                fret=fret,
                chart_midi=chart_midi,
                source_midi=original,
                candidate_source_midi=lower,
                finding=response,
                preferred_source_midi=preferred,
                inspect_source_octave=preferred == lower,
            )
        )

    answered = sum(response is not None for response in findings.values())
    return dict(
        reviewer=reviewer.strip(),
        packet_id=packet_id,
        feedpak_sha256=chart_hash,
        vocal_sha256=report["vocal_sha256"],
        warning_count=warning_count,
        total_cases=len(rows),
        reviewed_cases=answered,
        abstentions=sum(
            response in ("No preference", "Unclear") for response in findings.values()
        ),
        follow_up_cases=sum(row["inspect_source_octave"] for row in rows),
        listening_complete=answered == len(rows),
        qa_completed=False,
        cases=rows,
    )
