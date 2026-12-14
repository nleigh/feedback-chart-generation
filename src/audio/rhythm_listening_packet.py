"""Prepare auditable blind listening materials from local rhythm audio."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

import numpy as np
import soundfile as sf

from src.audio.blind_listening_page import write_blind_listening_page
from src.audio.rhythm_transient_review import (
    guitar_attack_groups,
    local_attack_groups,
    review_transient_groups,
    transient_flux,
)

LISTENING_FINDINGS = (
    "Muted strum",
    "Pitched attack",
    "Both",
    "Percussion only",
    "No distinct attack",
    "Unclear",
)


def rhythm_packet_id(
    inputs: dict[str, str], cases: list[dict], source: dict | None = None
) -> str:
    """Hash the packet's sources and measurement rows before adding clip metadata."""
    basis = dict(
        version=1 if source is None else 2,
        inputs=inputs,
        cases=[
            {
                key: value
                for key, value in row.items()
                if key not in {"review_id", "clips"}
            }
            for row in cases
        ],
    )
    if source is not None:
        basis["candidate_source"] = source
    return hashlib.sha256(json.dumps(basis, sort_keys=True).encode()).hexdigest()


def _clip(path: Path, output: Path, onset: float) -> None:
    with sf.SoundFile(path) as stream:
        first = round((onset - 0.55) * stream.samplerate)
        last = first + round(1.2 * stream.samplerate)
        start, end = max(0, first), min(len(stream), last)
        stream.seek(start)
        audio = stream.read(end - start, always_2d=True)
        padded = np.pad(audio, ((start - first, last - end), (0, 0)))
        sf.write(output, padded, stream.samplerate)


def select_listening_cases(cases: list[dict]) -> list[dict]:
    """Select representative cases and return them in reproducible blind order."""
    selected = []
    reference_groups = [
        ("muted", "guitar_transient"),
        ("muted", "guitar_and_drum_transient"),
        ("muted", "unclear"),
        ("pitched", "guitar_transient"),
    ]
    local_groups = [
        ("off_chart_peak", "guitar_transient"),
        ("off_chart_peak", "guitar_and_drum_transient"),
        ("chart_attack", "guitar_transient"),
        ("chart_attack", "unclear"),
    ]
    groups = (
        local_groups
        if any(r["kind"] in {"chart_attack", "off_chart_peak"} for r in cases)
        else reference_groups
    )
    for kind, status in groups:
        group = [r for r in cases if r["kind"] == kind and r["status"] == status]
        for third in range(3):
            span = group[len(group) * third // 3 : len(group) * (third + 1) // 3]
            if span:
                selected.append(max(span, key=lambda r: r["guitar_flux"]))
    random.Random(0).shuffle(selected)
    return selected


def _listening_packet(
    cases: list[dict], sources: dict[str, Path], output: Path, packet_id: str
) -> list[dict]:
    selected = select_listening_cases(cases)
    for i, row in enumerate(selected):
        review_id = f"R{i + 1:02d}"
        links = {}
        for role, source in sources.items():
            file = f"{review_id}-{role}.wav"
            _clip(source, output / file, row["t"])
            links[role] = file
        row["review_id"] = review_id
        row["clips"] = links
    write_blind_listening_page(
        output / "index.html",
        title="Rhythm listening review",
        instructions="Each clip starts 0.55 seconds before the candidate. Compare the mix, "
        "guitar and drums. Save your findings before opening report.json for the timestamps and reference labels.",
        question="What do you hear at the candidate onset?",
        packet_id=packet_id,
        cases=[
            (
                row["review_id"],
                {role.title(): file for role, file in row["clips"].items()},
            )
            for row in selected
        ],
        choices=LISTENING_FINDINGS,
        findings_filename="rhythm-listening-findings.json",
    )
    return selected


def write_rhythm_listening_packet(
    output: Path,
    *,
    mix: Path,
    guitar: Path,
    drums: Path,
    chart_source: Path,
    arrangement: dict | None = None,
    arrangement_id: str = "lead",
    chart_duration: float | None = None,
    aligned: dict | None = None,
) -> dict:
    """Write bounded audio clips and a blind review page for same-clock inputs."""
    if (arrangement is None) == (aligned is None):
        raise ValueError("Provide either a chart arrangement or aligned reference")
    guitar_flux, duration = transient_flux(guitar)
    drum_flux, drums_duration = transient_flux(drums)
    durations = [drums_duration, sf.info(mix).duration]
    if chart_duration is not None:
        durations.append(chart_duration)
    if any(abs(duration - value) > 0.1 for value in durations):
        raise ValueError("Chart, mix and stems must share the recording timeline")
    if arrangement is not None:
        groups = local_attack_groups(arrangement, guitar_flux)
        candidate_source = dict(kind="feedpak", arrangement=arrangement_id)
    else:
        assert aligned is not None
        groups = guitar_attack_groups(aligned)
        candidate_source = dict(kind="aligned_reference")
    if not groups:
        raise ValueError("No rhythm candidates")
    report = review_transient_groups(groups, guitar_flux, drum_flux, duration)
    sources = dict(mix=mix, guitar=guitar, drums=drums)
    report["input_sha256"] = {}
    report["candidate_source"] = candidate_source
    for path in (chart_source, *sources.values()):
        with path.open("rb") as stream:
            report["input_sha256"][str(path)] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    report["packet_version"] = 2
    report["packet_id"] = rhythm_packet_id(
        report["input_sha256"], report["cases"], candidate_source
    )
    output.mkdir(parents=True)
    report["listening_cases"] = _listening_packet(
        report["cases"], sources, output, report["packet_id"]
    )
    report["qa_completed"] = False
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
