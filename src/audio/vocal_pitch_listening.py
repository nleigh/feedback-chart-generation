"""Build matched listening guides for possible vocal octave errors."""

from __future__ import annotations

import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import soundfile as sf

from src.audio.blind_listening_page import write_blind_listening_page
from src.ml.tab_note_utils import note_time
from src.models.chord_events import flatten_chord_notes
from src.models.crnn_contract import canonical_sha256, file_sha256

VOCAL_OCTAVE_FINDINGS = ("A", "B", "No preference", "Unclear")


def vocal_chart_coordinates(archive: ZipFile) -> set[tuple[float, int, int, int]]:
    """Return the onset, string, fret and sounding pitch of packaged vocal notes."""
    arrangement = json.loads(archive.read("arrangements/lead.json"))
    return {
        (note_time(n), n["string"], n["fret"], n["expectedMidi"])
        for n in flatten_chord_notes(arrangement)
        if n.get("layer") == "vocal_to_guitar"
    }


def write_pitch_guides(
    audio: sf.SoundFile,
    onset: float,
    duration: float,
    pitches: list[int],
    output: Path,
    case_id: str,
) -> dict[str, str]:
    """Render both reference tones with the same gain, envelope and vocal excerpt."""
    rate = audio.samplerate
    pre = round(0.35 * rate)
    attack = round(onset * rate)
    samples = round(duration * rate)
    if not 0 <= attack < attack + samples <= len(audio) or duration > 5:
        raise ValueError("Comparison note is outside the vocal recording or too long")
    first, end = attack - pre, attack + samples + round(0.35 * rate)
    start, stop = max(first, 0), min(end, len(audio))
    audio.seek(start)
    read = audio.read(stop - start, dtype="float32", always_2d=True)
    vocal = np.pad(read, ((start - first, end - stop), (0, 0)))
    level = float(np.sqrt(np.mean(vocal[pre : pre + samples] ** 2)))
    loudness = min(0.12, max(0.015, level))
    slope = min(round(0.015 * rate), samples // 2)
    envelope = np.ones(samples)
    if slope:
        envelope[:slope] = np.linspace(0, 1, slope)
        envelope[-slope:] = envelope[:slope][::-1]
    scale = min(1.0, 0.95 / (float(np.max(np.abs(vocal))) + loudness))
    clips = {}
    for label, midi in zip(("Vocal only", "A", "B"), (None, *pitches), strict=True):
        target = vocal.copy()
        if midi is not None:
            hz = 440 * 2 ** ((midi - 69) / 12)
            if hz >= rate / 2:
                raise ValueError("Guide pitch exceeds the source's Nyquist frequency")
            tone = (
                loudness * envelope * np.sin(2 * np.pi * hz * np.arange(samples) / rate)
            )
            target[pre : pre + samples] += tone[:, None]
        file = f"{case_id}-{label.lower().replace(' ', '-')}.wav"
        sf.write(output / file, target * scale, rate)
        clips[label] = file
    return clips


def write_vocal_octave_listening_packet(
    output: Path,
    *,
    feedpak: Path,
    vocals: Path,
    warnings: list[dict],
    duration: float,
) -> dict:
    """Package source-pitch comparisons for warnings on the exported chart."""
    if not warnings:
        raise ValueError("Vocal octave listening requires at least one warning")
    chart_hash = file_sha256(feedpak)
    vocal_hash = file_sha256(vocals)
    with ZipFile(feedpak) as archive:
        coordinates = vocal_chart_coordinates(archive)
    ordered = sorted(warnings, key=lambda row: (row["onset"], row["string"]))
    if len(ordered) > 12:
        ordered = [ordered[i] for i in np.linspace(0, len(ordered) - 1, 12, dtype=int)]
    order = random.Random(chart_hash)
    cases_list: list[dict[str, object]] = []
    report: dict[str, object] = {
        "packet_version": 1,
        "feedpak_sha256": chart_hash,
        "vocal_sha256": vocal_hash,
        "warning_count": len(warnings),
        "qa_completed": False,
        "cases": cases_list,
    }
    with TemporaryDirectory(dir=output.parent) as directory, sf.SoundFile(
        vocals
    ) as audio:
        if abs(len(audio) / audio.samplerate - duration) > 0.0001:
            raise ValueError("Chart and vocal listening stem must share a timeline")
        path = Path(directory)
        page_cases = []
        order.shuffle(ordered)
        for index, row in enumerate(ordered, 1):
            onset = row["onset"]
            if (
                onset,
                row["string"],
                row["fret"],
                row["chart_midi"],
            ) not in coordinates:
                raise ValueError("Vocal warning does not match the exported chart")
            original, lower = row["source_midi"], row["candidate_source_midi"]
            if not 0 <= lower == original - 12 <= 115:
                raise ValueError("Invalid vocal octave warning pitches")
            case_id = f"V{index:02d}"
            pitches = [original, lower]
            order.shuffle(pitches)
            rate = audio.samplerate
            available = (len(audio) - round(onset * rate)) / rate
            guide_duration = min(row["duration"], available, 5.0)
            clips = write_pitch_guides(
                audio, onset, guide_duration, pitches, path, case_id
            )
            cases_list.append(
                {
                    "id": case_id,
                    "warning": row,
                    "guide_duration": guide_duration,
                    "guide_source_midi": dict(zip(("A", "B"), pitches, strict=True)),
                    "clips": clips,
                    "clip_sha256": {
                        file: file_sha256(path / file) for file in clips.values()
                    },
                }
            )
            page_cases.append((case_id, clips))
        packet_id = canonical_sha256(report)
        report["packet_id"] = packet_id
        write_blind_listening_page(
            path / "index.html",
            title="Vocal octave listening review",
            instructions="Listen to the isolated vocal, then compare A and B. "
            "The reference tone starts 0.35 seconds into each clip. Choose the guide "
            "that follows the sung octave. Save your findings before opening report.json "
            "for timestamps and guide pitches.",
            question="Which guide fits the sung octave?",
            packet_id=packet_id,
            cases=page_cases,
            choices=VOCAL_OCTAVE_FINDINGS,
            findings_filename="vocal-octave-findings.json",
        )
        (path / "report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        archive_path = path / output.name
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            for item in sorted(path.iterdir()):
                if item != archive_path:
                    archive.write(item, item.name)
        archive_path.replace(output)
    return {
        "status": "pending_review",
        "file": output.name,
        "packet_id": packet_id,
        "cases": len(page_cases),
    }
