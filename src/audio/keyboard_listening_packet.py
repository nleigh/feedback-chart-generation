"""Build an offline listening comparison for a published keyboard preview."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import soundfile as sf

from src.audio.blind_listening_page import write_blind_listening_page
from src.ml.tab_note_utils import note_dur, note_time
from src.models.chord_events import flatten_chord_notes

_GUIDE_RATE = 24000
KEYBOARD_FINDINGS = ("Guide A", "Guide B", "Both similarly", "Unclear")
KEYBOARD_ARRANGEMENTS = ("lead", "lead_keyboard_chords")


def keyboard_packet_id(report: dict) -> str:
    """Return the content identity of a keyboard listening report."""
    payload = {key: value for key, value in report.items() if key != "packet_id"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _guide(
    notes: list[dict], left: float, right: float, start: float, end: float
) -> np.ndarray:
    rate = _GUIDE_RATE
    signal = np.zeros(round((right - left) * rate))
    for note in notes:
        onset, sustain = note_time(note), note_dur(note)
        if onset >= end or (onset < start and onset + sustain <= start):
            continue
        attack = round((onset - left) * rate)
        length = round(sustain * rate) if sustain > 0 else rate // 30
        first, stop = max(0, attack), min(len(signal), attack + length)
        if stop <= first:
            continue
        t = np.arange(first - attack, stop - attack) / rate
        phase = 2 * np.pi * (440 * 2 ** ((note["expectedMidi"] - 69) / 12)) * t
        envelope = np.minimum(t * 300, 1) * np.exp(-4 * t)
        envelope *= np.minimum((length / rate - t) * 110, 1)
        signal[first:stop] += envelope * (np.sin(phase) + 0.28 * np.sin(2 * phase))
    return signal


def _clip(stream: sf.SoundFile, left: float, right: float, path: Path) -> None:
    start, stop = (round(t * stream.samplerate) for t in (left, right))
    stream.seek(start)
    audio = stream.read(stop - start, always_2d=True)
    sf.write(path, audio, stream.samplerate)


def write_keyboard_listening_packet(
    output: Path,
    *,
    feedpak: Path,
    mix: Path,
    piano: Path,
    decisions: list[dict],
    duration: float,
) -> dict:
    """Package at most twelve blind chart comparisons with aligned audio excerpts."""
    windows = [row for row in decisions if row["applied"]]
    if not windows:
        raise ValueError("Keyboard review requires an applied chord")
    if len(windows) > 12:
        windows = [windows[i] for i in np.linspace(0, len(windows) - 1, 12, dtype=int)]
    with feedpak.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    with ZipFile(feedpak) as archive:
        charts = {
            name: flatten_chord_notes(
                json.loads(archive.read(f"arrangements/{name}.json"))
            )
            for name in KEYBOARD_ARRANGEMENTS
        }
    order = random.Random(source_hash)
    report: dict[str, object] = {
        "packet_version": 2,
        "feedpak_sha256": source_hash,
        "qa_completed": False,
        "cases": [],
    }
    cases_list: list[dict[str, object]] = []
    report["cases"] = cases_list
    with (
        TemporaryDirectory(dir=output.parent) as directory,
        sf.SoundFile(mix) as recording,
        sf.SoundFile(piano) as keys,
    ):
        path = Path(directory)
        length = min(len(s) / s.samplerate for s in (recording, keys))
        if any(abs(len(s) / s.samplerate - duration) > 0.1 for s in (recording, keys)):
            raise ValueError("Chart and keyboard listening stems must share a timeline")
        cases = []
        for i, decision in enumerate(windows, 1):
            start, end = decision["start"], decision["end"]
            if not 0 <= start < end <= duration:
                raise ValueError("Invalid keyboard listening window")
            left, right = max(0, start - 0.4), min(length, end + 0.4)
            case = f"K{i:02d}"
            clips: dict[str, str] = {}
            for label, stream in (("Recording", recording), ("Isolated keys", keys)):
                file = f"{case}-{len(clips)}.wav"
                _clip(stream, left, right, path / file)
                clips[label] = file
            names = list(charts)
            order.shuffle(names)
            signals = [_guide(charts[name], left, right, start, end) for name in names]
            peak = max(float(np.max(np.abs(signal), initial=0)) for signal in signals)
            gain = 0.8 / max(peak, 1e-6)
            for label, signal in zip(("Guide A", "Guide B"), signals, strict=True):
                file = f"{case}-{len(clips)}.wav"
                sf.write(path / file, signal * gain, _GUIDE_RATE)
                clips[label] = file
            cases.append((case, clips))
            cases_list.append(
                {
                    "id": case,
                    "decision": decision,
                    "guides": names,
                    "clip_start": left,
                    "clip_end": right,
                    "clips": clips,
                    "clip_sha256": {
                        file: hashlib.sha256((path / file).read_bytes()).hexdigest()
                        for file in clips.values()
                    },
                }
            )
        packet_id = keyboard_packet_id(report)
        report["packet_id"] = packet_id
        write_blind_listening_page(
            path / "index.html",
            title="Keyboard chord listening review",
            instructions="Compare both synthetic guides with the recording and isolated "
            "keys. The reviewed chord starts up to 400 ms into the clip. "
            "Guides include notes that are still ringing at the chord. "
            "Download findings before opening report.json for timestamps and guide labels.",
            question="Which guide better follows the rhythm of the keys?",
            packet_id=packet_id,
            cases=cases,
            choices=KEYBOARD_FINDINGS,
            findings_filename="keyboard-listening-findings.json",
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
        "cases": len(cases),
    }
