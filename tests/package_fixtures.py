from __future__ import annotations

import io
import json
import wave
from pathlib import Path
from typing import Any

import yaml


def wav_bytes() -> bytes:
    """Return one second of decodable, non-silent synthetic PCM audio."""
    stream = io.BytesIO()
    with wave.open(stream, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(b"\x00\x10\x00\xf0" * 4000)
    return stream.getvalue()


def package_members() -> dict[str, bytes]:
    """Return a canonical one-second package without invoking its validator."""
    manifest: dict[str, Any] = {
        "format_version": "2.0",
        "title": "Song",
        "artist": "Artist",
        "duration": 1.0,
        "arrangements": [
            {
                "id": "lead",
                "name": "Lead",
                "type": "lead",
                "file": "arrangements/lead.json",
                "tuning": [0] * 6,
                "capo": 0,
            }
        ],
        "stems": [{"id": "guitar", "file": "stems/guitar.wav"}],
    }
    return {
        "manifest.yaml": yaml.safe_dump(manifest).encode(),
        "arrangements/lead.json": json.dumps(
            {
                "notes": [
                    {"t": 0.1, "d": 0.2, "string": 0, "fret": 3, "expectedMidi": 43}
                ]
            }
        ).encode(),
        "stems/guitar.wav": wav_bytes(),
    }


def write_package(output: Path, title: str = "Song") -> None:
    """Create an admitted synthetic package through the production writer."""
    from src.packaging.zipper import create_feedpak

    members = package_members()
    manifest = yaml.safe_load(members["manifest.yaml"])
    manifest["title"] = title
    stem = output.parent / "fixture.wav"
    stem.write_bytes(members["stems/guitar.wav"])
    create_feedpak(
        str(output),
        yaml.safe_dump(manifest),
        {"arrangements/lead.json": members["arrangements/lead.json"].decode()},
        {"stems/guitar.wav": str(stem)},
    )
