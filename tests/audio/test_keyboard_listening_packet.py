from __future__ import annotations

import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf

from src.audio.keyboard_listening_packet import write_keyboard_listening_packet


def test_guides_preserve_carry_in_and_share_gain(tmp_path: Path) -> None:
    """An already ringing note keeps its envelope and both guides use one scale."""
    source = tmp_path / "source.wav"
    rate = 24000
    sf.write(source, np.zeros(2 * rate), rate)
    package = tmp_path / "guide.feedpak"
    carry = {"t": 0.2, "d": 1.1, "s": 0, "f": 0, "expectedMidi": 40}
    short = {"t": 1.4, "d": 0.017, "s": 1, "f": 0, "expectedMidi": 45}
    chord = [
        {"t": 1.5, "d": 0.18, "s": i, "f": 0, "expectedMidi": 48 + 4 * i}
        for i in range(3)
    ]
    with ZipFile(package, "w") as archive:
        for name, notes in (
            ("lead", [carry, short]),
            ("lead_keyboard_chords", [carry, short, *chord]),
        ):
            archive.writestr(f"arrangements/{name}.json", json.dumps({"notes": notes}))
    result = tmp_path / "listening.zip"
    write_keyboard_listening_packet(
        result,
        feedpak=package,
        mix=source,
        piano=source,
        decisions=[{"applied": True, "start": 1.0, "end": 1.7}],
        duration=2.0,
    )
    with ZipFile(result) as archive:
        report = json.loads(archive.read("report.json"))
        assert report["packet_version"] == 2
        (case,) = report["cases"]
        assert case["clip_start"] == pytest.approx(0.6)
        guides = {
            name: sf.read(io.BytesIO(archive.read(case["clips"][label])))[0]
            for label, name in zip(("Guide A", "Guide B"), case["guides"], strict=True)
        }
    lead = guides["lead"]
    keyboard = guides["lead_keyboard_chords"]
    assert np.max(np.abs(lead[: rate // 10])) > 0.02
    assert np.array_equal(lead[: round(0.9 * rate)], keyboard[: round(0.9 * rate)])
    start = round(0.8 * rate)
    end = start + round(0.017 * rate)
    assert np.any(lead[start:end]) and not np.any(lead[end:])
    assert np.max(np.abs(keyboard)) == pytest.approx(0.8, abs=1e-4)
