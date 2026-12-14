"""Generate an authored guitar exercise and its editable FeedPak."""

from __future__ import annotations

import argparse
from array import array
import io
import math
from pathlib import Path
import sys
import wave

from src.formatting.chart_serializer import (
    STANDARD_E_TUNING,
    build_beat_grid,
    serialize_arrangement,
)
from src.formatting.manifest_builder import build_manifest
from src.packaging.zipper import create_feedpak


_POSITIONS = ((0, 0), (1, 0), (2, 0), (2, 2), (2, 0), (1, 0)) * 6
_STEP = 0.5


def demo_audio() -> bytes:
    """Synthesize a short isolated guitar exercise as a PCM WAV."""
    sample_rate = 22050
    frames = array("h")
    for string, fret in _POSITIONS:
        midi = STANDARD_E_TUNING[string] + fret
        frequency = 440.0 * 2 ** ((midi - 69) / 12)
        for sample in range(int(sample_rate * _STEP)):
            elapsed = sample / sample_rate
            envelope = min(1.0, 200 * elapsed) * math.exp(-7 * elapsed)
            phase = math.tau * frequency * elapsed
            frames.append(
                round(13000 * envelope * (math.sin(phase) + 0.2 * math.sin(2 * phase)))
            )
    if sys.byteorder != "little":
        frames.byteswap()
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        stream.writeframes(frames.tobytes())
    return output.getvalue()


def write_demo(directory: Path) -> tuple[Path, Path]:
    """Write synthetic audio and authored standard-tuning tab to a new directory."""
    directory.mkdir(parents=True)
    audio = directory / "guitar.wav"
    package = directory / "demo.feedpak"
    audio.write_bytes(demo_audio())
    duration = len(_POSITIONS) * _STEP
    arrangement = "arrangements/lead.json"
    manifest = build_manifest(
        {
            "title": "First Guitar Chart",
            "artist": "FeedBack Demo",
            "duration": duration,
            "arrangements": [{"name": "Lead", "type": "lead", "file": arrangement}],
            "stems": ["stems/guitar.wav"],
            "stem_separation": {"engine": "none", "model": "none", "version": "1.0.0"},
        }
    )
    notes = [
        {"time": index * _STEP, "sus": 0.4, "string": string, "fret": fret}
        for index, (string, fret) in enumerate(_POSITIONS)
    ]
    create_feedpak(
        str(package),
        manifest,
        {
            arrangement: serialize_arrangement(
                notes, beats=build_beat_grid(duration=duration)
            ),
        },
        {"stems/guitar.wav": str(audio)},
    )
    return audio, package


def main(argv: list[str] | None = None) -> None:
    """Generate a synthetic WAV and a FeedPak for the Studio demo."""
    parser = argparse.ArgumentParser(
        prog="feedback-chart-generation demo", description=__doc__
    )
    parser.add_argument("--out", type=Path, default=Path("output/demo"))
    args = parser.parse_args(argv)
    try:
        audio, package = write_demo(args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(audio)
    print(package)
