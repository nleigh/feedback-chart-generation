"""Generate an isolated synthetic guitar WAV and local corpus annotations."""

from __future__ import annotations

import argparse
import array
import json
import math
import sys
import wave
from pathlib import Path


def main() -> None:
    """Write a matching WAV and JSON pair to the requested directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--delay-audio",
        action="store_true",
        help="Delay the waveform by 180 ms to demonstrate alignment rejection.",
    )
    args = parser.parse_args()

    sample_rate = 22_050
    open_midi = [42, 47, 52, 57, 61, 66]
    lead = [
        {"start": start, "duration": 0.28, "string": 5, "fret": fret}
        for start, fret in zip(
            (0.5, 1.0, 1.5, 2.0, 2.5, 3.0), (4, 8, 5, 10, 6, 12), strict=True
        )
    ]
    rhythm = [{"start": 0.15, "duration": 0.18, "string": 0, "fret": 0}]
    samples = array.array("h", [0]) * (sample_rate * 4)
    delay = 0.18 if args.delay_audio else 0.0
    for note in lead + rhythm:
        pitch = open_midi[int(note["string"])] + note["fret"]
        frequency = 440 * 2 ** ((pitch - 69) / 12)
        offset = round((note["start"] + delay) * sample_rate)
        for index in range(round(note["duration"] * sample_rate)):
            elapsed = index / sample_rate
            envelope = math.exp(-5 * elapsed)
            value = envelope * math.sin(math.tau * frequency * elapsed)
            samples[offset + index] += round(0.3 * 32767 * value)
    if sys.byteorder == "big":
        samples.byteswap()

    args.out.mkdir(parents=True, exist_ok=True)
    with wave.open(str(args.out / "example.wav"), "wb") as output:
        output.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        output.writeframes(samples.tobytes())
    annotations = {
        "artist": "Synthetic Guitar",
        "title": "Local corpus example",
        "effective_open_midi": open_midi,
        "capo": 2,
        "lead_notes": lead,
        "rhythm_only_notes": rhythm,
    }
    (args.out / "example.json").write_text(
        json.dumps(annotations, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
