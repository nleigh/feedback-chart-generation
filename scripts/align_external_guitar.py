"""Map paired guitar reference events onto verified recording excerpts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio.guitar_reference_alignment import fit_reference_clock, guitar_chroma


def _source_midi(report: dict) -> str:
    hashes = [
        digest
        for name, digest in report["inputs"].items()
        if name.lower().endswith(".mid")
    ]
    if len(hashes) != 1:
        raise ValueError("Expected a single MIDI identity in the pairing report")
    return hashes[0]


def main() -> None:
    """Write alignment evidence and map only events in accepted excerpts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Paired GP/MIDI lead review JSON")
    parser.add_argument(
        "audio", type=Path, help="Same-clock source or isolated lead WAV"
    )
    parser.add_argument("--fit", type=float, nargs=2, required=True)
    parser.add_argument("--verify", type=float, nargs=2, action="append", required=True)
    parser.add_argument(
        "--transfer", type=Path, help="Another paired track from the same MIDI file"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    target_path = args.transfer or args.reference
    target = json.loads(target_path.read_text(encoding="utf-8"))
    if _source_midi(reference) != _source_midi(target):
        parser.error("Reference and transfer tracks must share the exact MIDI file")
    chroma, duration = guitar_chroma(args.audio)
    alignment = fit_reference_clock(
        chroma,
        duration,
        reference["pitched"],
        fit_window=tuple(args.fit),
        verification_windows=[tuple(w) for w in args.verify],
    )
    accepted = [
        check["window"] for check in alignment["verification"] if check["accepted"]
    ]
    aligned = {}
    for kind in ("pitched", "muted"):
        aligned[kind] = []
        for note in target[kind]:
            t = float(note["t"])
            mapped = t * alignment["scale"] + alignment["offset_sec"]
            if 0 <= mapped < duration and any(lo <= t < hi for lo, hi in accepted):
                aligned[kind].append(dict(note, recording_t=round(mapped, 6)))
    identities = {}
    for path in (args.reference, target_path, args.audio):
        with path.open("rb") as stream:
            identities[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(
        inputs=identities,
        timing=alignment,
        gp_track=target["gp_track"],
        aligned=aligned,
        transfer_only=target_path != args.reference,
        local_audio_verified=False,
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            dict(
                timing=alignment,
                candidate_counts={k: len(v) for k, v in aligned.items()},
            )
        )
    )


if __name__ == "__main__":
    main()
