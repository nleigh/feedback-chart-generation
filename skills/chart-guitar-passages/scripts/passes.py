"""Freeze guitar passage drafts and compare two passes with a reference JSON chart."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

Note = dict[str, Any]
Identity = tuple[int, int] | int


def digest(data: bytes) -> str:
    """Return a stable fingerprint of an input."""
    return hashlib.sha256(data).hexdigest()


def save_new(path: Path, value: Any) -> None:
    """Write a new UTF-8 artifact without replacing an earlier pass."""
    content = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)


def load_notes(raw: bytes, start: float, end: float) -> list[dict[str, Any]]:
    """Validate event coordinates and retain absolute onset ownership."""
    from src.models.chart import CanonicalNote

    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ValueError("Invalid interval")
    events = json.loads(raw)
    if not isinstance(events, list):
        raise ValueError("A passage must contain an array of events")
    notes = [CanonicalNote.model_validate(event).model_dump() for event in events]
    if any(not start <= n["t"] < end or not math.isfinite(n["d"]) for n in notes):
        raise ValueError(
            "Every onset must belong to its interval and duration must be finite"
        )
    return notes


def freeze(takes: list[list[str]], output: Path) -> None:
    """Bind each target and draft to its content hash before a reveal."""
    items = []
    for left, right, name in takes:
        start, end = float(left), float(right)
        path = Path(name).resolve()
        raw = path.read_bytes()
        notes = load_notes(raw, start, end)
        items.append(
            dict(
                start=start,
                end=end,
                path=os.path.relpath(path, output.resolve().parent),
                sha256=digest(raw),
                notes=len(notes),
            )
        )
    items.sort(key=lambda item: item["start"])
    if any(a["end"] > b["start"] for a, b in zip(items, items[1:])):
        raise ValueError("Onset ownership windows overlap")
    save_new(output, {"schema": 1, "windows": items})


def restore(path: Path) -> dict[tuple[float, float], list[dict[str, Any]]]:
    """Read the exact draft files that were frozen."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["schema"] != 1 or not manifest["windows"]:
        raise ValueError("Unknown or empty pass manifest")
    result = {}
    previous_end = 0.0
    for item in manifest["windows"]:
        raw = (path.parent / item["path"]).read_bytes()
        start, end = item["start"], item["end"]
        if start < previous_end or digest(raw) != item["sha256"]:
            raise ValueError("Overlapping windows or changed frozen draft")
        notes = load_notes(raw, start, end)
        if len(notes) != item["notes"]:
            raise ValueError("Frozen note count changed")
        result[start, end] = notes
        previous_end = end
    return result


def matched(
    predictions: list[Note], references: list[Note], tuning: list[int], exact: bool
) -> Counter[tuple[Identity, float]]:
    """Identify matched reference onsets, retaining multiplicity at unisons."""
    from src.training.metrics import _match_sorted_onsets

    def group(events: list[Note]) -> dict[Identity, list[float]]:
        times: dict[Identity, list[float]] = defaultdict(list)
        for n in events:
            s, f = n["string"], n["fret"]
            identity = (s, f) if exact else tuning[s] + f
            times[identity].append(n["t"])
        return times

    guesses, targets = group(predictions), group(references)
    hits = Counter()
    for identity, times in targets.items():
        pairs = _match_sorted_onsets(
            sorted(guesses[identity]), sorted(times), 0.05 + 1e-12
        )
        hits.update((identity, t) for _, t in pairs)
    return hits


def compare(short: Path, review: Path, reference: Path, output: Path) -> None:
    """Measure both passes on the same notes, including matches gained and lost."""
    from src.training.pitch_event_metrics import compare_event_identity

    first, second = restore(short), restore(review)
    if first.keys() != second.keys():
        raise ValueError("Passes must cover identical intervals")
    reference_hash = digest(reference.read_bytes())
    ref_payload = json.loads(reference.read_text(encoding="utf-8"))
    tuning = list(ref_payload.get("open_midi") or [40, 45, 50, 55, 59, 64])
    all_notes = list(ref_payload.get("notes") or [])

    def scores(
        drafts: tuple[list[Note], list[Note]], target: list[Note], end: float
    ) -> dict[str, Any]:
        result = {"reference_notes": len(target), "passes": {}, "changes_at_50_ms": {}}
        for name, draft in zip(("short", "review"), drafts):
            result["passes"][name] = compare_event_identity(
                draft, target, open_midi=tuning, end_time=end
            )
        for identity in ("midi_pitch", "string_fret"):
            hits = [
                matched(d, target, tuning, identity == "string_fret") for d in drafts
            ]
            for name, matches in zip(("short", "review"), hits):
                measured = result["passes"][name]["scores"][identity]["50"][
                    "true_positives"
                ]
                if measured != matches.total():
                    raise ValueError(
                        "Matched identities disagree with the repository scorer"
                    )
            result["changes_at_50_ms"][identity] = {
                "gained": (hits[1] - hits[0]).total(),
                "lost": (hits[0] - hits[1]).total(),
                "retained": (hits[0] & hits[1]).total(),
            }
        return result

    windows = []
    pooled = ([], [], [])
    for (start, end), before in first.items():
        after = second[start, end]
        target = [n for n in all_notes if start <= n["t"] < end]
        windows.append(
            dict(start=start, end=end, **scores((before, after), target, end))
        )
        for total, batch in zip(pooled, (before, after, target)):
            total.extend(batch)
    result = dict(
        short_sha256=digest(short.read_bytes()),
        review_sha256=digest(review.read_bytes()),
        reference_sha256=reference_hash,
        artist=str(ref_payload.get("artist") or "Unknown Artist"),
        title=str(ref_payload.get("title") or "Untitled"),
        windows=windows,
        pooled=scores(pooled[:2], pooled[2], max(end for _, end in first)),
    )
    save_new(output, result)


def main() -> None:
    """Freeze or score passage drafts from a FeedBack Chart Generation checkout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    commands = parser.add_subparsers(dest="command", required=True)
    lock = commands.add_parser("freeze")
    lock.add_argument(
        "--take",
        nargs=3,
        metavar=("START", "END", "JSON"),
        action="append",
        required=True,
    )
    lock.add_argument("--output", type=Path, required=True)
    score = commands.add_parser("score")
    for key in ("short", "review", "reference", "output"):
        score.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    if args.command == "freeze":
        freeze(args.take, args.output)
    else:
        compare(args.short, args.review, args.reference, args.output)


if __name__ == "__main__":
    main()
