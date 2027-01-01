"""Compare a pinned sequence of attacks and transfer only matching fingerings."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
import hashlib
from itertools import groupby
import json
import math
from typing import Any

from src.studio.studio_models import StudioEditRequest

Row = dict[str, Any]


def _shift(left: list[Row], right: list[Row]) -> int | None:
    if len(left) != len(right):
        return None
    shifts = {b["midi"] - a["midi"] for a, b in zip(left, right)}
    return shifts.pop() if len(shifts) == 1 else None


def repeat_voicing(
    request: StudioEditRequest,
    notes: list[Row],
    selected: set[int],
    sections: list[Row],
) -> Row:
    """Preview repeat differences or apply a revision-bound subset atomically."""
    if not selected or selected != set(range(min(selected), max(selected) + 1)):
        raise ValueError("Pin a continuous phrase with at least three attacks.")
    groups = [
        sorted(group, key=lambda n: (n["midi"], n["string"]))
        for _, group in groupby(notes, key=lambda n: n["t"])
    ]
    times = [g[0]["t"] for g in groups]
    start = times.index(notes[min(selected)]["t"])
    end = times.index(notes[max(selected)]["t"]) + 1
    pin = groups[start:end]
    size = len(pin)
    if not 3 <= size <= 64 or sum(map(len, pin)) != len(selected):
        raise ValueError("Pin 3 to 64 consecutive attacks including complete chords.")
    boundaries = sorted(
        (float(s["time"]), str(s["name"]))
        for s in sections
        if isinstance(s, dict)
        and isinstance(s.get("time"), (int, float))
        and s.get("name")
    )
    edges = [t for t, _ in boundaries]

    def section(t: float) -> str:
        index = bisect_right(edges, t) - 1
        return boundaries[index][1] if index >= 0 else "Unlabelled"

    source = section(times[start])
    matches: list[Row] = []
    for i in range(len(groups) - size + 1):
        if i < end and i + size > start:
            continue
        drift = max(
            abs((times[i + j] - times[i]) - (times[start + j] - times[start]))
            for j in range(size)
        )
        if drift > 0.060001:
            continue
        target = groups[i : i + size]
        shifts = [_shift(a, b) for a, b in zip(pin, target)]
        votes = Counter(d for d in shifts if d is not None)
        if not votes:
            continue
        shift, count = votes.most_common(1)[0]
        if count < math.ceil(size * 0.75):
            continue
        if len(matches) >= 512:
            raise ValueError("More than 512 matches. Pin a more distinctive phrase.")
        edits = []
        preserved = []
        blocked = ""
        for original, group, delta in zip(pin, target, shifts):
            if delta != shift or any(
                n["techniques"]
                or "slide_to_fret" in n
                or "bend_points" in n
                or "bend_value" in n
                for n in group
            ):
                preserved.append(
                    dict(
                        time=group[0]["t"],
                        pitches=[n["noteName"] for n in group],
                        reason="Pitch variation"
                        if delta != shift
                        else "Playing technique",
                    )
                )
                continue
            for ref, note in zip(original, group):
                string = ref["string"]
                fret = note["midi"] - request.open_midi[string]
                if not 0 <= fret <= request.max_fret and note["string"] != string:
                    blocked = "Outside the fretboard"
                if note["string"] != string:
                    edits.append(
                        dict(
                            id=note["id"],
                            time=note["t"],
                            pitch=note["noteName"],
                            before=[note["string"], note["fret"]],
                            after=[string, fret],
                        )
                    )
        matches.append(
            dict(
                id=target[0][0]["id"],
                start=times[i],
                end=times[i + size - 1],
                section=section(times[i]),
                shift=shift,
                drift_ms=round(1000 * drift, 1),
                preserved=preserved,
                edits=edits,
                blocked=blocked or ("" if edits else "No changes"),
            )
        )
    matches.sort(key=lambda m: (m["section"] != source, m["start"]))
    basis = request.model_dump(exclude={"repeat_ids", "repeat_preview"})
    token = hashlib.sha256(
        json.dumps([basis, matches], sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    if not request.repeat_ids:
        return dict(
            preview=token,
            candidates=matches,
            section=source,
            start=times[start],
            end=times[end - 1],
        )
    if request.repeat_preview != token:
        raise ValueError("Draft or selection changed. Preview the repeats again.")
    chosen = set(request.repeat_ids)
    targets = [m for m in matches if m["id"] in chosen]
    if len(targets) != len(request.repeat_ids) or any(m["blocked"] for m in targets):
        raise ValueError("Choose only available repeats from this preview.")
    targets.sort(key=lambda m: m["start"])
    if any(a["end"] >= b["start"] for a, b in zip(targets, targets[1:])):
        raise ValueError("Choose non-overlapping repeats.")
    by_id = {n["id"]: n for n in notes}
    for target_row in targets:
        for edit in target_row["edits"]:
            note = by_id[edit["id"]]
            note["string"], note["fret"] = edit["after"]
    return dict(
        modified_count=sum(len(m["edits"]) for m in targets), propagated_windows=targets
    )
