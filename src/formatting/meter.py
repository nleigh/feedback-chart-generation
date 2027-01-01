"""Time signatures shared by Studio, FeedPak and notation exports."""

from __future__ import annotations

from collections.abc import Sequence
from bisect import bisect_right
from collections import Counter
from statistics import median
from typing import Any

MAX_GRID_PULSES = 12


def signature_pair(
    event: dict[str, Any], *, base_meter: int | None = None
) -> tuple[int, int] | None:
    """Read compact FeedPak signatures and expanded tracker events."""
    pair = event.get("ts")
    if pair is None and "denominator" in event:
        pair = (event.get("numerator", base_meter), event["denominator"])
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        return None
    if any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in pair):
        return None
    return pair[0], pair[1]


def quarter_intervals(
    times: Sequence[float], signatures: list[dict[str, Any]] | None
) -> list[float]:
    """Normalize pulse lengths to quarter notes, including pickups and unit changes."""
    markers = sorted(
        (float(event.get("time", 0)), pair[1])
        for event in signatures or []
        if (pair := signature_pair(event)) is not None
    )
    starts = [start for start, _ in markers]
    return [
        (end - start) * markers[max(0, bisect_right(starts, start + 0.0001) - 1)][1] / 4
        if markers
        else end - start
        for start, end in zip(times, times[1:])
    ]


def grid_meter(
    beats: list[dict[str, Any]], signatures: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Derive bar lengths from markers and retain the supplied pulse unit."""
    times = [float(beat["time"]) for beat in beats]
    intervals = quarter_intervals(times, signatures)
    if not intervals or not all(0 < step < float("inf") for step in intervals):
        raise ValueError("Invalid locked Studio pulse")
    starts = [i for i, beat in enumerate(beats) if beat.get("measure", -1) > 0]
    spans = [b - a for a, b in zip(starts, starts[1:]) if 2 <= b - a <= MAX_GRID_PULSES]
    base = Counter(spans).most_common(1)[0][0] if spans else 4
    odd, events = infer_time_signature_events(
        beats, base_meter=base, signatures=signatures, carry_tail=True
    )
    return dict(
        base_meter=base,
        estimated_bpm=60 / median(intervals),
        time_signature_events=events,
        odd_bars=odd,
    )


def infer_time_signature_events(
    beats: Sequence[dict[str, Any]],
    *,
    base_meter: int = 4,
    beat_unit: int = 4,
    signatures: list[dict[str, Any]] | None = None,
    carry_tail: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Use explicit bar spans and carry the active signature through partial tails."""
    starts = [
        i
        for i, b in enumerate(beats)
        if isinstance(b, dict) and int(b.get("measure", -1)) > 0
    ]
    hints = sorted(
        (float(e.get("time", 0)), pair)
        for e in signatures or []
        if (pair := signature_pair(e, base_meter=base_meter)) is not None
    )
    cursor = 0
    previous: tuple[int, int] | None = None
    events: list[dict[str, Any]] = []
    odd: list[dict[str, Any]] = []
    for i, start in enumerate(starts):
        t = round(float(beats[start]["time"]), 4)
        while cursor + 1 < len(hints) and hints[cursor + 1][0] <= t + 0.0001:
            cursor += 1
        unit = hints[cursor][1][1] if hints else beat_unit
        if i + 1 < len(starts):
            span = starts[i + 1] - start
            numerator = span if span > 1 else base_meter
        elif hints and (not previous or hints[cursor][0] >= t - 0.0001):
            numerator = hints[cursor][1][0]
        else:
            numerator = max(
                len(beats) - start,
                previous[0] if carry_tail and previous else base_meter,
            )
        numerator = max(2, min(MAX_GRID_PULSES, numerator))
        position = dict(time=t, measure=int(beats[start]["measure"]))
        if numerator != base_meter:
            odd.append(
                dict(**position, beats=numerator, signature=f"{numerator}/{unit}")
            )
        if previous != (numerator, unit):
            events.append(
                dict(
                    **position,
                    numerator=numerator,
                    denominator=unit,
                    code=f"TS:{numerator}/{unit}",
                )
            )
            previous = (numerator, unit)
    return odd, events
