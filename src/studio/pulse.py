"""Reversible, arrangement-local pulse choices for Studio."""

from __future__ import annotations

from sys import float_info
from typing import Annotated, Any

from pydantic import StringConstraints

PulseChoice = Annotated[
    str,
    StringConstraints(
        pattern=r"^(original|half|half_odd|double|restore|bar_([2-9]|1[0-2]))$"
    ),
]
Grid = list[dict[str, Any]]


def _valid(grid: Grid) -> bool:
    if not isinstance(grid, list) or len(grid) < 2:
        return False
    previous = -1.0
    for beat in grid:
        if not isinstance(beat, dict):
            return False
        time = beat.get("time")
        if (
            not isinstance(time, (float, int))
            or isinstance(time, bool)
            or not 0 <= time <= float_info.max
            or time <= previous
            or not isinstance(beat.get("measure"), int)
            or isinstance(beat.get("measure"), bool)
        ):
            return False
        previous = time
    return True


def _constrained(beats: Grid, manifest: dict[str, Any]) -> bool:
    tracks = (manifest.get("editor_track_session") or {}).get("tracks") or []
    return any(beat.get("locked") for beat in beats) or any(
        region.get("startBeat") is not None
        for track in tracks
        for region in track.get("regions") or []
    )


def _rebar(pulses: Grid, meter: int, phase: int = 0) -> Grid:
    """Keep earlier pulses as pickups when the bar begins after beat one."""
    return [
        {
            **beat,
            "measure": 1 + i // meter if i >= 0 and i % meter == 0 else -1,
        }
        for i, beat in enumerate(pulses, start=-phase)
    ]


def pulse_preview(
    beats: Grid, arrangement: dict[str, Any], manifest: dict[str, Any]
) -> dict[str, Any]:
    """Offer only grids that preserve pickups, bar locks and source positions."""
    lock = arrangement.get("studioPulse")
    if lock is not None:
        if (
            not isinstance(lock, dict)
            or not isinstance(lock.get("choice"), str)
            or not _valid(beats)
            or not _valid(lock.get("original", []))
        ):
            raise ValueError("Invalid saved Studio pulse")
        previews = pulse_preview(lock["original"], {}, {})["choices"]
        if previews.get(lock["choice"]) != beats:
            raise ValueError("Saved Studio pulse does not match the original grid")
        if _constrained(beats, manifest) and beats != lock["original"]:
            return {
                "locked": lock["choice"],
                "choices": {},
                "reason": "Resolve beat-relative audio before restoring this grid.",
            }
        return {"locked": lock["choice"], "choices": {"restore": lock["original"]}}

    if not _valid(beats):
        return {}
    choices = {"original": beats}
    result: dict[str, Any] = {"choices": choices}
    bars = [i for i, beat in enumerate(beats) if beat["measure"] > 0]
    lengths = {b - a for a, b in zip(bars, bars[1:])}
    if len(lengths) != 1 or not 2 <= min(lengths) <= 12:
        result["reason"] = "Keep the original grid for short or changing meters."
        return result
    if _constrained(beats, manifest):
        result["reason"] = "This grid has locked beats or beat-relative audio."
        return result

    meter = min(lengths)
    start = bars[0]
    pulses = beats[start:]
    doubled: Grid = []
    for left, right in zip(pulses, pulses[1:]):
        mid = round(left["time"] / 2 + right["time"] / 2, 4)
        doubled.extend((left, {"time": mid, "measure": -1, "origin": "interpolated"}))
    doubled.append(pulses[-1])
    for key, times in (
        ("half", pulses[::2]),
        ("half_odd", pulses[1::2]),
        ("double", doubled),
    ):
        if len(times) <= meter or not _valid(times):
            continue
        if any(
            round(b["time"] - a["time"], 4) < 60 / 400 for a, b in zip(times, times[1:])
        ):
            continue
        pickup = [{**pulses[0], "measure": -1}] if key == "half_odd" else []
        choices[key] = beats[:start] + pickup + _rebar(times, meter)
    for phase in range(1, min(meter, len(pulses) - meter)):
        choices[f"bar_{phase + 1}"] = beats[:start] + _rebar(pulses, meter, phase)
    return result


def export_pulse(
    choice: PulseChoice | None,
    submitted: Grid,
    source: dict[str, Any],
    manifest: dict[str, Any],
    target: dict[str, Any],
) -> None:
    """Verify the exact preview and retain the source map for a later restore."""
    original = source.get("beats") or []
    current = source.get("studioPulse")
    if choice is None:
        if current is not None:
            if submitted != original:
                raise ValueError("Restore the locked pulse before changing beats")
            pulse_preview(original, source, manifest)
            target["studioPulse"] = current
        elif submitted != original and _constrained(original, manifest):
            raise ValueError("Cannot move locked beats or beat-relative audio")
        return

    options = pulse_preview(original, source, manifest).get("choices", {})
    if choice not in options or submitted != options[choice]:
        raise ValueError("The selected pulse does not match the source preview")
    target["beats"] = options[choice]
    if choice != "restore":
        target["studioPulse"] = {"choice": choice, "original": original}
