"""Specialist qa review stage helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.pipeline.chart_options import (
    VALID_QA_MODES,
)
from src.training.chart_eval_diagnostics import (
    compute_chart_tail_diagnostics,
    estimate_multigrid_phase_offset_sec,
)

QA_DIAGNOSTICS_VERSION = "chart-eval-diagnostics-v1"


def resolve_qa_mode(
    qa_mode: str | None,
    *,
    vision_review: bool = False,
    deep_local_polish: bool = False,
    adjudicate_techniques: bool = False,
) -> tuple[str, bool, bool, bool, bool]:
    """Resolve effective QA mode and per-backend switches for Stages 8-9."""
    if qa_mode is None:
        inferred = (
            "local"
            if (vision_review or deep_local_polish or adjudicate_techniques)
            else "none"
        )
        return (
            inferred,
            vision_review,
            deep_local_polish,
            adjudicate_techniques,
            False,
        )
    norm = str(qa_mode).strip().lower()
    if norm not in VALID_QA_MODES:
        raise ValueError(
            f"Unsupported qa_mode '{qa_mode}'. Expected one of {VALID_QA_MODES}."
        )
    if norm == "none":
        return "none", False, False, False, False
    if norm == "local":
        return (
            "local",
            vision_review,
            True if not vision_review else deep_local_polish,
            True,
            False,
        )
    if norm == "frontier":
        return "frontier", False, False, False, True
    return (
        "both",
        vision_review,
        True if not vision_review else deep_local_polish,
        True,
        True,
    )


def build_frontier_qa_packet(
    notes: list[dict],
    *,
    open_midi: list[int] | tuple[int, ...],
    sheet_paths: list[Path],
    duration: float,
    title: str,
    artist: str,
    qa_mode: str,
    grip_review: dict[str, Any] | None = None,
    intro_and_sustain_review: dict[str, Any] | None = None,
) -> dict:
    """Build a compact escalation packet highlighting low-confidence/muddy regions for Frontier QA."""
    muddy_wound = [
        {
            "t": round(float(n["t"]), 3),
            "string": int(n["string"]),
            "fret": int(n["fret"]),
            "midi": int(n["midi"]),
        }
        for n in notes
        if int(n.get("string", 0)) in (0, 1) and int(n.get("fret", 0)) >= 11
    ]
    large_jumps: list[dict] = []
    ordered = sorted(notes, key=lambda item: float(item["t"]))
    for prev, cur in zip(ordered, ordered[1:]):
        dt = float(cur["t"]) - float(prev["t"])
        df = abs(int(cur["fret"]) - int(prev["fret"]))
        if (
            0.02 < dt <= 0.35
            and df >= 6
            and int(prev["fret"]) > 0
            and int(cur["fret"]) > 0
        ):
            large_jumps.append(
                {
                    "t_prev": round(float(prev["t"]), 3),
                    "t_cur": round(float(cur["t"]), 3),
                    "fret_prev": int(prev["fret"]),
                    "fret_cur": int(cur["fret"]),
                }
            )
    pending_clusters: list[dict[str, Any]] = []
    if isinstance(grip_review, dict):
        for arr_key, rep in grip_review.items():
            if isinstance(rep, dict):
                for item in rep.get("pending_cluster_reviews") or []:
                    pending_clusters.append({"arrangement": arr_key, **dict(item)})
    packet: dict[str, Any] = {
        "qa_mode": qa_mode,
        "review_status": "pending_review",
        "review_completed": False,
        "title": title,
        "artist": artist,
        "duration": round(float(duration), 2),
        "open_midi": [int(x) for x in open_midi],
        "note_count": len(notes),
        "muddy_wound_count": len(muddy_wound),
        "muddy_wound_samples": muddy_wound[:40],
        "large_jump_count": len(large_jumps),
        "large_jump_samples": large_jumps[:40],
        "pending_cluster_review_count": len(pending_clusters),
        "pending_cluster_reviews": pending_clusters[:40],
        "review_sheets": [str(p) for p in sheet_paths],
    }
    if intro_and_sustain_review is not None:
        packet["intro_and_sustain_review"] = intro_and_sustain_review
    return packet


def _diagnostic_note_inputs(
    notes: Sequence[Mapping[str, Any]],
) -> tuple[list[float], list[int] | None, list[int] | None]:
    onsets: list[float] = []
    strings: list[int] = []
    frets: list[int] = []
    for note in notes:
        try:
            onset = float(note.get("t", note.get("time")))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(onset):
            continue
        onsets.append(onset)
        raw_string = note.get("string")
        raw_fret = note.get("fret")
        strings.append(0 if raw_string is None else int(raw_string))
        frets.append(0 if raw_fret is None else int(raw_fret))
    if not onsets:
        return [], None, None
    return onsets, strings, frets


def _diagnostic_grids(
    beats: Sequence[Mapping[str, Any]],
) -> tuple[list[float], list[float], list[float]]:
    beat_times: list[float] = []
    bar_times: list[float] = []
    previous_measure: int | None = None
    for beat in beats:
        try:
            time = float(beat.get("time", beat.get("t")))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(time):
            continue
        beat_times.append(time)
        try:
            measure = int(beat.get("measure", -1))
        except (TypeError, ValueError):
            measure = -1
        if measure >= 0 and measure != previous_measure:
            bar_times.append(time)
        if measure >= 0:
            previous_measure = measure
    eighth_times = set(beat_times)
    for first, second in zip(beat_times, beat_times[1:]):
        eighth_times.add((first + second) / 2.0)
    return beat_times, bar_times, sorted(eighth_times)


def build_qa_diagnostics(
    notes: Sequence[Mapping[str, Any]],
    beats: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build non-destructive ChartGenEval-style QA telemetry for a chart report.

    Computes the multi-grid phase alignment report and the reference-free
    tail/loop-collapse diagnostics from chart note onsets and the tracked
    beat grid (bar times are taken from measure changes, eighth times from
    beat midpoints). This never raises: any internal failure degrades to an
    ``error`` status payload so chart generation is never affected.

    Args:
        notes: Chart note mappings exposing ``t`` (or ``time``) plus optional
            ``string`` and ``fret`` coordinates.
        beats: Tracked beat mappings exposing ``time`` plus optional
            ``measure`` numbers (``-1`` marks pickups).

    Returns:
        A JSON-safe dict with ``diagnostics_version`` and, on success,
        ``phase_alignment`` and ``tail_metrics`` payloads.
    """
    try:
        onsets, strings, frets = _diagnostic_note_inputs(notes)
        beat_times, bar_times, eighth_times = _diagnostic_grids(beats)
        phase = estimate_multigrid_phase_offset_sec(
            onsets, bar_times, beat_times, eighth_times
        )
        tail = compute_chart_tail_diagnostics(
            onsets,
            strings=strings,
            frets=frets,
        )
        return {
            "diagnostics_version": QA_DIAGNOSTICS_VERSION,
            "phase_alignment": phase.as_dict(),
            "tail_metrics": tail,
        }
    except Exception as exc:
        return {
            "diagnostics_version": QA_DIAGNOSTICS_VERSION,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }
