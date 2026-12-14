"""Reference-based before/after measurement for bounded QA windows."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any

import torch

from src.models.chart import CanonicalNote, normalize_note_coordinates
from src.training.label_generator import create_binary_targets
from src.training.metrics import evaluate_song_tablature
from src.training.event_metrics import evaluate_note_events, EVENT_METRIC_VERSION


def window_notes(
    notes: list[dict[str, Any]], start: float, duration: float
) -> list[dict[str, Any]]:
    """Clip canonical notes to an explicit window and return local timestamps."""
    if (
        not math.isfinite(start)
        or start < 0
        or not math.isfinite(duration)
        or duration <= 0
        or not math.isfinite(start + duration)
    ):
        raise ValueError(
            "Window must have finite nonnegative start and positive duration"
        )
    result = []
    end = start + duration
    for value in notes:
        note = CanonicalNote.model_validate(value)
        if note.d == 0:
            if not start <= note.t < end:
                continue
            onset, offset = note.t, note.t
        else:
            onset, offset = max(start, note.t), min(end, note.t + note.d)
            if offset <= onset:
                continue
        result.append(
            {
                **normalize_note_coordinates(value),
                "time": onset - start,
                "sus": offset - onset,
                "string": note.string,
                "fret": note.fret,
            }
        )
    return result


def compare_qa_quality(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    reference: list[dict[str, Any]],
    duration: float,
) -> dict[str, Any]:
    """Compare notes whose onsets are already known in local window coordinates."""
    return _compare_qa_quality(before, after, reference, duration)


def compare_qa_window_quality(
    before: list[dict[str, Any]],
    after_local: list[dict[str, Any]],
    reference: list[dict[str, Any]],
    start: float,
    duration: float,
) -> dict[str, Any]:
    """Compare full-source notes with a QA response expressed in crop coordinates.

    Sustains crossing the left boundary remain frame context but never become
    reference or baseline onsets. Without stable event identities, a response
    at zero with carry-in context cannot prove a new onset or an improvement.
    """
    before_local = window_notes(before, start, duration)
    reference_local = window_notes(reference, start, duration)
    end = start + duration

    def source_events(notes: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        events = []
        carry_in = 0
        for value in notes:
            note = CanonicalNote.model_validate(value)
            if note.t < start < note.t + note.d:
                carry_in += 1
            if start <= note.t < end:
                events.append(
                    {**normalize_note_coordinates(value), "time": note.t - start}
                )
        return events, carry_in

    before_events, before_carry = source_events(before)
    reference_events, reference_carry = source_events(reference)
    result = _compare_qa_quality(
        before_local,
        after_local,
        reference_local,
        duration,
        before_events=before_events,
        reference_events=reference_events,
    )
    boundary_events = sum(
        CanonicalNote.model_validate(note).t == 0 for note in after_local
    )
    ambiguous = boundary_events if before_carry or reference_carry else 0
    result["comparison_version"] = "qa-source-window-comparison-v1"
    result["window_onset_evidence"] = {
        "start_seconds": start,
        "end_seconds": end,
        "interval": "half-open",
        "before_carry_in_notes": before_carry,
        "reference_carry_in_notes": reference_carry,
        "ambiguous_after_boundary_events": ambiguous,
        "after_onset_scores_provisional": bool(ambiguous),
    }
    if ambiguous:
        result["improved_without_measured_regression"] = False
    return result


def _compare_qa_quality(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    reference: list[dict[str, Any]],
    duration: float,
    *,
    before_events: list[dict[str, Any]] | None = None,
    reference_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    before, after, reference = [
        window_notes(notes, 0, duration) for notes in (before, after, reference)
    ]
    frames = math.ceil(duration / (512 / 22050))
    reference_report: dict[str, Any] = {}
    ref_inputs: list[dict[str, Any] | CanonicalNote] = list(reference)
    targets = create_binary_targets(
        ref_inputs, frames, 512 / 22050, report=reference_report
    )
    results: dict[str, Any] = {
        "comparison_version": "qa-event-comparison-v2",
        "event_metric_version": EVENT_METRIC_VERSION,
    }
    for name, notes in (("before", before), ("after", after)):
        pred_inputs: list[dict[str, Any] | CanonicalNote] = list(notes)
        prediction = create_binary_targets(pred_inputs, frames, 512 / 22050)
        frame_metrics = evaluate_song_tablature(
            name, torch.from_numpy(prediction), torch.from_numpy(targets)
        ).model_dump()
        results[name] = {
            "frame_metrics": frame_metrics,
            "event_metrics": evaluate_note_events(
                before_events
                if name == "before" and before_events is not None
                else notes,
                reference_events if reference_events is not None else reference,
                end_time=duration,
            ),
        }

    def identities(
        notes_list: list[dict[str, Any]],
    ) -> Counter[tuple[float, float, int, int]]:
        return Counter(
            (round(n["time"], 4), round(n["sus"], 4), n["string"], n["fret"])
            for n in notes_list
        )

    original, corrected = identities(before), identities(after)
    results["added_events"] = sum((corrected - original).values())
    results["removed_events"] = sum((original - corrected).values())

    def selected(name: str) -> dict[str, float]:
        frame = results[name]["frame_metrics"]
        events = results[name]["event_metrics"]["scores_by_tolerance_ms"]["50"]
        return {
            "frame_string_fret_f1": float(frame["string_fret_f1"]),
            "event_onset_f1": float(events["f1"]),
            "event_false_additions_count": float(events["false_additions_count"]),
            "event_missed_reference_rate": float(events["missed_reference_rate"]),
            "frame_playability_violation_rate": float(
                frame["playability_violation_rate"]
            ),
        }

    first, second = selected("before"), selected("after")
    delta = {key: second[key] - first[key] for key in first}
    results["delta"] = delta
    results["reference_label_report"] = reference_report
    results["improved_without_measured_regression"] = (
        (delta["frame_string_fret_f1"] > 0 or delta["event_onset_f1"] > 0)
        and all(delta[key] >= 0 for key in ("frame_string_fret_f1", "event_onset_f1"))
        and all(
            delta[key] <= 0
            for key in (
                "event_false_additions_count",
                "event_missed_reference_rate",
                "frame_playability_violation_rate",
            )
        )
    )
    return results
