"""Partition predicted activity during reference silence by frame context."""

from __future__ import annotations

import numpy as np


def profile_silent_activity(reference_active: np.ndarray, selected: np.ndarray) -> dict:
    """Count a silent-frame subset by distance to the nearest active frame.

    Distances are discrete frame-index differences, not acoustic silence or
    continuous note-boundary measurements. Equidistant frames use the preceding
    reference frame. Every selected frame contributes to exactly one bucket.
    """
    if (
        reference_active.ndim != 1
        or selected.shape != reference_active.shape
        or reference_active.dtype != np.bool_
        or selected.dtype != np.bool_
        or np.any(reference_active & selected)
    ):
        raise ValueError("Require equal boolean vectors selecting reference silence")
    positions = np.flatnonzero(selected)
    active = np.flatnonzero(reference_active)
    buckets = {
        f"{side}:{distance}": 0
        for side in ("before_reference", "after_reference")
        for distance in ("1-2_frames", "3-10_frames", "over_10_frames")
    }
    buckets["no_reference_activity"] = 0
    for position in positions:
        if not len(active):
            buckets["no_reference_activity"] += 1
            continue
        index = np.searchsorted(active, position)
        previous = position - active[index - 1] if index else np.inf
        following = active[index] - position if index < len(active) else np.inf
        side = "after_reference" if previous <= following else "before_reference"
        distance = min(previous, following)
        band = (
            "1-2_frames"
            if distance <= 2
            else "3-10_frames"
            if distance <= 10
            else "over_10_frames"
        )
        buckets[f"{side}:{band}"] += 1
    edges = np.diff(np.r_[False, selected, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return {
        "selected_frames": int(selected.sum()),
        "buckets": buckets,
        "contiguous_runs": len(starts),
        "longest_run_frames": int(max(ends - starts, default=0)),
    }


def compare_silent_activity(
    reference: np.ndarray, control: np.ndarray, candidate: np.ndarray
) -> dict:
    """Retain gained, resolved and shared false-active reference-silent frames."""
    arrays = (reference, control, candidate)
    if (
        reference.ndim != 3
        or reference.shape[1:] != (6, 20)
        or any(
            a.shape != reference.shape or not np.isin(a, [0, 1]).all() for a in arrays
        )
    ):
        raise ValueError("Require matching binary (frames, 6, 20) arrays")
    ref_active, base_active, new_active = [np.any(a, axis=(1, 2)) for a in arrays]
    masks = {
        "control": base_active & ~ref_active,
        "candidate": new_active & ~ref_active,
        "candidate_only": new_active & ~base_active & ~ref_active,
        "control_only": base_active & ~new_active & ~ref_active,
        "shared": base_active & new_active & ~ref_active,
    }
    return {
        "reference_silent_frames": int((~ref_active).sum()),
        "populations": {
            name: profile_silent_activity(ref_active, mask)
            for name, mask in masks.items()
        },
    }
