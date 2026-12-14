"""One-to-one event accounting for exposed detector development comparisons."""

from __future__ import annotations

from typing import Any
import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def matched_event_indices(
    predictions: list[dict[str, Any]],
    references: list[dict[str, Any]],
    *,
    tolerance: float = 0.05,
    require_string_fret: bool = False,
) -> set[int]:
    """Return maximum-cardinality matched prediction indices, breaking ties by time."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Matching tolerance must be finite and nonnegative")
    if not predictions or not references:
        return set()
    delta = np.abs(
        np.array([float(n["t"]) for n in predictions])[:, None]
        - np.array([float(n["t"]) for n in references])[None, :]
    )
    allowed = delta <= tolerance + 1e-12
    allowed &= (
        np.array([int(n["midi"]) for n in predictions])[:, None]
        == np.array([int(n["midi"]) for n in references])[None, :]
    )
    if require_string_fret:
        for key in ("string", "fret"):
            allowed &= (
                np.array([int(n[key]) for n in predictions])[:, None]
                == np.array([int(n[key]) for n in references])[None, :]
            )
    scale = (min(len(predictions), len(references)) + 1) * max(tolerance, 1e-9)
    costs = np.where(allowed, -1.0 + delta / scale, 0.0)
    rows, columns = linear_sum_assignment(costs)
    return {int(i) for i, j in zip(rows, columns) if allowed[i, j]}


def score_detector_events(
    predictions: list[dict[str, Any]], references: list[dict[str, Any]]
) -> dict[str, Any]:
    """Score every event at 25/50/100 ms, including extras and omissions."""
    result: dict[str, Any] = {
        "predictions": len(predictions),
        "references": len(references),
    }
    for ms in (25, 50, 100):
        for exact in (False, True):
            tp = len(
                matched_event_indices(
                    predictions,
                    references,
                    tolerance=ms / 1000,
                    require_string_fret=exact,
                )
            )
            prefix = "exact" if exact else "pitch"
            result[f"{prefix}{ms}"] = {
                "tp": tp,
                "fp": len(predictions) - tp,
                "fn": len(references) - tp,
                "f1": 2 * tp / max(1, len(predictions) + len(references)),
            }
    return result


def compare_filter_retention(
    original: list[dict[str, Any]],
    filtered: list[dict[str, Any]],
    references: list[dict[str, Any]],
) -> dict[str, int]:
    """Separate matched-note losses from removed unmatched predictions.

    A reference mismatch is not proof of an audible echo; it is reported as
    unmatched. Inputs must retain original attack/pitch identities when filtering.
    """
    from collections import Counter

    remaining = Counter((float(n["t"]), int(n["midi"])) for n in filtered)
    kept: set[int] = set()
    for index, note in enumerate(original):
        key = (float(note["t"]), int(note["midi"]))
        if remaining[key]:
            kept.add(index)
            remaining[key] -= 1
    matches = matched_event_indices(original, references)
    return {
        "matched_preserved": len(matches & kept),
        "matched_removed": len(matches - kept),
        "unmatched_retained": len(kept - matches),
        "unmatched_removed": len(set(range(len(original))) - kept - matches),
    }


def evaluate_paired_promotion(
    rows: list[dict[str, Any]], *, seed: int = 1052026
) -> dict[str, Any]:
    """Apply the preregistered song-level promotion gates without tuning a model.

    Each row contains artist_key, baseline/candidate scores, and invalid_events.
    Scores use the pitch50/exact50 F1 schema from score_detector_events.
    Twelve independent artists are required even when every observed gain is positive.
    """
    if not rows:
        return {"passed": False, "reason": "no_fresh_scores", "songs": 0}
    exact_delta = np.array(
        [
            r["candidate"]["exact50"]["f1"] - r["baseline"]["exact50"]["f1"]
            for r in rows
        ],
        dtype=float,
    )
    pitch_delta = np.array(
        [
            r["candidate"]["pitch50"]["f1"] - r["baseline"]["pitch50"]["f1"]
            for r in rows
        ],
        dtype=float,
    )
    if not np.isfinite(exact_delta).all() or not np.isfinite(pitch_delta).all():
        raise ValueError("Promotion metrics must be finite")
    artist_count = len({r["artist_key"] for r in rows if r.get("artist_key")})
    samples = np.random.default_rng(seed).choice(exact_delta, size=(10000, len(rows)))
    lower, upper = np.quantile(samples.mean(axis=1), [0.025, 0.975])
    gates = {
        "independent_fresh_artists": len(rows) >= 12 and artist_count == len(rows),
        "positive_exact_gain": float(exact_delta.mean()) > 0,
        "positive_bootstrap_lower_bound": float(lower) > 0,
        "pitch_noninferiority": float(pitch_delta.mean()) >= -0.005,
        "individual_exact_noninferiority": float(exact_delta.min()) >= -0.05,
        "valid_notes": all(int(r["invalid_events"]) == 0 for r in rows),
    }
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "songs": len(rows),
        "artists": artist_count,
        "mean_exact50_delta": float(exact_delta.mean()),
        "mean_pitch50_delta": float(pitch_delta.mean()),
        "exact50_bootstrap_95ci": [float(lower), float(upper)],
        "seed": seed,
        "resamples": 10000,
    }
