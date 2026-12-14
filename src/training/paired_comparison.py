from __future__ import annotations

import hashlib
import json
import math
from typing import Any, cast

import numpy as np


def plan_digest(plan: dict[str, Any]) -> str:
    """Return the canonical identity of a declared comparison plan."""
    return hashlib.sha256(
        json.dumps(
            plan, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _number(value: Any, name: str, lower: float, upper: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not lower <= value <= upper
    ):
        raise ValueError(f"Invalid {name}.")
    return float(value)


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty identifier.")
    return value


def _summary(rows: list[dict[str, Any]], samples: int, seed: int) -> dict[str, Any]:
    songs: dict[str, list[tuple[float, float]]] = {}
    for row in rows:
        songs.setdefault(row["song_id"], []).append((row["baseline"], row["candidate"]))
    values = np.array([np.mean(songs[key], axis=0) for key in sorted(songs)])
    differences = values[:, 1] - values[:, 0]
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    for index in range(samples):
        means[index] = rng.choice(differences, size=len(differences)).mean()
    return {
        "songs": len(songs),
        "excerpts": len(rows),
        "baseline_mean": float(values[:, 0].mean()),
        "candidate_mean": float(values[:, 1].mean()),
        "delta": float(differences.mean()),
        "delta_ci95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def compare_paired_results(
    plan: dict[str, Any], results: dict[str, Any]
) -> dict[str, Any]:
    """Score complete frozen pairs with song-clustered bootstrap uncertainty.

    Consumes externally scored F1 values, not predictions. The statistical gate
    is insufficient for production promotion or proof of reference independence.
    """
    if plan.get("schema") != "paired-comparison-v1":
        raise ValueError("Unsupported comparison plan.")
    for key in ("metric", "baseline_id", "candidate_id"):
        _text(plan.get(key))
    if plan["baseline_id"] == plan["candidate_id"]:
        raise ValueError("Comparison identities must differ.")
    for key in ("reference_sha256", "scorer_sha256", "held_constant_sha256"):
        value = plan.get(key)
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)
        ):
            raise ValueError(f"Invalid {key}.")
    samples = plan.get("bootstrap_samples")
    minimum = plan.get("minimum_songs")
    seed = plan.get("seed")
    for value, name, low, high in (
        (samples, "bootstrap_samples", 1000, 100000),
        (minimum, "minimum_songs", 2, 1000000),
        (seed, "seed", 0, 2**32 - 1),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not low <= value <= high
        ):
            raise ValueError(f"Invalid {name}.")
    samples, seed = cast(int, samples), cast(int, seed)
    gain = _number(plan.get("minimum_gain"), "minimum_gain", 0, 1)
    margins = plan.get("subgroup_margins")
    if not isinstance(margins, dict):
        raise ValueError("Declare subgroup margins explicitly.")
    for group, margin in margins.items():
        _text(group)
        _number(margin, "subgroup margin", 0, 1)
    members = plan.get("members")
    if not isinstance(members, list) or not members:
        raise ValueError("Declare nonempty comparison membership.")
    membership = {}
    for member in members:
        if not isinstance(member, dict):
            raise ValueError("Invalid member.")
        identifier = _text(member.get("recording_id"))
        _text(member.get("song_id"))
        groups = member.get("groups")
        if (
            identifier in membership
            or not isinstance(groups, list)
            or any(
                not isinstance(group, str) or group not in margins for group in groups
            )
            or len(groups) != len(set(groups))
        ):
            raise ValueError("Duplicate membership or undeclared subgroup.")
        membership[identifier] = member
    identity = plan_digest(plan)
    if results.get("plan_sha256") != identity:
        raise ValueError("Results do not match the frozen plan.")
    rows = results.get("rows")
    if not isinstance(rows, list):
        raise ValueError("Expected paired result rows.")
    scored = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid result row.")
        identifier = _text(row.get("recording_id"))
        if identifier not in membership or identifier in seen:
            raise ValueError("Unexpected or duplicate result recording.")
        seen.add(identifier)
        scored.append(
            {
                **membership[identifier],
                "baseline": _number(row.get("baseline"), "baseline F1", 0, 1),
                "candidate": _number(row.get("candidate"), "candidate F1", 0, 1),
            }
        )
    if seen != set(membership):
        raise ValueError("Missing pairs; failed runs must not be silently excluded.")
    scored.sort(key=lambda row: row["recording_id"])
    aggregate = _summary(scored, samples, seed)
    reasons = []
    if aggregate["songs"] < minimum:
        reasons.append("insufficient_independent_songs")
    if aggregate["delta"] < gain:
        reasons.append("minimum_gain_not_met")
    if aggregate["delta_ci95"][0] <= 0:
        reasons.append("positive_paired_improvement_not_established")
    subgroups = {}
    for group, margin in sorted(margins.items()):
        subset = [row for row in scored if group in row["groups"]]
        if not subset:
            reasons.append(f"{group}:missing_subgroup")
            continue
        summary = _summary(subset, samples, seed)
        subgroups[group] = summary
        if summary["songs"] < minimum:
            reasons.append(f"{group}:insufficient_independent_songs")
        if summary["delta_ci95"][0] < -margin:
            reasons.append(f"{group}:non_regression_not_established")
    return {
        "schema": "paired-comparison-result-v1",
        "plan_sha256": identity,
        "metric": plan["metric"],
        "baseline_id": plan["baseline_id"],
        "candidate_id": plan["candidate_id"],
        "aggregate": aggregate,
        "subgroups": subgroups,
        "statistical_gate_passed": not reasons,
        "reasons": reasons,
        "production_promotion": False,
        "rows": scored,
    }
