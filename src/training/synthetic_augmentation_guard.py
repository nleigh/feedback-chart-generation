"""Split-isolation guardrails for synthetic Tab->Audio rare-articulation augmentation.

T-R26-7 (``arXiv:2510.21872`` / ``arXiv:2610.36786``) permits offline
controllable Tab->Audio synthesis (GuitarFlow / latent flow matching) from
verified ``.gp5``/XML passages for rare articulations with fewer than 200
clean real examples (``pinch_harmonic``, ``pre_bend_release``, ``tap``).
Synthetic audio is strictly minority-class *training* augmentation and must
never become validation, test, or holdout ground truth.

Corpus manifests tag synthesized rows via
:data:`SYNTHETIC_AUGMENTATION_KEY`; :func:`guard_synthetic_split_isolation`
enforces the isolation contract before any training or evaluation run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

RARE_ARTICULATION_TECHNIQUES = ("pinch_harmonic", "pre_bend_release", "tap")
RARE_EXAMPLE_THRESHOLD = 200
SYNTHETIC_AUGMENTATION_KEY = "synthetic_augmentation"
SYNTHETIC_SOURCE_TAG = "tab_to_audio_flow_matching"
TRAIN_ONLY_SPLITS = frozenset({"train", "training", "train_augment", "augment"})
EVALUATION_SPLITS = frozenset({"val", "validation", "holdout", "test", "eval"})


def _parse_bool_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"", "0", "false", "no", "off", "none"}:
            return False
        return True
    return bool(value)


def needs_synthetic_augmentation(
    real_example_count: int,
    *,
    threshold: int = RARE_EXAMPLE_THRESHOLD,
) -> bool:
    """Report whether a technique falls below the clean-real-example threshold."""
    return int(real_example_count) < int(threshold)


def is_synthetic_augmentation(row: Mapping[str, Any]) -> bool:
    """Return whether a corpus row is tagged as synthetic augmentation."""
    if _parse_bool_flag(row.get(SYNTHETIC_AUGMENTATION_KEY, False)):
        return True
    return str(row.get("source", "")).strip().lower() == SYNTHETIC_SOURCE_TAG


def tag_synthetic_augmentation(row: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``row`` tagged as synthetic Tab->Audio augmentation."""
    out = dict(row)
    out[SYNTHETIC_AUGMENTATION_KEY] = True
    out.setdefault("source", SYNTHETIC_SOURCE_TAG)
    return out


def guard_synthetic_split_isolation(
    rows_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, int]:
    """Enforce that synthetic augmentation only appears in training splits."""
    counts: dict[str, int] = {}
    offenders: list[str] = []
    for split, rows in rows_by_split.items():
        synthetic_count = sum(1 for row in rows if is_synthetic_augmentation(row))
        counts[split] = synthetic_count
        if split.strip().lower() not in TRAIN_ONLY_SPLITS and synthetic_count > 0:
            offenders.append(f"{split}={synthetic_count}")
    if offenders:
        raise ValueError(
            "Synthetic Tab->Audio augmentation must never enter validation, "
            "test, or holdout splits; offenders: " + ", ".join(sorted(offenders))
        )
    return counts


def guard_flat_manifest_synthetic_isolation(
    manifest: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Group a flat corpus manifest by ``row['split']`` and enforce isolation."""
    by_split: dict[str, list[Mapping[str, Any]]] = {}
    for row in manifest:
        split = str(row.get("split", "unknown"))
        by_split.setdefault(split, []).append(row)
    return guard_synthetic_split_isolation(by_split)
