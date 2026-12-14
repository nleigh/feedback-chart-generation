"""Training-only attack exposure under the actual unaugmented epoch plan."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from src.training.augmentation import CRNNDataset


def audit_attack_exposure(
    dataset: CRNNDataset, training_names: set[str]
) -> dict[str, Any]:
    """Count overlap and balancing without loading features or augmenting targets.

    The caller must independently admit the training membership and source data.
    This verifies complete target coverage and reports the deterministic epoch
    plan, not realized gradients or an empirically calibrated loss weight.
    """
    if (
        not training_names
        or dataset.dataset_names != training_names
        or set(dataset._attack_targets) != training_names
        or not dataset.include_attack_targets
        or not dataset.cover_training_tails
        or dataset.complete_coverage
    ):
        raise ValueError("Require explicit training-only complete attack coverage")
    entries = dataset.indices
    if not entries or len(entries) != len(set(entries)):
        raise ValueError("Training windows must be nonempty and unique")
    active, silent = dataset.active_indices, dataset.silent_indices
    if Counter(active + silent) != Counter(entries):
        raise ValueError("Activity partitions must match the training index")
    repetitions: Counter[tuple[str, int, int]] = Counter()
    if dataset.balance and active and silent:
        count = max(len(active), len(silent))
        for group in (active, silent):
            for index, entry in enumerate(group):
                repetitions[entry] = count // len(group) + int(
                    index < count % len(group)
                )
    else:
        repetitions.update(entries)
    records: dict[str, Any] = {}
    for name in sorted(training_names):
        targets = dataset._attack_targets[name]
        if (
            targets.ndim != 3
            or targets.shape[1:] != (6, 20)
            or not len(targets)
            or not np.all((targets == 0) | (targets == 1))
        ):
            raise ValueError("Invalid binary string/fret attack targets")
        covered = np.zeros(len(targets), dtype=bool)
        positive_exposures = cell_exposures = examples = 0
        for (record, start, end), repeat in repetitions.items():
            if record != name:
                continue
            if (
                isinstance(start, bool)
                or isinstance(end, bool)
                or not isinstance(start, int)
                or not isinstance(end, int)
                or not 0 <= start < end <= len(targets)
                or end - start != dataset.sequence_length
            ):
                raise ValueError("Invalid full training window")
            covered[start:end] = True
            window = targets[start:end]
            positive_exposures += int(window.sum()) * repeat
            cell_exposures += int(window.size) * repeat
            examples += repeat
        if not covered.all():
            raise ValueError("Training index leaves frames uncovered")
        records[name] = {
            "frames": len(targets),
            "unique_positive_cells": int(targets.sum()),
            "unique_cells": int(targets.size),
            "epoch_examples": examples,
            "epoch_positive_exposures": positive_exposures,
            "epoch_cell_exposures": cell_exposures,
        }
    if any(name not in training_names for name, _, _ in entries):
        raise ValueError("Window references undeclared training recording")
    totals = {
        key: sum(row[key] for row in records.values())
        for key in next(iter(records.values()))
    }
    if totals["epoch_examples"] != len(dataset):
        raise ValueError("Exposure count differs from sampler epoch length")
    positive = totals["epoch_positive_exposures"]
    negative = totals["epoch_cell_exposures"] - positive
    if positive <= 0 or negative <= 0:
        raise ValueError("Weight derivation requires positive and negative examples")
    return {
        "version": "complete-training-attack-exposure-v1",
        "scope": "training_only_preaugmentation_epoch_plan",
        "qualified": False,
        "training_recordings": sorted(training_names),
        "sampling_plan": dataset.sampling_plan,
        "records": records,
        "totals": totals,
        "inverse_frequency_weight": negative / positive,
    }
