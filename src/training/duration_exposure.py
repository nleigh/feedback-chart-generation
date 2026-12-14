"""Derive duration weights from the admitted training dataset's epoch exposure."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from typing import Any

import h5py
import numpy as np

from src.models.chart import CanonicalNote
from src.models.crnn_contract import file_sha256
from src.training.array_contract import local_array
from src.training.augmentation import CRNNDataset
from src.training.duration_weighting import (
    DURATION_BUCKETS,
    DURATION_WEIGHT_VERSION,
    create_duration_weight_targets,
    derive_duration_weights,
)
from src.training.label_generator import create_binary_targets


def configure_duration_weights(
    dataset: CRNNDataset, training_names: set[str]
) -> dict[str, Any]:
    """Audit labels only, then install source-bound full-recording weight maps.

    The caller must admit the corpus and split manifest first. Every full epoch
    window, including balanced cycling, contributes its actual multiplicity.
    Validation and test membership cannot be included in this dataset.
    """
    if (
        not training_names
        or dataset.dataset_names != training_names
        or dataset._selected_recordings != training_names
        or not dataset.cover_training_tails
        or dataset.complete_coverage
        or dataset.auxiliary_role != "note_start"
        or dataset.duration_weights is not None
    ):
        raise ValueError("Require fresh admitted training-only duration coverage")
    digest = file_sha256(dataset.h5_path)
    entries = dataset.indices
    if not entries or len(entries) != len(set(entries)):
        raise ValueError("Require unique complete training windows")
    active, silent = dataset.active_indices, dataset.silent_indices
    if Counter(active + silent) != Counter(entries):
        raise ValueError("Duration sampling partitions differ")
    repetitions: Counter = Counter()
    if dataset.balance and active and silent:
        size = max(len(active), len(silent))
        for group in (active, silent):
            repetitions.update(group[i % len(group)] for i in range(size))
    else:
        repetitions.update(entries)
    if sum(repetitions.values()) != len(dataset):
        raise ValueError("Duration epoch exposure differs")
    event_counts = [0, 0, 0]
    exposures = [0.0, 0.0, 0.0]
    records = {}
    notes_by_record = {}
    frames_by_record = {}
    with h5py.File(dataset.h5_path, "r") as corpus:
        for name in sorted(training_names):
            labels = local_array(corpus["labels"], name)
            notes = [
                CanonicalNote.model_validate(n)
                for n in json.loads(labels.attrs["reference_notes"])
            ]
            groups: list[list[CanonicalNote]] = [[], [], []]
            for note in notes:
                groups[0 if note.d < 0.25 else 1 if note.d < 1 else 2].append(note)
            masks = []
            for group in groups:
                report: dict = {}
                masks.append(
                    create_binary_targets(
                        group, len(labels), 512 / 22050, report=report
                    )
                )
                if report["excluded_notes"]:
                    raise ValueError(
                        "Duration exposure contains excluded reference events"
                    )
            mask = np.stack(masks)
            truth = labels[:]
            if not np.array_equal(mask.max(axis=0), truth):
                raise ValueError("Duration references differ from occupancy")
            visits = np.zeros(len(labels), dtype=np.int64)
            for (record, lo, hi), repeat in repetitions.items():
                if record == name:
                    if (
                        not 0 <= lo < hi <= len(labels)
                        or hi - lo != dataset.sequence_length
                    ):
                        raise ValueError("Invalid duration training window")
                    visits[lo:hi] += repeat
            if not np.all(visits > 0):
                raise ValueError("Duration windows leave uncovered frames")
            fractional = mask / np.maximum(mask.sum(axis=0), 1)
            mass = (fractional * visits[None, :, None, None]).sum(axis=(1, 2, 3))
            if not np.isclose(
                mass.sum(), (truth * visits[:, None, None]).sum(), atol=1e-8, rtol=0
            ):
                raise ValueError("Duration exposure does not reconcile")
            for i in range(3):
                event_counts[i] += len(groups[i])
                exposures[i] += float(mass[i])
            records[name] = {
                "frames": len(labels),
                "event_counts": [len(g) for g in groups],
                "positive_exposures": mass.tolist(),
            }
            notes_by_record[name] = notes
            frames_by_record[name] = len(labels)
    weights = derive_duration_weights(event_counts, exposures)
    maps = {
        name: create_duration_weight_targets(
            notes_by_record[name], frames_by_record[name], 512 / 22050, weights
        )
        for name in sorted(training_names)
    }
    if file_sha256(dataset.h5_path) != digest:
        raise ValueError("Duration corpus changed during derivation")
    result = {
        "version": DURATION_WEIGHT_VERSION,
        "scope": "training_only_preaugmentation_epoch_exposure",
        "dataset_sha256": digest,
        "training_recordings": sorted(training_names),
        "sampling_plan": dataset.sampling_plan,
        "buckets": list(DURATION_BUCKETS),
        "event_counts": event_counts,
        "positive_exposures": exposures,
        "weights": list(weights),
        "records": records,
        "weight_map_sha256": {
            name: hashlib.sha256(array.tobytes(order="C")).hexdigest()
            for name, array in maps.items()
        },
        "normalization": "square-root-event-share-over-exposure-share; scaled-and-clipped-[0.25,4]; exposure-weighted-mean-one",
    }
    dataset.augmentation_policy["duration_fret_alignment"] = (
        "joint-occupancy-duration-shift-v1"
    )
    dataset.duration_weights = weights
    dataset._duration_targets = maps
    dataset.duration_target_report = result
    return result
