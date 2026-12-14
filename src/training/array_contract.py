"""Shared bounded content checks for CRNN HDF5 feature/label pairs."""

from __future__ import annotations

import json
from typing import Any

import h5py
import numpy as np

from src.audio.crnn_features import (
    CQT_FLOOR_DB,
    N_BINS_CQT,
    HOP_LENGTH,
    SAMPLE_RATE,
)
from src.training.label_generator import NUM_FRETS, NUM_STRINGS, create_binary_targets

ARRAY_CONTRACT_VERSION = "crnn-log-cqt-binary-arrays-v2"
ARRAY_CHUNK_FRAMES = 4096
CQT_DB_EPSILON = 1e-4
REFERENCE_MAX_FRAMES = 200_000
REFERENCE_MAX_BYTES = 16 * 1024**2


def paired_array_names(handle: h5py.File) -> list[str]:
    """Require local feature/label groups and return all arrangement names."""
    for name in ("features", "labels"):
        if not isinstance(handle.get(name, getlink=True), h5py.HardLink):
            raise ValueError("Dataset requires local features and labels groups")
        if not isinstance(handle[name], h5py.Group):
            raise ValueError("Dataset requires features and labels groups")
    return sorted(set(handle["features"]) | set(handle["labels"]))


def local_array(group: h5py.Group, name: str) -> h5py.Dataset:
    """Reject indirection and externally backed datasets before reading arrays."""
    if not isinstance(group.get(name, getlink=True), h5py.HardLink):
        raise ValueError("Array must be a local dataset with a hard link")
    value = group[name]
    if not isinstance(value, h5py.Dataset) or value.is_virtual or value.external:
        raise ValueError("Array must be a local dataset without external storage")
    return value


def inspect_array_pair(
    features: h5py.Dataset, labels: h5py.Dataset, *, metadata_only: bool = False
) -> dict[str, Any]:
    """Check shape, dtype and every value in bounded frame chunks.

    Values must be finite max-reference CQT dB in [-80, 0], allowing 1e-4 dB
    numerical roundoff, and binary int8 occupancy labels. Valid silence is
    retained. These checks establish tensor integrity, not annotation truth.
    """
    frames = features.shape[0] if features.ndim else 0
    errors: list[str] = []
    coverage: dict[str, Any] = {
        "frames": int(frames),
        "silent_frames": 0,
        "active_cells": 0,
        "fret_counts": [0] * NUM_FRETS,
    }
    if not (
        features.ndim == 2
        and features.shape[1] == N_BINS_CQT
        and frames > 0
        and labels.shape == (frames, NUM_STRINGS, NUM_FRETS)
        and features.dtype == np.dtype(np.float32)
        and labels.dtype == np.dtype(np.int8)
    ):
        errors.append("invalid_array_schema")
    if not errors and not metadata_only:
        for start in range(0, frames, ARRAY_CHUNK_FRAMES):
            x = features[start : start + ARRAY_CHUNK_FRAMES]
            y = labels[start : start + ARRAY_CHUNK_FRAMES]
            if not np.isfinite(x).all():
                errors.append("nonfinite_features")
            elif (x < CQT_FLOOR_DB - CQT_DB_EPSILON).any() or (
                x > CQT_DB_EPSILON
            ).any():
                errors.append("features_outside_log_cqt_range")
            if not ((y == 0) | (y == 1)).all():
                errors.append("nonbinary_labels")
            if errors:
                break
            coverage["silent_frames"] += int((y.sum(axis=(1, 2)) == 0).sum())
            coverage["active_cells"] += int(y.sum())
            coverage["fret_counts"] = (
                np.asarray(coverage["fret_counts"]) + y.sum(axis=(0, 1))
            ).tolist()
    if not errors and not metadata_only and "reference_notes" in labels.attrs:
        errors.extend(inspect_reference_targets(labels))
    return {"errors": errors, "coverage": coverage}


def inspect_reference_targets(labels: h5py.Dataset) -> list[str]:
    """Require retained notes to reproduce occupancy and label accounting.

    This establishes internal consistency only. Array-only corpora may omit
    references; event consumers must still require them explicitly.
    """
    if labels.shape[0] > REFERENCE_MAX_FRAMES:
        return ["reference_frame_bound_exceeded"]
    try:
        raw = labels.attrs["reference_notes"]
        if not isinstance(raw, (str, bytes)) or len(raw) > REFERENCE_MAX_BYTES:
            return ["invalid_reference_notes"]
        notes = json.loads(raw)
        if not isinstance(notes, list):
            return ["invalid_reference_notes"]
        stored = json.loads(labels.attrs["label_report"])
        if not isinstance(stored, dict):
            return ["invalid_reference_accounting"]
        report: dict[str, Any] = {}
        targets = create_binary_targets(
            notes,
            int(labels.shape[0]),
            HOP_LENGTH / SAMPLE_RATE,
            window_start_seconds=stored.get("window_start_seconds", 0.0),
            report=report,
        )
        if (
            report["exclusions"]["invalid_note"]
            or report["exclusions"]["unsupported_fret"]
        ):
            return ["unadmitted_reference_notes"]
        if any(stored.get(key) != value for key, value in report.items()):
            return ["reference_accounting_mismatch"]
        for start in range(0, labels.shape[0], ARRAY_CHUNK_FRAMES):
            stop = start + ARRAY_CHUNK_FRAMES
            if not np.array_equal(targets[start:stop], labels[start:stop]):
                return ["reference_occupancy_mismatch"]
    except (KeyError, ValueError, TypeError, OSError, OverflowError):
        return ["invalid_reference_notes"]
    return []
