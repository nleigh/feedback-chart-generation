"""Private frozen training snapshots for bounded recorded-data memorization gates."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
from typing import Any

import h5py
import numpy as np

from src.training.array_contract import (
    CQT_DB_EPSILON,
    inspect_array_pair,
    local_array,
    paired_array_names,
)
from src.training.training_admission import admit_training_manifest

INPUT_VERSION = "frozen-training-prefix-windows-v1"


def _copy_bounded(source: Path, destination: Path, limit: int) -> None:
    count = 0
    with source.open("rb") as stream, destination.open("xb") as output:
        while chunk := stream.read(1024 * 1024):
            count += len(chunk)
            if count > limit:
                raise ValueError("Overfit snapshot exceeds byte budget")
            output.write(chunk)


def load_recorded_windows(
    h5_path: Path,
    manifest_path: Path,
    *,
    num_windows: int = 2,
    sequence_length: int = 80,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Admit private bytes and read prefixes of sorted training arrangements only.

    Selection never examines validation/test tensors or optimizes window choice.
    Short arrangements fail rather than being padded or silently substituted.
    """
    for value, lower, upper in ((num_windows, 1, 8), (sequence_length, 11, 512)):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not lower <= value <= upper
        ):
            raise ValueError("Recorded window count/length exceeds supported bounds")
    with tempfile.TemporaryDirectory(prefix="crnn-overfit-input-") as directory:
        root = Path(directory)
        dataset, frozen = root / "corpus.h5", root / "manifest.json"
        _copy_bounded(h5_path, dataset, 2 * 1024**3)
        _copy_bounded(manifest_path, frozen, 16 * 1024**2)
        manifest = admit_training_manifest(dataset, frozen)
        names = sorted(manifest["splits"]["train"])
        if len(names) < num_windows:
            raise ValueError(
                "Insufficient training arrangements for fixed window count"
            )
        features, labels, windows = [], [], []
        with h5py.File(dataset, "r") as handle:
            paired_array_names(handle)
            for name in names[:num_windows]:
                x = local_array(handle["features"], name)
                y = local_array(handle["labels"], name)
                if inspect_array_pair(x, y, metadata_only=True)["errors"]:
                    raise ValueError("Invalid recorded array schema")
                if x.shape[0] < sequence_length:
                    raise ValueError(
                        "Training arrangement shorter than requested window"
                    )
                feature = np.ascontiguousarray(x[:sequence_length])
                label = np.ascontiguousarray(y[:sequence_length])
                if (
                    not np.isfinite(feature).all()
                    or (feature < -80 - CQT_DB_EPSILON).any()
                    or (feature > CQT_DB_EPSILON).any()
                    or not ((label == 0) | (label == 1)).all()
                ):
                    raise ValueError("Invalid recorded window values")
                features.append(feature)
                labels.append(label.astype(np.float32))
                windows.append(
                    {
                        "arrangement": name,
                        "split": "train",
                        "start_frame": 0,
                        "end_frame": sequence_length,
                        "source": manifest["records"][name]["source"],
                        "feature_float32_sha256": hashlib.sha256(
                            feature.tobytes()
                        ).hexdigest(),
                        "label_int8_sha256": hashlib.sha256(
                            label.tobytes()
                        ).hexdigest(),
                        "active_cells": int(label.sum()),
                    }
                )
        x_batch, y_batch = np.stack(features), np.stack(labels)
        if not y_batch.any():
            raise ValueError("Fixed training windows contain no positive notes")
        return (
            x_batch,
            y_batch,
            {
                "input_version": INPUT_VERSION,
                "mode": "recorded_training",
                "dataset_sha256": manifest["dataset_sha256"],
                "manifest_sha256": manifest["manifest_sha256"],
                "selection": "prefix of each lexicographically first training arrangement",
                "windows": windows,
                "feature_tensor_sha256": hashlib.sha256(x_batch.tobytes()).hexdigest(),
                "label_tensor_sha256": hashlib.sha256(y_batch.tobytes()).hexdigest(),
                "tensor_layout": "C-contiguous float32; features windows/frames/bins, labels windows/frames/string/fret",
                "quality_qualified": False,
            },
        )
