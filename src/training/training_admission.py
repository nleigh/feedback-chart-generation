"""Frozen source admission and checkpoint-bound development-source evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.models.crnn_contract import file_sha256
from src.training.evaluation_manifest import verify_manifest


def admit_training_manifest(
    h5_path: str | Path, manifest_path: str | Path | None
) -> dict[str, Any]:
    """Require a verified frozen split with nonempty train, validation and test sets."""
    if manifest_path is None:
        raise ValueError(
            "Training requires a frozen evaluation manifest; filename-derived splits are unsupported"
        )
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    verify_manifest(h5_path, manifest)
    if any(not manifest["splits"][key] for key in ("train", "val", "test")):
        raise ValueError(
            "Training requires nonempty source-disjoint train/val/test splits"
        )
    for row in manifest["records"].values():
        identity = row["source"].get("recording_sha256")
        if (
            not isinstance(identity, str)
            or len(identity) != 64
            or any(c not in "0123456789abcdef" for c in identity)
        ):
            raise ValueError("Training requires explicit recording_sha256 evidence")
    return manifest


def checkpoint_source_evidence(
    manifest: dict[str, Any], checkpoint: str | Path
) -> dict[str, Any]:
    """Bind all fitting and model-selection sources to a saved checkpoint identity."""
    development_names = manifest["splits"]["train"] + manifest["splits"]["val"]
    sources = [manifest["records"][name]["source"] for name in development_names]
    return {
        "schema_version": "crnn-training-sources-v1",
        "checkpoint_sha256": file_sha256(checkpoint),
        "dataset_sha256": manifest["dataset_sha256"],
        "evaluation_manifest_sha256": manifest["manifest_sha256"],
        "development_splits": ["train", "val"],
        "exposure_scope": "all configured fitting and validation sources, including verification runs",
        "source_sha256": sorted({source["source_sha256"] for source in sources}),
        "recording_sha256": sorted({source["recording_sha256"] for source in sources}),
        "arrangements_by_split": {
            key: manifest["splits"][key] for key in ("train", "val")
        },
    }
