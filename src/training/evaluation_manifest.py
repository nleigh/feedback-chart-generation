"""Auditable dataset admission and source-disjoint evaluation manifests."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
from typing import Any

import h5py

from src.audio.crnn_features import FEATURE_VERSION, HOP_LENGTH, SAMPLE_RATE
from src.models.crnn_contract import canonical_sha256, file_sha256
from src.training.label_generator import LABEL_CONTRACT_VERSION
from src.training.model_domain import MODEL_DOMAIN_VERSION, model_domain_errors
from src.training.array_contract import (
    ARRAY_CONTRACT_VERSION,
    inspect_array_pair,
    local_array,
    paired_array_names,
)

MANIFEST_VERSION = "crnn-evaluation-manifest-v4"


def _label_admission_errors(report: dict[str, Any]) -> list[str]:
    counts = [
        report.get(key)
        for key in ("input_notes", "labeled_notes", "clipped_notes", "excluded_notes")
    ]
    exclusions = report.get("exclusions")
    if not isinstance(exclusions, dict) or set(exclusions) != {
        "invalid_note",
        "unsupported_fret",
        "outside_window",
    }:
        return ["invalid_label_accounting"]
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in [*counts, *exclusions.values()]
    ):
        return ["invalid_label_accounting"]
    inputs, labeled, clipped, excluded = counts
    if (
        labeled + excluded != inputs
        or clipped > labeled
        or sum(exclusions.values()) != excluded
    ):
        return ["invalid_label_accounting"]
    return (
        ["unadmitted_reference_loss"]
        if (exclusions["invalid_note"] or exclusions["unsupported_fret"])
        else []
    )


def _sha(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def partition_sources(
    records: dict[str, dict[str, Any]], seed: int = 42
) -> dict[str, list[str]]:
    """Group shared archive/audio identities before deterministic 70/15/15 splitting."""
    if any("partition_policy" in row["source"] for row in records.values()):
        from src.training.guitarset import partition_records

        return partition_records(records)
    parents: dict[str, str] = {}

    def root(value: str) -> str:
        parents.setdefault(value, value)
        while parents[value] != value:
            value = parents[value]
        return value

    for row in records.values():
        source = "archive:" + row["source"]["source_sha256"]
        audio = "audio:" + row["source"].get(
            "recording_sha256", row["source"]["audio_sha256"]
        )
        parents[root(source)] = root(audio)
    groups: dict[str, list[str]] = {}
    for name, row in sorted(records.items()):
        group = root("archive:" + row["source"]["source_sha256"])
        groups.setdefault(group, []).append(name)
    identities = sorted(groups)
    random.Random(seed).shuffle(identities)
    count = len(identities)
    n_val = max(1, round(count * 0.15)) if count >= 2 else 0
    n_test = max(1, round(count * 0.15)) if count >= 3 else 0
    n_train = count - n_val - n_test
    assignments = {
        "train": identities[:n_train],
        "val": identities[n_train : n_train + n_val],
        "test": identities[n_train + n_val :],
    }
    return {
        split: sorted(name for group in ids for name in groups[group])
        for split, ids in assignments.items()
    }


def build_evaluation_manifest(
    h5_path: str | Path, *, seed: int = 42, metadata_only: bool = False
) -> dict[str, Any]:
    """Validate every arrangement, retain exclusions, and freeze dataset/split identity.

    Legacy records are never upgraded by inference from names or array shapes.
    Array validation is chunked and includes silent frames and all frets. A
    metadata-only audit cannot produce qualification-ready evidence.
    """
    records: dict[str, dict[str, Any]] = {}
    issues: dict[str, list[str]] = {}
    reasons = Counter()
    with h5py.File(h5_path, "r") as h5:
        names = paired_array_names(h5)
        for name in names:
            errors: list[str] = []
            if name not in h5["features"] or name not in h5["labels"]:
                errors.append("unpaired_arrays")
                issues[name] = errors
                reasons.update(errors)
                continue
            try:
                features = local_array(h5["features"], name)
                labels = local_array(h5["labels"], name)
            except (OSError, ValueError, TypeError, KeyError):
                issues[name] = ["invalid_local_arrays"]
                reasons.update(issues[name])
                continue
            try:
                source = json.loads(features.attrs.get("source_record", "{}"))
                label = json.loads(labels.attrs.get("label_report", "{}"))
                if not isinstance(source, dict) or not isinstance(label, dict):
                    raise ValueError("Evidence must be objects")
            except (ValueError, TypeError):
                source, label = {}, {}
                errors.append("malformed_evidence")
            if source.get("version") != "crnn-source-v1" or not all(
                _sha(source.get(k))
                for k in ("source_sha256", "audio_sha256", "annotation_sha256")
            ):
                errors.append("missing_source_identity")
            if source.get("feature_version") != FEATURE_VERSION:
                errors.append("unversioned_or_incompatible_features")
            if source.get("instrument") not in {"lead", "rhythm", "combo"}:
                errors.append("unsupported_or_unknown_instrument")
            if source.get("audio_role") != "isolated_guitar":
                errors.append("input_domain_not_isolated_guitar")
            errors.extend(model_domain_errors(source))
            if label.get("contract_version") != LABEL_CONTRACT_VERSION:
                errors.append("unversioned_or_incompatible_labels")
            errors.extend(_label_admission_errors(label))
            array_report = inspect_array_pair(features, labels, metadata_only=True)
            errors.extend(array_report["errors"])
            frames = array_report["coverage"]["frames"]
            if (
                label.get("num_frames") != frames
                or label.get("num_frets") != 20
                or label.get("hop_length_seconds") != HOP_LENGTH / SAMPLE_RATE
            ):
                errors.append("label_window_mismatch")
            if not errors and not metadata_only:
                try:
                    array_report = inspect_array_pair(features, labels)
                    errors.extend(array_report["errors"])
                except (OSError, ValueError, TypeError):
                    errors.append("unreadable_arrays")
            coverage = array_report["coverage"]
            if errors:
                issues[name] = errors
                reasons.update(errors)
            else:
                records[name] = {
                    "source": source,
                    "label_report": label,
                    "coverage": coverage,
                }
    splits = partition_sources(records, seed)
    verified = bool(records) and not issues and not metadata_only
    body = {
        "schema_version": MANIFEST_VERSION,
        "model_domain_version": MODEL_DOMAIN_VERSION,
        "array_contract_version": ARRAY_CONTRACT_VERSION,
        "seed": seed,
        "dataset_sha256": file_sha256(h5_path)
        if records and not metadata_only
        else None,
        "records": records,
        "splits": splits,
        "issues": issues,
        "dataset_verified": verified,
        "arrays_verified": not metadata_only,
        "counts": {
            "total": len(names),
            "admitted": len(records),
            "excluded": len(issues),
            "exclusion_reasons": dict(sorted(reasons.items())),
        },
    }
    body["manifest_sha256"] = canonical_sha256(body)
    return body


def verify_manifest(h5_path: str | Path, manifest: dict[str, Any]) -> None:
    """Reject stale or altered manifests and dataset bytes before evaluation."""
    if (
        manifest.get("schema_version") != MANIFEST_VERSION
        or manifest.get("model_domain_version") != MODEL_DOMAIN_VERSION
        or manifest.get("array_contract_version") != ARRAY_CONTRACT_VERSION
        or manifest.get("arrays_verified") is not True
    ):
        raise ValueError("Unsupported evaluation manifest")
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if canonical_sha256(body) != manifest.get("manifest_sha256"):
        raise ValueError("Evaluation manifest checksum mismatch")
    if not manifest.get("dataset_verified") or file_sha256(h5_path) != manifest.get(
        "dataset_sha256"
    ):
        raise ValueError("Dataset is unverified or differs from frozen manifest")
    for record in manifest["records"].values():
        source = record.get("source")
        if not isinstance(source, dict) or model_domain_errors(source):
            raise ValueError("Manifest contains unsupported model pitch context")
        label = record.get("label_report")
        if not isinstance(label, dict) or _label_admission_errors(label):
            raise ValueError(
                "Manifest contains unadmitted reference loss or accounting"
            )
    if manifest.get("splits") != partition_sources(
        manifest["records"], manifest["seed"]
    ):
        raise ValueError("Manifest splits violate source partition policy")
