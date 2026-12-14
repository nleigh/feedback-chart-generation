"""Versioned CRNN artifact admission and evidence identity."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONTRACT_VERSION = "crnn-artifact-v1"


def canonical_sha256(value: Any) -> str:
    """Hash a JSON value without platform or mapping-order ambiguity."""
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def file_sha256(path: str | Path) -> str:
    """Hash the complete artifact bytes in bounded memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime_contract() -> dict[str, Any]:
    """Describe the implemented architecture, features, outputs and decoding policy."""
    from src.ml import crnn_transcriber as model
    from src.models.chart import NOTE_CONTRACT_VERSION
    from src.training.label_generator import LABEL_CONTRACT_VERSION
    from src.training.metrics import ONSET_METRIC_VERSION
    from src.training.event_metrics import EVENT_METRIC_VERSION

    return {
        "architecture": {
            "encoder": "TabCNN",
            "channels": model.CNN_OUTPUT_CHANNELS_LIST_DEFAULT,
            "kernels": [list(x) for x in model.CNN_KERNEL_SIZES_DEFAULT],
            "strides": [list(x) for x in model.CNN_STRIDES_DEFAULT],
            "paddings": [list(x) for x in model.CNN_PADDINGS_DEFAULT],
            "pool_kernels": [list(x) for x in model.CNN_POOLING_KERNELS_DEFAULT],
            "pool_strides": [list(x) for x in model.CNN_POOLING_STRIDES_DEFAULT],
            "sequence_model": "TransformerEncoder",
            "d_model": model.TRANSFORMER_D_MODEL,
            "n_heads": model.TRANSFORMER_NHEAD,
            "num_layers": model.TRANSFORMER_LAYERS,
            "dim_feedforward": model.TRANSFORMER_DIM_FEEDFORWARD,
            "dropout": model.TRANSFORMER_DROPOUT,
            "activation": "relu",
            "norm_first": False,
            "position_encoding": "sinusoidal-local-window-v1",
            "rnn_input_dim": model._compute_rnn_input_dim(model.N_BINS_CQT),
        },
        "preprocessing": {
            "version": "mono-cqt-maxref-db-v1",
            "sample_rate": model.SAMPLE_RATE,
            "hop_length": model.HOP_LENGTH,
            "n_bins": model.N_BINS_CQT,
            "bins_per_octave": model.BINS_PER_OCTAVE_CQT,
            "fmin_hz": float(model.FMIN_CQT),
            "mono": True,
            "source_audio": "isolated_guitar",
            "amplitude_reference": "whole-recording-maximum",
            "top_db": 80.0,
            "layout": "frames,bins",
        },
        "output": {
            "num_strings": model.DEFAULT_NUM_STRINGS,
            "num_fret_classes": model.MAX_FRETS + model.FRET_SILENCE_CLASS_OFFSET + 1,
            "fret_class_start": model.FRET_SILENCE_CLASS_OFFSET,
            "num_supported_frets": model.MAX_FRETS,
            "activation": "independent-sigmoid",
            "onset_head_used": False,
            "layout": "frames,strings,frets",
        },
        "inference": {
            "chunk_size": 1000,
            "overlap": 100,
            "stitching": "linear-probability-v1",
        },
        "decoder": {
            "version": "peak-plateau-conflict-resolution-v1",
            "threshold": 0.3,
            "adaptive": False,
            "min_threshold": 0.25,
            "use_biomechanical": False,
            "merge_gap_frames": 2,
        },
        "event_metric_version": EVENT_METRIC_VERSION,
        "note_contract_version": NOTE_CONTRACT_VERSION,
        "label_contract_version": LABEL_CONTRACT_VERSION,
        "onset_metric_version": ONSET_METRIC_VERSION,
    }


def _read_json(path: Path) -> dict[str, Any]:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("Artifact document must be an object")
    canonical_sha256(value)
    return value


def candidate_runtime_contract() -> dict[str, Any]:
    """Describe the fixed experimental 200/20 exclusive-decoder candidate."""
    runtime = runtime_contract()
    runtime["inference"] = {
        "chunk_size": 200,
        "overlap": 20,
        "stitching": "linear-probability-v1",
    }
    runtime["decoder"] = {
        "version": "exclusive-string-intervals-v1",
        "threshold": 0.5,
        "merge_gap_frames": 0,
    }
    return runtime


@dataclass(frozen=True)
class CRNNArtifact:
    """Admitted checkpoint identity and its distinct qualification status."""

    checkpoint_path: Path
    artifact_sha256: str
    document: dict[str, Any]
    qualified: bool


def admit_crnn_contract(
    contract_path: str | Path,
    *,
    require_qualified: bool = True,
    allow_experimental_runtime: bool = False,
) -> CRNNArtifact:
    """Bind runtime policy and checkpoint bytes, then verify qualification evidence.

    Relative artifact/report paths are resolved against the contract directory.
    Diagnostic admission still requires exact runtime compatibility and hashes.
    A declaration of qualification alone is never sufficient.
    """
    path = Path(contract_path).resolve()
    document = _read_json(path)
    required = {
        "contract_version",
        "model_id",
        "checkpoint_path",
        "checkpoint_sha256",
        "runtime",
        "quality_report",
    }
    if set(document) != required or document["contract_version"] != CONTRACT_VERSION:
        raise ValueError("Unsupported or incomplete CRNN artifact contract")
    if not isinstance(document["model_id"], str) or not document["model_id"].strip():
        raise ValueError("Artifact model_id must be nonempty")
    experimental = canonical_sha256(document["runtime"]) == canonical_sha256(
        candidate_runtime_contract()
    )
    if canonical_sha256(document["runtime"]) != canonical_sha256(
        runtime_contract()
    ) and not (allow_experimental_runtime and experimental and not require_qualified):
        raise ValueError("CRNN runtime contract differs from the implemented policy")
    checkpoint = (path.parent / document["checkpoint_path"]).resolve()
    if file_sha256(checkpoint) != document["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA-256 does not match artifact contract")
    identity = canonical_sha256(
        {
            key: document[key]
            for key in ("contract_version", "model_id", "checkpoint_sha256", "runtime")
        }
    )
    evidence = document["quality_report"]
    qualified = False
    if evidence is not None:
        if not isinstance(evidence, dict) or set(evidence) != {"path", "sha256"}:
            raise ValueError("Invalid quality report reference")
        report_path = (path.parent / evidence["path"]).resolve()
        if file_sha256(report_path) != evidence["sha256"]:
            raise ValueError("Quality report SHA-256 mismatch")
        report = _read_json(report_path)
        if report.get("artifact_sha256") != identity:
            raise ValueError("Quality report belongs to a different artifact")
        qualified = validate_quality_report(report) and not experimental
    if require_qualified and not qualified:
        raise ValueError(
            "CRNN artifact is unqualified; diagnostic admission must be explicit"
        )
    return CRNNArtifact(checkpoint, identity, document, qualified)


def validate_quality_report(report: dict[str, Any]) -> bool:
    """Recompute the minimum baseline gate from versioned held-out evidence.

    Thresholds establish a minimum useful baseline, not professional chart quality.
    Reports without source/corpus verification cannot qualify an artifact.
    """
    from src.training.label_generator import LABEL_CONTRACT_VERSION
    from src.training.metrics import ONSET_METRIC_VERSION
    from src.training.event_metrics import EVENT_METRIC_VERSION

    if (
        report.get("evaluation_version") != "serving-heldout-v2"
        or report.get("event_metric_version") != EVENT_METRIC_VERSION
        or report.get("label_contract_version") != LABEL_CONTRACT_VERSION
        or report.get("onset_metric_version") != ONSET_METRIC_VERSION
        or report.get("split") != "test"
        or report.get("dataset_verified") is not True
        or report.get("source_isolation_verified") is not True
        or report.get("decision") != "GO"
    ):
        return False
    for name in ("dataset_sha256", "split_manifest_sha256", "training_manifest_sha256"):
        value = report.get(name)
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            return False
    songs = report.get("per_song_metrics")
    if not isinstance(songs, dict) or not songs:
        return False
    for metric, minimum, maximum in (
        ("frame_string_fret_f1", 0.30, 1.0),
        ("event_onset_f1_50ms", 0.30, 1.0),
        ("frame_playability_violation_rate", 0.0, 0.20),
    ):
        values = [song.get(metric) for song in songs.values() if isinstance(song, dict)]
        if len(values) != len(songs) or any(
            type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1
            for v in values
        ):
            return False
        if not minimum <= sum(values) / len(values) <= maximum:
            return False
    return True
