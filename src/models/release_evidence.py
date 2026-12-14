"""Pydantic data models for canonical release evidence manifests."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class CorpusAssetProvenance(BaseModel):
    """Provenance metadata for an immutable corpus asset."""

    id: str = Field(..., description="Unique asset identifier")
    song_id: str = Field(..., description="Song identifier for disjoint split gating")
    sha256: str = Field(..., description="SHA-256 digest of the asset file")
    split: Literal["train", "validation", "test"] = Field(
        ..., description="Evaluation split"
    )
    license: str = Field(..., description="Asset license identifier")
    source: str = Field(..., description="Origin or dataset collection source")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "corpus_test_01",
                "song_id": "the_cure_accuracy",
                "sha256": "475f1b599234cdef1f3fd53af3d0ca8e20f07c1e0902eafaeabe5b3dd86c0dad",
                "split": "test",
                "license": "CC-BY-NC-SA-4.0",
                "source": "Synthetic & Open Golden Corpus",
            }
        }
    )


class EnvironmentIdentity(BaseModel):
    """Execution environment details for reproducible verification."""

    python_version: str = Field(..., description="Python runtime version")
    platform: str = Field(..., description="OS platform name")
    git_commit: str = Field(..., description="Git commit hash at execution")
    git_branch: str | None = Field(None, description="Active git branch")
    gpu_device: str | None = Field(None, description="GPU hardware identifier")
    torch_version: str | None = Field(None, description="PyTorch version")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "python_version": "3.11.15",
                "platform": "win32",
                "git_commit": "26e35e2",
                "git_branch": "main",
                "gpu_device": "NVIDIA GeForce RTX 5090",
                "torch_version": "2.4.0",
            }
        }
    )


class ModelArtifactProvenance(BaseModel):
    """Provenance and cryptographic hashes for model weights and configs."""

    model_id: str = Field(..., description="Model identifier")
    model_type: str = Field(..., description="Architecture family")
    checkpoint_path: str = Field(..., description="Path to weight checkpoint")
    checkpoint_sha256: str = Field(..., description="SHA-256 hash of weight file")
    config_path: str | None = Field(None, description="Path to config file")
    config_sha256: str | None = Field(None, description="SHA-256 hash of config file")
    parameters_count: int | None = Field(
        None, description="Total trainable parameter count"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "model_id": "crnn_guitar_v1",
                "model_type": "TabCNN_BiGRU",
                "checkpoint_path": "checkpoints/crnn_best.pt",
                "checkpoint_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                "parameters_count": 23500000,
            }
        }
    )


class MeasurementRecord(BaseModel):
    """Evaluation measurement on a declared evaluation split."""

    metric_name: str = Field(..., description="Evaluated metric name")
    value: float = Field(..., description="Observed numeric metric value")
    threshold: float = Field(..., description="Required threshold value")
    passed: bool = Field(..., description="Whether measurement met the target")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "metric_name": "pitch_accuracy",
                "value": 0.962,
                "threshold": 0.950,
                "passed": True,
            }
        }
    )


class ReleaseDecisionEvidence(BaseModel):
    """Final go/no-go release evaluation decision."""

    decision: Literal["GO", "NO_GO"] = Field(
        ..., description="Binary release determination"
    )
    decision_reasons: list[str] = Field(
        default_factory=list, description="Reasons for the decision"
    )
    evaluator: str = Field(..., description="Evaluator persona or agent")
    timestamp: str = Field(..., description="ISO 8601 evaluation timestamp")
    is_simulation: bool = Field(
        False, description="Whether decision was from simulation"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "decision": "GO",
                "decision_reasons": ["All criteria met."],
                "evaluator": "release_verifier",
                "timestamp": "2026-08-31T12:00:00Z",
                "is_simulation": False,
            }
        }
    )


class ReleaseEvidenceManifest(BaseModel):
    """Complete manifest unifying provenance, environment, measurements, and release decisions."""

    manifest_version: str = Field("1.0.0", description="Schema version")
    task_id: str = Field(..., description="Task identifier")
    task_title: str = Field(..., description="Task title")
    release_tag: str = Field(..., description="Release tag")
    reproduction_command: str = Field(..., description="Verification command")
    environment: EnvironmentIdentity = Field(..., description="Execution environment")
    model: ModelArtifactProvenance = Field(..., description="Model artifact used")
    dataset: list[CorpusAssetProvenance] = Field(
        default_factory=list, description="Evaluated corpus assets"
    )
    measurements: list[MeasurementRecord] = Field(
        default_factory=list, description="Evaluation measurements"
    )
    decision_record: ReleaseDecisionEvidence = Field(
        ..., description="Release decision"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "manifest_version": "1.0.0",
                "task_id": "T29.6",
                "task_title": "Provenance",
                "release_tag": "v1.0.0",
                "reproduction_command": "pytest",
                "environment": {
                    "python_version": "3.11.15",
                    "platform": "win32",
                    "git_commit": "26e35e2",
                },
                "model": {
                    "model_id": "crnn",
                    "model_type": "GuitarTabCRNN",
                    "checkpoint_path": "model.ckpt",
                    "checkpoint_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                },
                "dataset": [],
                "measurements": [],
                "decision_record": {
                    "decision": "GO",
                    "decision_reasons": ["All criteria met."],
                    "evaluator": "release_verifier",
                    "timestamp": "2026-08-31T12:00:00Z",
                    "is_simulation": False,
                },
            }
        }
    )
