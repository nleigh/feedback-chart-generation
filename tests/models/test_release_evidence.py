"""Unit tests for release evidence Pydantic data models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.models.release_evidence import (
    CorpusAssetProvenance,
    EnvironmentIdentity,
    ModelArtifactProvenance,
    MeasurementRecord,
    ReleaseDecisionEvidence,
    ReleaseEvidenceManifest,
)


class TestReleaseEvidenceModels:
    """Test validation and serialization of release evidence models."""

    def test_corpus_asset_provenance_valid(self) -> None:
        asset = CorpusAssetProvenance(
            id="corpus_01",
            song_id="song_01",
            sha256="a" * 64,
            split="test",
            license="CC-BY-4.0",
            source="Golden Corpus",
        )
        assert asset.split == "test"
        assert asset.sha256 == "a" * 64

    def test_corpus_asset_provenance_invalid_split(self) -> None:
        with pytest.raises(ValidationError):
            CorpusAssetProvenance(
                id="corpus_01",
                song_id="song_01",
                sha256="a" * 64,
                split="invalid_split",  # type: ignore[arg-type]
                license="CC-BY-4.0",
                source="Golden Corpus",
            )

    def test_full_manifest_roundtrip(self) -> None:
        manifest = ReleaseEvidenceManifest(
            task_id="T29.6",
            task_title="Evidence Provenance",
            release_tag="v1.0.0-rc1",
            reproduction_command="pytest",
            environment=EnvironmentIdentity(
                python_version="3.11.15",
                platform="win32",
                git_commit="26e35e2",
            ),
            model=ModelArtifactProvenance(
                model_id="crnn_baseline",
                model_type="GuitarTabCRNN",
                checkpoint_path="models/model.ckpt",
                checkpoint_sha256="b" * 64,
            ),
            dataset=[
                CorpusAssetProvenance(
                    id="asset_1",
                    song_id="song_1",
                    sha256="c" * 64,
                    split="test",
                    license="CC0",
                    source="Archive",
                )
            ],
            measurements=[
                MeasurementRecord(
                    metric_name="f1",
                    value=0.85,
                    threshold=0.80,
                    passed=True,
                )
            ],
            decision_record=ReleaseDecisionEvidence(
                decision="GO",
                decision_reasons=["Passed all thresholds"],
                evaluator="eval_pipeline",
                timestamp="2026-09-01T00:00:00Z",
                is_simulation=False,
            ),
        )

        data = manifest.model_dump()
        restored = ReleaseEvidenceManifest.model_validate(data)
        assert restored.task_id == "T29.6"
        assert restored.decision_record.decision == "GO"
        assert restored.measurements[0].passed is True
