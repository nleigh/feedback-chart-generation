"""Contract identity, qualification and serving admission regressions."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.models.crnn_contract import (
    CONTRACT_VERSION,
    admit_crnn_contract,
    canonical_sha256,
    file_sha256,
    runtime_contract,
    validate_quality_report,
    candidate_runtime_contract,
)


@pytest.fixture
def artifact_file(tmp_path: Path) -> Path:
    """Create metadata-only checkpoint bytes; no model quality is inferred."""
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"admission fixture; never loaded as model weights")
    path = tmp_path / "artifact.json"
    path.write_text(
        json.dumps(
            {
                "contract_version": CONTRACT_VERSION,
                "model_id": "test",
                "checkpoint_path": checkpoint.name,
                "checkpoint_sha256": file_sha256(checkpoint),
                "runtime": runtime_contract(),
                "quality_report": None,
            }
        ),
        encoding="utf-8",
    )
    return path


def quality_fixture() -> dict:
    """Return explicit synthetic evidence for exercising gate calculations."""
    runtime = runtime_contract()
    return {
        "evaluation_version": "serving-heldout-v2",
        "event_metric_version": runtime["event_metric_version"],
        "label_contract_version": runtime["label_contract_version"],
        "onset_metric_version": runtime["onset_metric_version"],
        "split": "test",
        "dataset_verified": True,
        "source_isolation_verified": True,
        "decision": "GO",
        "dataset_sha256": "a" * 64,
        "split_manifest_sha256": "b" * 64,
        "training_manifest_sha256": "c" * 64,
        "per_song_metrics": {
            "fixture": {
                "frame_string_fret_f1": 0.7,
                "event_onset_f1_50ms": 0.6,
                "frame_playability_violation_rate": 0.0,
            }
        },
    }


class TestCRNNContract:
    """Hashes and full policies must match before any inference can run."""

    def test_candidate_requires_explicit_diagnostic_admission(self, artifact_file):
        document = json.loads(artifact_file.read_text())
        document["runtime"] = candidate_runtime_contract()
        artifact_file.write_text(json.dumps(document))
        with pytest.raises(ValueError, match="runtime contract"):
            admit_crnn_contract(artifact_file, require_qualified=False)
        with pytest.raises(ValueError, match="runtime contract"):
            admit_crnn_contract(artifact_file, allow_experimental_runtime=True)
        artifact = admit_crnn_contract(
            artifact_file, require_qualified=False, allow_experimental_runtime=True
        )
        assert not artifact.qualified
        assert artifact.document["runtime"]["inference"]["chunk_size"] == 200

    @pytest.mark.parametrize("section", ["inference", "decoder", "architecture"])
    def test_candidate_still_rejects_policy_drift(self, artifact_file, section):
        document = json.loads(artifact_file.read_text())
        document["runtime"] = candidate_runtime_contract()
        document["runtime"][section]["unexpected"] = True
        artifact_file.write_text(json.dumps(document))
        with pytest.raises(ValueError, match="runtime contract"):
            admit_crnn_contract(
                artifact_file, require_qualified=False, allow_experimental_runtime=True
            )

    def test_diagnostics_do_not_qualify(self, artifact_file, monkeypatch) -> None:
        monkeypatch.chdir(artifact_file.parent.parent)
        artifact = admit_crnn_contract(artifact_file, require_qualified=False)
        assert artifact.checkpoint_path == artifact_file.parent / "weights.pt"
        assert artifact.qualified is False
        with pytest.raises(ValueError, match="unqualified"):
            admit_crnn_contract(artifact_file)

    @pytest.mark.parametrize(
        "section", ["architecture", "preprocessing", "output", "inference", "decoder"]
    )
    def test_policy_drift_rejected(self, artifact_file, section) -> None:
        value = json.loads(artifact_file.read_text())
        value["runtime"][section]["unexpected"] = True
        artifact_file.write_text(json.dumps(value))
        with pytest.raises(ValueError, match="runtime contract"):
            admit_crnn_contract(artifact_file, require_qualified=False)

    def test_boolean_cannot_replace_numeric_policy(self, artifact_file) -> None:
        value = json.loads(artifact_file.read_text())
        value["runtime"]["inference"]["overlap"] = True
        artifact_file.write_text(json.dumps(value))
        with pytest.raises(ValueError, match="runtime contract"):
            admit_crnn_contract(artifact_file, require_qualified=False)

    def test_checkpoint_tamper_rejected(self, artifact_file) -> None:
        (artifact_file.parent / "weights.pt").write_bytes(b"changed")
        with pytest.raises(ValueError, match="SHA-256"):
            admit_crnn_contract(artifact_file, require_qualified=False)

    def test_report_bound_to_artifact_and_content(self, artifact_file) -> None:
        artifact = admit_crnn_contract(artifact_file, require_qualified=False)
        report = quality_fixture()
        report["artifact_sha256"] = artifact.artifact_sha256
        report_path = artifact_file.parent / "quality.json"
        report_path.write_text(json.dumps(report))
        document = artifact.document
        document["quality_report"] = {
            "path": report_path.name,
            "sha256": file_sha256(report_path),
        }
        artifact_file.write_text(json.dumps(document))
        assert admit_crnn_contract(artifact_file).qualified
        report_path.write_text(json.dumps({**report, "artifact_sha256": "c" * 64}))
        with pytest.raises(ValueError, match="report SHA-256"):
            admit_crnn_contract(artifact_file)
        document["quality_report"]["sha256"] = file_sha256(report_path)
        artifact_file.write_text(json.dumps(document))
        with pytest.raises(ValueError, match="different artifact"):
            admit_crnn_contract(artifact_file)

    @pytest.mark.parametrize(
        "mutation",
        [
            "old_evaluation",
            "missing_events",
            "low_event_f1",
            "old_metric",
            "old_labels",
            "nan",
            "low_f1",
            "high_violation",
            "empty",
            "unverified",
            "leaked",
            "boolean",
            "missing_hash",
        ],
    )
    def test_unsupported_quality_claims_rejected(self, mutation) -> None:
        report = quality_fixture()
        metrics = report["per_song_metrics"]["fixture"]
        if mutation == "old_evaluation":
            report["evaluation_version"] = "serving-heldout-v1"
        elif mutation == "missing_events":
            report.pop("event_metric_version")
        elif mutation == "low_event_f1":
            metrics["event_onset_f1_50ms"] = 0.01
        elif mutation == "old_metric":
            report["onset_metric_version"] = "old"
        elif mutation == "old_labels":
            report["label_contract_version"] = "old"
        elif mutation == "nan":
            metrics["event_onset_f1_50ms"] = float("nan")
        elif mutation == "low_f1":
            metrics["frame_string_fret_f1"] = 0.01
        elif mutation == "high_violation":
            metrics["frame_playability_violation_rate"] = 0.4
        elif mutation == "empty":
            report["per_song_metrics"] = {}
        elif mutation == "unverified":
            report["dataset_verified"] = False
        elif mutation == "leaked":
            report["source_isolation_verified"] = False
        elif mutation == "boolean":
            metrics["event_onset_f1_50ms"] = True
        else:
            report.pop("dataset_sha256")
        assert not validate_quality_report(report)

    def test_duplicate_keys_rejected(self, artifact_file) -> None:
        artifact_file.write_text('{"contract_version":"a","contract_version":"b"}')
        with pytest.raises(ValueError, match="Duplicate"):
            admit_crnn_contract(artifact_file)

    def test_canonical_identity_is_order_independent(self) -> None:
        assert canonical_sha256({"a": 1, "b": 2}) == canonical_sha256({"b": 2, "a": 1})

    def test_serving_contract_rejects_before_audio(
        self, artifact_file, monkeypatch
    ) -> None:
        from src.models.checkpoints import (
            require_crnn_checkpoint,
            resolve_default_crnn_checkpoint,
        )
        from src.ml.crnn_transcriber import transcribe_guitar_logits

        monkeypatch.setenv("CRNN_MODEL_CONTRACT", str(artifact_file))
        monkeypatch.delenv("CRNN_ALLOW_UNQUALIFIED_DIAGNOSTICS", raising=False)
        with pytest.raises(ValueError, match="unqualified"):
            require_crnn_checkpoint()
        with patch("src.ml.crnn_transcriber._compute_cqt") as audio:
            with pytest.raises(ValueError, match="unqualified"):
                transcribe_guitar_logits("absent.wav")
            audio.assert_not_called()
        monkeypatch.setenv("CRNN_ALLOW_UNQUALIFIED_DIAGNOSTICS", "1")
        assert resolve_default_crnn_checkpoint() == str(
            artifact_file.parent / "weights.pt"
        )
        with pytest.raises(ValueError, match="differs"):
            require_crnn_checkpoint("other.pt")
        with patch("src.ml.crnn_transcriber._compute_cqt") as audio:
            with pytest.raises(ValueError, match="window"):
                transcribe_guitar_logits("absent.wav", chunk_size=200)
            audio.assert_not_called()


class TestProductionAdmission:
    """Production boundaries reject unqualified models before doing work."""

    def test_missing_contract_rejects_existing_weights(self, tmp_path, monkeypatch):
        from src.models.checkpoints import require_production_crnn_checkpoint

        weights = tmp_path / "weights.pt"
        weights.write_bytes(b"not qualified")
        monkeypatch.delenv("CRNN_MODEL_CONTRACT", raising=False)
        monkeypatch.setenv("CRNN_ALLOW_UNQUALIFIED_DIAGNOSTICS", "1")
        with pytest.raises(ValueError, match="CRNN_MODEL_CONTRACT"):
            require_production_crnn_checkpoint(str(weights))

    @pytest.mark.parametrize(
        "boundary", ["cli", "api", "worker", "router", "transcriber"]
    )
    @pytest.mark.asyncio
    async def test_unqualified_rejected_at_each_boundary(
        self, artifact_file, monkeypatch, tmp_path, boundary
    ):
        from src.api import server
        from src.main import main
        from src.orchestration.distributed_worker import default_task_handler
        from src.pipeline.router import route_audio
        from src.ml.crnn_transcriber import transcribe_guitar_logits

        monkeypatch.setenv("CRNN_MODEL_CONTRACT", str(artifact_file))
        monkeypatch.delenv("CRNN_ALLOW_UNQUALIFIED_DIAGNOSTICS", raising=False)
        monkeypatch.delenv("CRNN_CHECKPOINT_PATH", raising=False)
        monkeypatch.setattr(server, "CRNN_CHECKPOINT_PATH", None)
        work = tmp_path / "not_created"
        with patch("src.ml.crnn_transcriber._compute_cqt") as audio:
            if boundary == "cli":
                with pytest.raises(SystemExit) as error:
                    main(["--audio", "missing.wav", "--output_dir", str(work)])
                assert error.value.code == 2
            else:
                with pytest.raises(ValueError, match="unqualified"):
                    if boundary == "api":
                        server._resolve_crnn_checkpoint()
                    elif boundary == "worker":
                        default_task_handler(
                            {"source": "missing.wav", "output_dir": str(work)}
                        )
                    elif boundary == "router":
                        await route_audio(str(work), audio_path="missing.wav")
                    else:
                        transcribe_guitar_logits("missing.wav")
            audio.assert_not_called()
        assert not work.exists()

    @pytest.mark.asyncio
    async def test_diagnostics_never_report_production_ready(
        self, artifact_file, monkeypatch
    ):
        from src.api import server
        from fastapi import Response
        from src.models.checkpoints import require_production_crnn_checkpoint

        monkeypatch.setenv("CRNN_MODEL_CONTRACT", str(artifact_file))
        monkeypatch.setenv("CRNN_ALLOW_UNQUALIFIED_DIAGNOSTICS", "1")
        monkeypatch.delenv("CRNN_CHECKPOINT_PATH", raising=False)
        monkeypatch.setattr(server, "CRNN_CHECKPOINT_PATH", None)
        assert require_production_crnn_checkpoint() == str(
            artifact_file.parent / "weights.pt"
        )
        assert (await server.readyz(Response()))["checkpoint_ready"] is False
        with pytest.raises(ValueError, match="differs"):
            require_production_crnn_checkpoint("other.pt")

    def test_diagnostic_provenance_survives_manifest(self, artifact_file, monkeypatch):
        from src.models.feedpak_manifest import ModelProvenance
        from src.pipeline.orchestrator import _checkpoint_provenance, _decoder_policy

        monkeypatch.setenv("CRNN_MODEL_CONTRACT", str(artifact_file))
        record = _checkpoint_provenance(str(artifact_file.parent / "weights.pt"))[0]
        saved = ModelProvenance.model_validate(record).model_dump()
        assert saved["checkpoint_qualification"] == "unqualified"
        monkeypatch.setenv("CRNN_ALLOW_UNQUALIFIED_DIAGNOSTICS", "1")
        monkeypatch.delenv("CRNN_CHECKPOINT_PATH", raising=False)
        assert _checkpoint_provenance(None)[0] == record
        assert (
            saved["artifact_sha256"]
            == admit_crnn_contract(
                artifact_file, require_qualified=False
            ).artifact_sha256
        )
        policy = dict(runtime_contract()["decoder"])
        policy.pop("version")
        assert _decoder_policy() == policy
