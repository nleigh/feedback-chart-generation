from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from src.models.job import JobStatus, JobState, utc_now
from src.pipeline.job_store import JobStore
from src.pipeline.job_retention import archive_history
from src.pipeline.qa_status import bind_local_review


def test_archive_only_settled_history(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    for i in range(5):
        state = JobState(
            job_id=str(i) * 32,
            owner_id="a",
            source_name="test",
            source_kind="audio",
            status=JobStatus.COMPLETED,
            cleanup_required=i == 2,
        )
        if i == 3:
            state.status = JobStatus.PROCESSING
        if i == 4:
            state.owner_id = "b"
        state.updated_at = state.created_at = utc_now() - timedelta(days=100 - i)
        (tmp_path / f"{state.job_id}.json").write_text(state.model_dump_json())
    assert archive_history(store, days=90, keep=1) == ["0" * 32]
    assert len(store.list()) == 5
    archive_history(store, days=90, keep=1, apply=True)
    assert len(store.list()) == 4
    assert (tmp_path / "archive" / ("0" * 32 + ".json")).exists()


def test_coverage_does_not_grant_approval(tmp_path: Path) -> None:
    package = tmp_path / "file"
    package.write_bytes(b"music")
    status = dict(mode="both", completed=False, local_model="model")
    bind_local_review(
        status,
        package,
        [
            dict(
                technique_adjudication=dict(
                    candidate_count=2,
                    audited=2,
                    details=[dict(confirm_votes=3), dict(plain_votes=1)],
                )
            )
        ],
        vision=False,
        deep=False,
        techniques=True,
    )
    assert status["pass_observations"]["techniques"]["abstained"] == 1
    assert not status["completed"]


def test_velocity_mask_applies_to_both_heads() -> None:
    torch = pytest.importorskip("torch")
    from src.training.trainers.stage1 import _stage1_loss

    outputs = {
        prefix + key + "_output": torch.full((2,), 0.4, requires_grad=True)
        for prefix in ("", "aux_")
        for key in ("reg_onset", "reg_offset", "frame", "velocity")
    }
    targets = {
        key + "_roll": torch.ones(2)
        for key in ("reg_onset", "reg_offset", "frame", "velocity", "onset")
    }
    targets["mask_roll"] = torch.tensor([0.0, 1.0])
    _stage1_loss(outputs, targets).backward()
    for out in outputs.values():
        assert out.grad[0] == 0 and out.grad[1] != 0


def test_ties_respect_different_releases_and_meter() -> None:
    import xml.etree.ElementTree as ET
    from src.ml.chart_arrangement_enhancer import export_musicxml

    notes = [dict(t=0.0, d=0.5, string=0, fret=3), dict(t=0.0, d=2.0, string=1, fret=2)]
    beats = [
        dict(time=i / 4, measure=i // 6 + 1 if i % 6 == 0 else -1) for i in range(12)
    ]
    xml = ET.fromstring(
        export_musicxml(
            notes,
            beats,
            meter_map=dict(
                base_meter=6, time_signature_events=[dict(time=0, denominator=8)]
            ),
        )
    )
    assert xml.findtext(".//beat-type") == "8"
    assert (
        len(xml.findall(".//tie[@type='start']"))
        == len(xml.findall(".//tie[@type='stop']"))
        == 2
    )
    assert len(xml.findall(".//tied")) == 4
    for bar in xml.findall(".//measure"):
        assert (
            sum(
                int(n.findtext("duration"))
                for n in bar.findall("note")
                if n.find("chord") is None
            )
            == 12
        )


def test_cache_rejects_swapped_features(tmp_path: Path) -> None:
    from src.training.trainers.audiofret import _load_features, _save_features

    file = tmp_path / "song.pt"
    _save_features({"split": "train"}, file, "first")
    assert _load_features(file, "first")["split"] == "train"
    with pytest.raises(ValueError, match="changed"):
        _load_features(file, "second")
    file.write_bytes(file.read_bytes() + b"x")
    with pytest.raises(ValueError, match="changed"):
        _load_features(file, "first")


def test_layer19_manifest_rejects_reused_song_id(tmp_path: Path) -> None:
    import json
    import numpy as np
    import soundfile as sf
    from src.ml.muscriptor_transcriber import _tap_receipt, tap_cache_key
    from src.utils.hashing import file_sha256
    from src.training.trainers.audiofret import _verified_latent_manifest

    wav = tmp_path / "input.wav"
    mono = np.zeros(1600, dtype=np.float32)
    sf.write(wav, mono, 16000)
    key = tap_cache_key(file_sha256(wav), "a" * 64, 18, 100, 5.0, 16000, None)
    archive = tmp_path / "song.npz"
    features = np.ones((10, 1024), dtype=np.float16)
    state = "b" * 64
    receipt = _tap_receipt(key, state, mono, features, None)
    manifest = [dict(song_id="song", guitar_16k=str(wav), guitar_22k=str(wav))]
    np.savez(archive, key=json.dumps(key), features=features)
    with pytest.raises(ValueError, match="receipt"):
        _verified_latent_manifest(manifest, tmp_path)

    def write_archive() -> None:
        np.savez(
            archive,
            key=json.dumps(key),
            features=features,
            state_sha256=state,
            receipt=receipt,
        )

    write_archive()
    assert _verified_latent_manifest(manifest, tmp_path)["song"] == file_sha256(archive)
    features[0, 0] = 2
    write_archive()
    with pytest.raises(ValueError, match="payload"):
        _verified_latent_manifest(manifest, tmp_path)
    features[0, 0] = 1
    write_archive()
    sf.write(wav, np.ones_like(mono), 16000)
    with pytest.raises(ValueError, match="Mismatched"):
        _verified_latent_manifest(manifest, tmp_path)


def test_shared_optimizer_policy() -> None:
    from src.training.schedule import stage1_schedule

    assert stage1_schedule("hft_transformer", None, None, cuda=True) == (2.5e-5, True)
    assert stage1_schedule("kong_crnn", None, None, cuda=True) == (3e-5, False)
    with pytest.raises(ValueError, match="learning rate"):
        stage1_schedule("hft_transformer", 1e-4, True, cuda=True)
    with pytest.raises(ValueError, match="BF16"):
        stage1_schedule("hft_transformer", None, False, cuda=True)
    with pytest.raises(ValueError, match="FP32"):
        stage1_schedule("kong_crnn", None, True, cuda=True)


def test_external_separator_checks_target_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    from src.utils.separator_check import separator_problems

    monkeypatch.setenv("SEPARATOR_PYTHON", "missing-python")
    assert "absolute" in separator_problems(tmp_path)[0]
    monkeypatch.setenv("SEPARATOR_PYTHON", sys.executable)
    assert any(
        "checkpoint" in item or "ckpt" in item for item in separator_problems(tmp_path)
    )
