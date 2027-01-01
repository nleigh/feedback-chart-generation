from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import demucs
import numpy as np
import pytest
import soundfile as sf
import torch

from src.pipeline import router, stage_checkpoint, stem_cache
from src.pipeline.stage_checkpoint import read_stages, record_stage


def _stems(root: Path) -> dict[str, str]:
    root.mkdir(parents=True, exist_ok=True)
    result = {}
    for index, name in enumerate(sorted(stem_cache.STEMS)):
        path = root / f"{name}.wav"
        sf.write(path, np.full((100, 2), index / 10), 44100, subtype="FLOAT")
        result[name] = str(path)
    return result


class TestStemCache:
    """Content identity and audio shape admission use actual small WAV files."""

    def test_round_trip_and_identity_mismatches(self, tmp_path: Path) -> None:
        stems = _stems(tmp_path)
        receipt = stem_cache.capture_stems(stems, "input-a", "model-a")
        assert stem_cache.verified_stems(stems, receipt, "input-a", "model-a")
        assert not stem_cache.verified_stems(stems, receipt, "input-b", "model-a")
        assert not stem_cache.verified_stems(stems, receipt, "input-a", "model-b")
        assert not stem_cache.verified_stems(stems, receipt, "input-a", None)
        assert not stem_cache.verified_stems(stems, {}, "input-a", "model-a")

    @pytest.mark.parametrize("fault", ["delete", "edit", "swap", "missing", "alias"])
    def test_changed_stems_are_rejected(self, tmp_path: Path, fault: str) -> None:
        stems = _stems(tmp_path)
        receipt = stem_cache.capture_stems(stems, "input", "model")
        if fault == "delete":
            Path(stems["guitar"]).unlink()
        elif fault == "edit":
            sf.write(stems["guitar"], np.ones((100, 2)), 44100, subtype="FLOAT")
        elif fault == "swap":
            stems["guitar"], stems["vocals"] = stems["vocals"], stems["guitar"]
        elif fault == "missing":
            del stems["piano"]
        else:
            stems["guitar"] = stems["vocals"]
        assert not stem_cache.verified_stems(stems, receipt, "input", "model")

    @pytest.mark.parametrize(
        "rate,channels,frames",
        [(48000, 2, 100), (44100, 1, 100), (44100, 2, 99), (44100, 2, 0)],
    )
    def test_invalid_audio_contract_is_not_recorded(
        self, tmp_path: Path, rate: int, channels: int, frames: int
    ) -> None:
        stems = _stems(tmp_path)
        sf.write(stems["guitar"], np.zeros((frames, channels)), rate)
        with pytest.raises(ValueError):
            stem_cache.capture_stems(stems, "input", "model")


def test_demucs_rewrap_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Share identical decoded audio only with intact file and stem evidence."""
    source = tmp_path / "mix.wav"
    rewrapped = tmp_path / "mix.flac"
    samples = np.column_stack((np.arange(100), -np.arange(100))).astype(np.int16)
    for path in (source, rewrapped):
        sf.write(path, samples, 44100, subtype="PCM_16")
    assert stem_cache.file_digest(source) != stem_cache.file_digest(rewrapped)
    folder = tmp_path / "cache"
    receipt = folder / "receipt.json"
    calls = []

    def separate(cmd: list[str], check: bool) -> None:
        calls.append(cmd)
        _stems(Path(cmd[-1]))

    monkeypatch.setattr("subprocess.run", separate)
    monkeypatch.setattr(stem_cache, "separator_identity", lambda: "weights")
    caplog.set_level("INFO", logger=stem_cache.__name__)
    for path in (source, source, rewrapped):
        stem_cache.demucs_files(path, folder)
    assert len(calls) == 1
    evidence = json.loads(receipt.read_bytes())
    assert evidence["source"]["file_sha256"] == stem_cache.file_digest(source)
    assert evidence["source"]["pcm_sha256"] == stem_cache.decoded_digest(rewrapped)
    assert evidence["source"]["frames"] == 100
    assert evidence["source"]["channel_order"] == ["left", "right"]
    assert "hit: identical file" in caplog.text
    assert "hit: equivalent PCM" in caplog.text
    assert stem_cache.file_digest(rewrapped) in caplog.text
    evidence["source"]["file_sha256"] = "0" * 64
    receipt.write_text(json.dumps(evidence))
    stem_cache.demucs_files(rewrapped, folder)
    assert len(calls) == 2
    sf.write(rewrapped, samples[:, ::-1], 44100, subtype="PCM_16")
    stem_cache.demucs_files(rewrapped, folder)
    assert len(calls) == 3
    assert "miss: source changed" in caplog.text


def test_demucs_rejects_source_replacement_on_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A different container cannot replace a request during verification."""
    audio = tmp_path / "input.wav"
    samples = np.zeros((100, 2))
    sf.write(audio, samples, 44100)
    folder = tmp_path / "stems"
    monkeypatch.setattr("subprocess.run", lambda cmd, check: _stems(Path(cmd[-1])))
    monkeypatch.setattr(stem_cache, "separator_identity", lambda: "weights")
    stem_cache.demucs_files(audio, folder)
    verify = stem_cache.verified_stems

    def replace(*args: Any) -> bool:
        assert verify(*args)
        sf.write(audio, samples, 44100, format="FLAC")
        return True

    monkeypatch.setattr(stem_cache, "verified_stems", replace)
    with pytest.raises(ValueError, match="changed during"):
        stem_cache.demucs_files(audio, folder)


def test_interrupted_demucs_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed stem replacement invalidates the earlier complete receipt."""
    audio = tmp_path / "input.wav"
    folder = tmp_path / "cache"
    sf.write(audio, np.zeros((100, 2)), 44100)
    calls = []

    def separate(cmd: list[str], check: bool) -> None:
        calls.append(cmd)
        _stems(Path(cmd[-1]))

    monkeypatch.setattr("subprocess.run", separate)
    monkeypatch.setattr(stem_cache, "separator_identity", lambda: "weights")
    stem_cache.demucs_files(audio, folder)
    replace = Path.replace

    def interrupt(path: Path, target: str | Path) -> Path:
        if path.name == "guitar.wav":
            raise OSError("interrupted")
        return replace(path, target)

    (folder / "bass.wav").unlink()
    with monkeypatch.context() as partial:
        partial.setattr(Path, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            stem_cache.demucs_files(audio, folder)
    assert not (folder / "receipt.json").exists()
    stem_cache.demucs_files(audio, folder)
    stem_cache.demucs_files(audio, folder)
    assert len(calls) == 3


class TestSeparatorIdentity:
    """Exercise local checkpoint fingerprinting without weights or downloads."""

    @pytest.fixture
    def installation(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        root = tmp_path / "demucs"
        (root / "remote").mkdir(parents=True)
        (root / "remote" / "htdemucs_6s.yaml").write_text("models: ['abc']\n")
        (root / "remote" / "files.txt").write_text("root: hybrid/\nabc-123.th\n")
        (root / "model.py").write_text("implementation = 1\n")
        (tmp_path / "checkpoints").mkdir()
        (tmp_path / "checkpoints" / "abc-123.th").write_bytes(b"weights-one")
        monkeypatch.setattr(demucs, "__file__", str(root / "__init__.py"))
        monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
        monkeypatch.setattr(stem_cache, "version", lambda name: "fixture-version")
        return tmp_path

    @pytest.mark.parametrize(
        "artifact",
        [
            "checkpoints/abc-123.th",
            "demucs/model.py",
            "demucs/remote/htdemucs_6s.yaml",
            "demucs/remote/files.txt",
        ],
    )
    def test_changes_invalidate_even_with_preserved_timestamps(
        self, installation: Path, artifact: str
    ) -> None:
        before = stem_cache.separator_identity()
        assert before is not None
        path = installation / artifact
        stat = path.stat()
        path.write_bytes(
            path.read_bytes().replace(b"one", b"two")
            if artifact.endswith(".th")
            else path.read_bytes() + b"\n"
        )
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert stem_cache.separator_identity() != before

    def test_unknown_weights_disable_reuse(self, installation: Path) -> None:
        (installation / "checkpoints" / "abc-123.th").unlink()
        assert stem_cache.separator_identity() is None

    def test_bad_configuration_disables_reuse(self, installation: Path) -> None:
        (installation / "demucs" / "remote" / "htdemucs_6s.yaml").write_text(
            "models: ["
        )
        assert stem_cache.separator_identity() is None


class _StopAfterSeparation(Exception):
    pass


class TestRouterStemCache:
    """Exercise real checkpoint recording and cache admission through the router."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "fault",
        [
            None,
            "input",
            "stem",
            "legacy",
            "identity",
            "missing",
            "manifest",
            "copy",
            "failed_stage",
            "unknown_identity",
            "fresh",
            "worker_failure",
            "identity_during_copy",
            "custom_backend",
        ],
    )
    async def test_resume_or_recompute(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None
    ) -> None:
        input_path = tmp_path / "input.wav"
        sf.write(input_path, np.zeros((100, 2)), 44100)
        old = _stems(tmp_path / "old")
        fresh = _stems(tmp_path / "fresh")
        job = tmp_path / "job"
        identity = "model-a"
        receipt = stem_cache.capture_stems(
            old, stem_cache.file_digest(input_path), identity
        )
        record_stage(job, "demucs", files=old, meta={"cache": receipt})
        record_stage(job, "qa")
        if fault == "input":
            sf.write(input_path, np.ones((100, 2)), 44100)
        elif fault == "stem":
            Path(old["guitar"]).write_bytes(b"changed")
        elif fault == "legacy":
            record_stage(job, "demucs", files=old)
        elif fault == "identity":
            identity = "model-b"
        elif fault == "missing":
            Path(old["piano"]).unlink()
        elif fault == "manifest":
            (job / "stages.json").write_text("[]")
        elif fault == "failed_stage":
            stages = read_stages(job)
            stages["demucs"]["status"] = "failed"
            (job / "stages.json").write_text(json.dumps({"stages": stages}))
        elif fault == "unknown_identity":
            identity = None
        elif fault == "worker_failure":
            record_stage(job, "demucs", files=old)
        elif fault == "copy":
            original_persist = stage_checkpoint.persist_file

            def tamper(*args: object, **kwargs: object) -> str:
                path = original_persist(*args, **kwargs)
                if Path(path).name == "guitar.wav":
                    Path(path).write_bytes(b"changed during copying")
                return path

            monkeypatch.setattr(stage_checkpoint, "persist_file", tamper)
        calls = []
        manager = SimpleNamespace(semaphore=asyncio.Semaphore(1))
        monkeypatch.setattr(
            "src.orchestration.vram_manager.get_vram_manager", lambda: manager
        )
        monkeypatch.setattr(router, "separator_identity", lambda: identity)
        if fault == "identity_during_copy":
            identities = iter([identity, identity, "changed-model"])
            monkeypatch.setattr(router, "separator_identity", lambda: next(identities))
        monkeypatch.setattr(
            router, "require_crnn_checkpoint", lambda *a, **k: "fixture"
        )

        async def separate(worker: object, path: str) -> dict[str, str]:
            calls.append(path)
            assert "qa" not in read_stages(job)
            if fault == "worker_failure":
                raise ValueError("worker failed")
            return fresh

        def stop(*args: object) -> None:
            raise _StopAfterSeparation()

        monkeypatch.setattr(router.GPUWorker, "_handle", separate)
        monkeypatch.setattr(router, "transcribe_guitar_logits", stop)
        error = (
            RuntimeError
            if fault in ("copy", "identity_during_copy")
            else ValueError
            if fault == "worker_failure"
            else _StopAfterSeparation
        )
        worker = None
        worker_task = None
        if fault == "custom_backend":
            worker = router.GPUWorker(backend=SimpleNamespace())
            worker_task = asyncio.create_task(worker.process())
        try:
            with pytest.raises(error):
                await router.route_audio(
                    str(tmp_path),
                    audio_path=str(input_path),
                    checkpoint_dir=str(job),
                    resume_stems=None if fault == "fresh" else old,
                    gpu_worker=worker,
                )
        finally:
            if worker is not None:
                worker.stop()
                await worker_task
        if fault in ("copy", "worker_failure", "identity_during_copy"):
            assert "qa" not in read_stages(job)
            assert "demucs" not in read_stages(job)
            return
        assert len(calls) == (0 if fault is None else 1)
        stored = read_stages(job)["demucs"]
        if fault in ("unknown_identity", "custom_backend"):
            assert "cache" not in stored["meta"]
            return
        assert stem_cache.verified_stems(
            stored["files"],
            stored["meta"]["cache"],
            stem_cache.file_digest(input_path),
            identity,
        )

    @pytest.mark.asyncio
    async def test_worker_reloads_instead_of_using_an_old_in_memory_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events = []

        def separate(path: str) -> dict[str, str]:
            events.append("separate")
            return {"guitar": path}

        monkeypatch.setattr("src.orchestration.gpu_queue.separate_stems", separate)
        monkeypatch.setattr(
            "src.orchestration.gpu_queue.unload_model", lambda: events.append("unload")
        )
        assert await router.GPUWorker()._handle("fixture") == {"guitar": "fixture"}
        assert events == ["unload", "separate", "unload"]
