from __future__ import annotations

import asyncio
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

from src.ml.separator_backend import validate_separator_outputs
from src.orchestration.gpu_queue import GPUWorker


def _audio(root: Path) -> tuple[str, dict[str, str]]:
    source = root / "input.wav"
    sf.write(source, np.zeros(480), 48000)
    stems = {}
    for name in ("drums", "bass", "vocals", "other", "guitar", "piano", "backing"):
        path = root / f"{name}.wav"
        sf.write(path, np.zeros((441, 2)), 44100, subtype="FLOAT")
        stems[name] = str(path)
    return str(source), stems


class TestValidateSeparatorOutputs:
    """Use actual waveforms to admit interchangeable separator outputs."""

    def test_duration_conversion(self, tmp_path: Path) -> None:
        source, stems = _audio(tmp_path)
        validate_separator_outputs(source, stems)

    @pytest.mark.parametrize(
        "fault", ["missing", "alias", "input", "rate", "mono", "length", "nan"]
    )
    def test_rejects_incompatible_stems(self, tmp_path: Path, fault: str) -> None:
        source, stems = _audio(tmp_path)
        if fault == "missing":
            del stems["guitar"]
        elif fault == "alias":
            stems["guitar"] = stems["vocals"]
        elif fault == "input":
            stems["guitar"] = source
        else:
            audio = np.zeros((441, 2))
            rate = 44100
            if fault == "rate":
                rate = 48000
            elif fault == "mono":
                audio = audio[:, 0]
            elif fault == "length":
                audio = audio[:-1]
            elif fault == "nan":
                audio[0, 0] = np.nan
            sf.write(stems["guitar"], audio, rate, subtype="FLOAT")
        with pytest.raises(ValueError):
            validate_separator_outputs(source, stems)


class TestConfiguredGPUWorker:
    """Backend choice must preserve resource ownership and default isolation."""

    @pytest.mark.asyncio
    async def test_backend_dispatch_and_release_order(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source, stems = _audio(tmp_path)
        calls = []
        backend = MagicMock()
        backend.release.side_effect = lambda: calls.append("release")
        backend.separate.side_effect = lambda path: calls.append("infer") or stems
        monkeypatch.setattr(
            "src.orchestration.gpu_queue.unload_model",
            lambda: calls.append("demucs-unload"),
        )
        worker = GPUWorker(backend=backend)
        worker._lock = asyncio.Semaphore(1)
        future = await worker.enqueue(source)
        worker.stop()
        await worker.process()
        assert future.result() == stems
        assert calls == ["demucs-unload", "release", "infer", "release"]
        assert not worker.uses_default_separator
        assert GPUWorker().uses_default_separator

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["inference", "validation"])
    async def test_failure_releases_backend(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
    ) -> None:
        source, stems = _audio(tmp_path)
        backend = MagicMock()
        if failure == "inference":
            backend.separate.side_effect = ValueError("failed inference")
        else:
            backend.separate.return_value = {"guitar": stems["guitar"]}
        monkeypatch.setattr("src.orchestration.gpu_queue.unload_model", lambda: None)
        worker = GPUWorker(backend=backend)
        worker._lock = asyncio.Semaphore(1)
        future = await worker.enqueue(source)
        worker.stop()
        await worker.process()
        with pytest.raises(ValueError):
            future.result()
        assert backend.release.call_count == 2
        assert not worker._lock.locked()

    @pytest.mark.asyncio
    async def test_cancel_during_inference_waits_for_final_release(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source, stems = _audio(tmp_path)
        started, finish = Event(), Event()
        backend = MagicMock()

        def infer(path: str) -> dict[str, str]:
            started.set()
            assert finish.wait(5)
            return stems

        backend.separate.side_effect = infer
        monkeypatch.setattr("src.orchestration.gpu_queue.unload_model", lambda: None)
        worker = GPUWorker(backend=backend)
        worker._lock = asyncio.Semaphore(1)
        future = await worker.enqueue(source)
        worker.stop()
        task = asyncio.create_task(worker.process())
        try:
            assert await asyncio.to_thread(started.wait, 3)
            task.cancel()
            await asyncio.sleep(0)
            assert worker._lock.locked()
            assert not task.done()
            assert backend.release.call_count == 1
        finally:
            finish.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
        assert future.cancelled()
        assert backend.release.call_count == 2
        assert not worker._lock.locked()
