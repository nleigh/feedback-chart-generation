from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock
import weakref

import numpy as np
import pytest
import soundfile as sf
import torch

from src.ml import demucs_runner
from src.orchestration.gpu_queue import GPUWorker


class TestDemucsLifecycle:
    """Validate release ownership without using a shared GPU or model weights."""

    def test_unload_moves_to_cpu_clears_cache_and_is_idempotent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = MagicMock()
        empty = MagicMock()
        monkeypatch.setattr(demucs_runner, "_model", model)
        monkeypatch.setattr(demucs_runner, "_device", torch.device("cuda"))
        monkeypatch.setattr(torch.cuda, "empty_cache", empty)
        demucs_runner.unload_model()
        demucs_runner.unload_model()
        model.to.assert_called_once_with("cpu")
        empty.assert_called_once_with()
        assert demucs_runner._model is None
        assert demucs_runner._device is None

    def test_unload_waits_for_active_separation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started, release, unloading, finished = Event(), Event(), Event(), Event()
        model = MagicMock()
        monkeypatch.setattr(demucs_runner, "_model", model)
        monkeypatch.setattr(demucs_runner, "_device", torch.device("cpu"))

        def infer(path: str, *, output_dir: Path | None = None) -> dict[str, str]:
            started.set()
            assert release.wait(5)
            model.to.assert_not_called()
            return {"guitar": path}

        def unload() -> None:
            unloading.set()
            demucs_runner.unload_model()
            finished.set()

        monkeypatch.setattr(demucs_runner, "_separate_stems", infer)
        with ThreadPoolExecutor(max_workers=2) as pool:
            separation = pool.submit(demucs_runner.separate_stems, "input.wav")
            cleanup = None
            try:
                assert started.wait(3)
                cleanup = pool.submit(unload)
                assert unloading.wait(3)
                assert not finished.wait(0.05)
            finally:
                release.set()
            assert separation.result(timeout=3) == {"guitar": "input.wav"}
            assert cleanup is not None
            cleanup.result(timeout=3)
        assert finished.is_set()
        model.to.assert_called_once_with("cpu")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("outcome", ["success", "failure", "cancel"])
    async def test_worker_holds_reservation_until_release_finishes(
        self, monkeypatch: pytest.MonkeyPatch, outcome: str
    ) -> None:
        releasing, finish_release = Event(), Event()
        worker = GPUWorker()
        worker._lock = asyncio.Semaphore(1)

        def infer(path: str, *, output_dir: Path | None = None) -> dict[str, str]:
            if outcome == "failure":
                raise ValueError("inference failed")
            return {"guitar": path}

        def unload() -> None:
            releasing.set()
            assert finish_release.wait(5)

        monkeypatch.setattr("src.orchestration.gpu_queue.separate_stems", infer)
        monkeypatch.setattr("src.orchestration.gpu_queue.unload_model", unload)
        result = await worker.enqueue("input.wav")
        worker.stop()
        task = asyncio.create_task(worker.process())
        try:
            assert await asyncio.to_thread(releasing.wait, 3)
            if outcome == "cancel":
                task.cancel()
                await asyncio.sleep(0)
            assert worker._lock.locked()
            assert not result.done()
            assert not task.done()
        finally:
            finish_release.set()
        if outcome == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 3)
            assert result.cancelled()
        else:
            await asyncio.wait_for(task, 3)
            if outcome == "failure":
                with pytest.raises(ValueError, match="inference failed"):
                    result.result()
            else:
                assert result.result() == {"guitar": "input.wav"}
        assert not worker._lock.locked()

    def test_repeated_load_separate_unload_releases_actual_modules(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        references = []

        class Model(torch.nn.Module):
            samplerate = 44100
            audio_channels = 2
            sources = demucs_runner.STEM_NAMES

            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("weight", torch.ones(1))

            def forward(self, batch: torch.Tensor) -> torch.Tensor:
                return batch[:, None].repeat(1, 6, 1, 1) * self.weight

        def load(name: str) -> Model:
            model = Model()
            references.append(weakref.ref(model))
            return model

        monkeypatch.setattr(demucs_runner, "_model", None)
        monkeypatch.setattr(demucs_runner, "_device", None)
        monkeypatch.setattr(demucs_runner, "get_model", load)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(
            demucs_runner, "apply_model", lambda model, batch, **kwargs: model(batch)
        )
        path = tmp_path / "input.wav"
        sf.write(path, np.zeros((100, 2), dtype=np.float32), 44100)
        for _ in range(3):
            assert len(demucs_runner.separate_stems(str(path))) == 7
            demucs_runner.unload_model()
            assert demucs_runner._model is None
            assert all(reference() is None for reference in references)
        assert len(references) == 3
