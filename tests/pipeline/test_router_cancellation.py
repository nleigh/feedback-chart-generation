"""Router cancellation must drain native work before caller cleanup."""

from __future__ import annotations

import asyncio
import sys
from threading import Event
from types import SimpleNamespace

import pytest

from src.orchestration.gpu_queue import GPUWorker
from src.pipeline.router import route_audio


class TestRouterCancellation:
    """Exercise real thread ownership through each GPU router path."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stage", ["crnn", "whisperx", "basic_pitch", "demucs_owned", "demucs_shared"]
    )
    async def test_cleanup_waits_for_native_completion(
        self, tmp_path, monkeypatch, stage
    ) -> None:
        started, release, native_finished = Event(), Event(), Event()
        cleaned = asyncio.Event()
        semaphore = asyncio.Semaphore(1)
        stems = {}
        for name in ("guitar", "vocals", "piano"):
            path = tmp_path / (name + ".wav")
            path.touch()
            stems[name] = str(path)
        checkpoint = tmp_path / "mock.ckpt"
        checkpoint.touch()
        monkeypatch.setattr(
            "src.pipeline.router.require_crnn_checkpoint",
            lambda *a, **k: str(checkpoint),
        )

        def native(*args):
            started.set()
            assert release.wait(5)
            assert not cleaned.is_set()
            native_finished.set()
            return stems

        monkeypatch.setattr(
            "src.orchestration.vram_manager.get_vram_manager",
            lambda: SimpleNamespace(semaphore=semaphore),
        )
        monkeypatch.setattr("src.orchestration.gpu_queue.separate_stems", native)
        monkeypatch.setattr("src.pipeline.router.separator_identity", lambda: "fixture")
        monkeypatch.setattr("src.pipeline.router.verified_stems", lambda *args: True)
        monkeypatch.setattr(
            "src.pipeline.router.transcribe_guitar_logits",
            native if stage == "crnn" else lambda *args: {},
        )
        monkeypatch.setitem(
            sys.modules,
            "src.ml.whisperx_runner",
            SimpleNamespace(
                transcribe_lyrics=native if stage == "whisperx" else lambda *args: []
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "src.ml.basic_pitch_runner",
            SimpleNamespace(
                extract_pitch=native if stage == "basic_pitch" else lambda *args: {}
            ),
        )
        worker = GPUWorker() if stage == "demucs_shared" else None
        worker_task = asyncio.create_task(worker.process()) if worker else None

        async def job():
            try:
                await route_audio(
                    str(tmp_path),
                    audio_path=stems["guitar"],
                    crnn_checkpoint_path=str(checkpoint),
                    gpu_worker=worker,
                    resume_stems=None if stage.startswith("demucs") else stems,
                )
            finally:
                cleaned.set()

        task = asyncio.create_task(job())
        try:
            assert await asyncio.to_thread(started.wait, 3)
            for _ in range(3):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
                assert not cleaned.is_set()
                assert semaphore.locked()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 3)
            if worker is not None:
                worker.stop()
                await asyncio.wait_for(worker_task, 3)
        assert native_finished.is_set()
        assert cleaned.is_set()
        assert not semaphore.locked()
