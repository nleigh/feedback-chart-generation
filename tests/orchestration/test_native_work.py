"""Exercise cancellation with real threads and bounded synchronization."""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from threading import Event

import pytest

from src.orchestration.gpu_queue import GPUWorker
from src.orchestration.native_work import await_completion, run_native_work


class TestNativeWork:
    """Native completion, not cancellation delivery, controls resource release."""

    @pytest.mark.asyncio
    async def test_context_arguments_result_and_error(self) -> None:
        context = ContextVar("job", default="missing")
        token = context.set("job-17")
        try:
            assert await run_native_work(lambda *, n: (context.get(), n), n=3) == (
                "job-17",
                3,
            )
            with pytest.raises(ValueError, match="native failure"):
                await run_native_work(
                    lambda: (_ for _ in ()).throw(ValueError("native failure"))
                )
        finally:
            context.reset(token)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fails", [False, True])
    async def test_repeated_cancellation_retains_capacity(self, fails) -> None:
        started, release = Event(), Event()
        semaphore = asyncio.Semaphore(1)
        entered = asyncio.Event()

        def native() -> int:
            started.set()
            assert release.wait(5)
            if fails:
                raise ValueError("late native failure")
            return 42

        async def owner() -> int:
            async with semaphore:
                return await run_native_work(native)

        async def next_job() -> None:
            async with semaphore:
                entered.set()

        task = asyncio.create_task(owner())
        waiter = None
        try:
            assert await asyncio.to_thread(started.wait, 3)
            waiter = asyncio.create_task(next_job())
            for _ in range(3):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
                assert semaphore.locked()
                assert not entered.is_set()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 3)
            if waiter is not None:
                await asyncio.wait_for(waiter, 3)
        assert entered.is_set()

    @pytest.mark.asyncio
    async def test_cancelled_work_future_is_terminal(self) -> None:
        future = asyncio.get_running_loop().create_future()
        future.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_completion(future)


class TestGPUWorkerCancellation:
    """Worker cancellation and abandoned queued requests preserve ownership."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("waiting_for_capacity", [False, True])
    async def test_cancelled_queued_request_does_not_start_native(
        self, monkeypatch, waiting_for_capacity
    ) -> None:
        calls = []
        monkeypatch.setattr(
            "src.orchestration.gpu_queue.separate_stems",
            lambda path: calls.append(path),
        )
        worker = GPUWorker()
        worker._lock = asyncio.Semaphore(0 if waiting_for_capacity else 1)
        future = await worker.enqueue("abandoned.wav")
        worker.stop()
        if not waiting_for_capacity:
            future.cancel()
        task = asyncio.create_task(worker.process())
        await asyncio.sleep(0)
        if waiting_for_capacity:
            future.cancel()
            worker._lock.release()
        await asyncio.wait_for(task, 3)
        await asyncio.wait_for(worker.queue.join(), 3)
        assert calls == []

    @pytest.mark.asyncio
    async def test_worker_cancellation_does_not_overlap_next_worker(
        self, monkeypatch
    ) -> None:
        started, release, second_started = Event(), Event(), Event()

        def native(path):
            if path == "first":
                started.set()
                assert release.wait(5)
            else:
                second_started.set()
            return {"guitar": path}

        monkeypatch.setattr("src.orchestration.gpu_queue.separate_stems", native)
        first, second = GPUWorker(), GPUWorker()
        first._lock = second._lock = asyncio.Semaphore(1)
        first_result = await first.enqueue("first")
        second_result = await second.enqueue("second")
        second.stop()
        first_task = asyncio.create_task(first.process())
        second_task = None
        try:
            assert await asyncio.to_thread(started.wait, 3)
            second_task = asyncio.create_task(second.process())
            first_task.cancel()
            await asyncio.sleep(0)
            assert not first_task.done()
            assert not first_result.done()
            assert not second_started.is_set()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(first_task, 3)
            if second_task is not None:
                await asyncio.wait_for(second_task, 3)
        assert first_result.cancelled()
        assert await second_result == {"guitar": "second"}
        await asyncio.wait_for(first.queue.join(), 3)
        await asyncio.wait_for(second.queue.join(), 3)


@pytest.mark.asyncio
async def test_progress_failure_drains_owned_worker(tmp_path, monkeypatch) -> None:
    """Wait for native cleanup after the specialist progress callback fails."""
    from src.pipeline import specialist_service

    drained = asyncio.Event()

    async def command(*args, **kwargs):
        (tmp_path / "progress.json").write_text('{"stage":"transcription"}')
        try:
            await asyncio.sleep(5)
        finally:
            await asyncio.sleep(0)
            drained.set()

    async def reject(stage: str, data: dict[str, object]) -> None:
        assert stage == "transcription"
        raise RuntimeError("Progress denied")

    monkeypatch.setattr(specialist_service, "run_owned_command_async", command)
    with pytest.raises(RuntimeError, match="Progress denied"):
        await specialist_service.run_song_worker({"work_dir": str(tmp_path)}, reject)
    assert drained.is_set()
