from __future__ import annotations

import asyncio

import pytest

from src.orchestration.gpu_queue import GPUWorker, DemucsTask


class TestDemucsTask:
    """Validation suite for the DemucsTask dataclass."""

    def test_construction(self) -> None:
        loop = asyncio.new_event_loop()
        future = loop.create_future()
        task = DemucsTask(audio_path="test.wav", result_future=future)
        assert task.audio_path == "test.wav"
        assert task.result_future is future
        loop.close()


class TestGPUWorker:
    """Validation suite for the GPUWorker async queue."""

    @pytest.fixture
    def worker(self) -> GPUWorker:
        return GPUWorker()

    @pytest.mark.asyncio
    async def test_single_task_processed(self, worker: GPUWorker) -> None:
        async def dummy_handle(path: str) -> dict:
            return {"guitar": path}

        worker._handle = dummy_handle
        future = await worker.enqueue("input.wav")
        worker.stop()

        worker_task = asyncio.create_task(worker.process())
        result = await asyncio.wait_for(future, timeout=5.0)
        await worker_task

        assert result["guitar"] == "input.wav"

    @pytest.mark.asyncio
    async def test_multiple_tasks_sequential(self, worker: GPUWorker) -> None:
        order: list[str] = []

        async def tracked_handle(audio_path: str) -> dict:
            order.append(audio_path)
            await asyncio.sleep(0.01)
            return {"guitar": audio_path}

        worker._handle = tracked_handle

        f1 = await worker.enqueue("a.wav")
        f2 = await worker.enqueue("b.wav")
        f3 = await worker.enqueue("c.wav")
        worker.stop()

        worker_task = asyncio.create_task(worker.process())
        await asyncio.wait_for(asyncio.gather(f1, f2, f3), timeout=5.0)
        await worker_task

        assert order == ["a.wav", "b.wav", "c.wav"]

    @pytest.mark.asyncio
    async def test_exception_set_on_future(self, worker: GPUWorker) -> None:
        async def failing_handle(audio_path: str) -> dict:
            raise RuntimeError("GPU OOM")

        worker._handle = failing_handle

        future = await worker.enqueue("bad.wav")
        worker.stop()

        worker_task = asyncio.create_task(worker.process())
        with pytest.raises(RuntimeError, match="GPU OOM"):
            await asyncio.wait_for(future, timeout=5.0)
        await worker_task

    @pytest.mark.asyncio
    async def test_stop_sentinel_exits_loop(self, worker: GPUWorker) -> None:
        worker.stop()
        await worker.process()

    @pytest.mark.asyncio
    async def test_future_is_asyncio_future(self, worker: GPUWorker) -> None:
        async def dummy_handle(path: str) -> dict:
            return {"guitar": path}

        worker._handle = dummy_handle
        future = await worker.enqueue("test.wav")
        assert isinstance(future, asyncio.Future)
        worker.stop()
        worker_task = asyncio.create_task(worker.process())
        await asyncio.wait_for(future, timeout=5.0)
        await worker_task

    @pytest.mark.asyncio
    async def test_tasks_processed_one_at_a_time(self, worker: GPUWorker) -> None:
        concurrency: list[int] = []
        current = 0

        async def counting_handle(audio_path: str) -> dict:
            nonlocal current
            current += 1
            concurrency.append(current)
            await asyncio.sleep(0.05)
            current -= 1
            return {"guitar": audio_path}

        worker._handle = counting_handle

        futures = []
        for name in ("a.wav", "b.wav", "c.wav"):
            futures.append(await worker.enqueue(name))
        worker.stop()

        worker_task = asyncio.create_task(worker.process())
        await asyncio.wait_for(asyncio.gather(*futures), timeout=5.0)
        await worker_task

        assert all(c == 1 for c in concurrency), "Tasks ran concurrently!"
