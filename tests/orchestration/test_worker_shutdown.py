from __future__ import annotations

import asyncio
import threading
from unittest.mock import patch

import pytest

from src.orchestration.distributed_worker import DistributedGPUWorker
from src.orchestration.redis_queue import RedisTaskQueue
from src.orchestration.owned_call import run_owned_call


class TestWorkerShutdownOwnership:
    """Exercise cancellation while a native handler still owns its task."""

    @pytest.mark.asyncio
    async def test_native_broker_call_finishes_before_cancellation_returns(self):
        started = threading.Event()
        release = threading.Event()
        exited = threading.Event()

        def call():
            started.set()
            if not release.wait(timeout=10):
                raise TimeoutError("Native call was not released")
            exited.set()

        running = asyncio.create_task(run_owned_call(call))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            running.cancel()
            await asyncio.sleep(0)
            assert not running.done()
            assert not exited.is_set()
            running.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(running, timeout=5)
            assert exited.is_set()
        finally:
            release.set()
            await asyncio.gather(running, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_cancel_keeps_heartbeat_and_reaper_until_native_exit(self):
        with patch("redis.Redis.from_url", side_effect=ConnectionError):
            queue = RedisTaskQueue(allow_memory_fallback=True)
        queue.push_task({"task_id": "native-job"})
        started = threading.Event()
        release = threading.Event()
        renewed = asyncio.Event()
        reaper_stopped = asyncio.Event()
        loop = asyncio.get_running_loop()
        original_renew = queue.renew_lease

        def renew(*args):
            result = original_renew(*args)
            loop.call_soon_threadsafe(renewed.set)
            return result

        async def reaper():
            try:
                await asyncio.Event().wait()
            finally:
                reaper_stopped.set()

        def handler(task):
            started.set()
            if not release.wait(timeout=10):
                raise TimeoutError("Test did not release native handler")
            return {"done": True}

        with patch.object(queue, "renew_lease", side_effect=renew), patch.object(
            queue,
            "start_reaper_task",
            side_effect=lambda **kwargs: asyncio.create_task(reaper()),
        ):
            worker = DistributedGPUWorker(
                task_queue=queue, lease_duration_sec=5, heartbeat_interval_sec=0.01
            )
            running = asyncio.create_task(worker.run_worker_loop(handler, max_tasks=1))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                running.cancel()
                renewed.clear()
                await asyncio.wait_for(renewed.wait(), timeout=5)
                assert not running.done()
                assert not reaper_stopped.is_set()
                assert not queue.is_completed("native-job")
                running.cancel()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(running, timeout=5)
                assert queue.is_completed("native-job")
                assert reaper_stopped.is_set()
                assert not worker.is_running
                assert worker.acquire_vram_lock(timeout_sec=0.1)
                worker.release_vram_lock()
            finally:
                release.set()
                if not running.done():
                    running.cancel()
                    await asyncio.gather(running, return_exceptions=True)
