"""Keep lease renewal and worker reservation until a processing thread ends."""

from __future__ import annotations

import asyncio
import threading

import pytest

from src.orchestration.distributed_worker import DistributedGPUWorker
from src.orchestration.redis_queue import RedisTaskQueue


class TestWorkerCancellationOwnership:
    """Exercise cancellation against a real blocked executor thread."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", [False, True])
    async def test_heartbeat_and_reservation_survive_repeated_cancel(
        self, monkeypatch, failure
    ):
        import redis

        def offline(*args, **kwargs):
            raise ConnectionError("isolated memory queue fixture")

        monkeypatch.setattr(redis.Redis, "from_url", offline)
        queue = RedisTaskQueue(
            queue_name="owned-cancel-fixture", allow_memory_fallback=True
        )
        queue.push_task({"task_id": "first"})
        queue.push_task({"task_id": "second"})
        worker = DistributedGPUWorker(
            task_queue=queue,
            lease_duration_sec=0.3,
            heartbeat_interval_sec=0.02,
        )
        started = threading.Event()
        release = threading.Event()
        exited = threading.Event()
        renewals = []
        original = queue.renew_lease

        def renew(lease, duration):
            renewals.append(lease.lease_id)
            return original(lease, duration)

        def handler(task):
            started.set()
            try:
                if not release.wait(10):
                    raise RuntimeError("fixture release deadline expired")
                if failure:
                    raise ValueError("ordinary handler failure")
                return {"owned": True}
            finally:
                exited.set()

        monkeypatch.setattr(queue, "renew_lease", renew)
        running = asyncio.create_task(worker.run_worker_loop(handler, max_tasks=1))
        try:
            assert await asyncio.to_thread(started.wait, 3)
            running.cancel()
            await asyncio.sleep(0.01)
            running.cancel()
            before = len(renewals)
            await asyncio.sleep(0.4)
            assert not running.done() and not exited.is_set()
            assert worker._vram_lock.locked()
            assert len(renewals) > before
            assert queue.reap_stale_leases() == []
            assert not queue.is_completed("first")
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await running
            assert exited.is_set()
            assert worker.is_running is False
            assert not worker._vram_lock.locked()
            assert queue.is_completed("first") is not failure
            after = len(renewals)
            await asyncio.sleep(0.06)
            assert len(renewals) == after
        finally:
            release.set()
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)
