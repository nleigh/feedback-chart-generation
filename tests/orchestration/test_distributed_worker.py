from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path

import pytest

from src.orchestration.distributed_worker import DistributedGPUWorker
from src.orchestration.dlq_handler import DeadLetterQueue
from src.orchestration.redis_queue import RedisTaskQueue


class TestDistributedGPUWorker:
    """Test suite for DistributedGPUWorker execution loop."""

    def test_vram_lock_reservation(self) -> None:
        """Verify GPU VRAM lock acquisition and release."""
        worker = DistributedGPUWorker(worker_id="test-node-1")
        assert worker.acquire_vram_lock(timeout_sec=0.1) is True
        assert worker.acquire_vram_lock(timeout_sec=0.01) is False
        worker.release_vram_lock()
        assert worker.acquire_vram_lock(timeout_sec=0.1) is True
        worker.release_vram_lock()

    def test_process_single_task_success(self) -> None:
        """Verify processing a single task successfully updates status."""
        worker = DistributedGPUWorker(worker_id="test-node-1")
        task = {"task_id": "job-101", "audio_path": "path/to/song.wav"}

        result = worker.process_single_task(
            task, handler=lambda payload: {"audio_path": payload["audio_path"]}
        )
        assert result["status"] == "completed"
        assert result["task_id"] == "job-101"
        assert result["worker_id"] == "test-node-1"
        assert worker.processed_tasks_count == 1

    @pytest.mark.asyncio
    async def test_run_worker_loop(self) -> None:
        """Verify worker loop processes queued tasks until max_tasks is reached."""
        queue = RedisTaskQueue(queue_name="test_worker_queue")
        queue.clear()
        queue.push_task({"task_id": "t1", "audio_path": "track1.wav"})
        queue.push_task({"task_id": "t2", "audio_path": "track2.wav"})

        worker = DistributedGPUWorker(worker_id="worker-async", task_queue=queue)
        results = await worker.run_worker_loop(
            handler=lambda payload: {"audio_path": payload["audio_path"]},
            max_tasks=2,
        )

        assert len(results) == 2
        assert results[0]["status"] == "completed"
        assert results[1]["status"] == "completed"


class TestWorkerLeasesAndHeartbeat:
    """Test suite for lease settlement, heartbeats, and crash recovery."""

    @pytest.mark.asyncio
    async def test_heartbeat_keeps_lease_alive_past_deadline(self) -> None:
        """Verify periodic renewal outlives the original lease window."""
        queue = RedisTaskQueue(queue_name="heartbeat_q")
        queue.clear()
        queue.push_task({"task_id": "long-job"})

        worker = DistributedGPUWorker(
            worker_id="hb-worker",
            task_queue=queue,
            lease_duration_sec=0.06,
            heartbeat_interval_sec=0.01,
        )
        _, lease = await asyncio.to_thread(queue.lease_task, "hb-worker", 0.06, 1)

        heartbeat = asyncio.create_task(worker.heartbeat_loop(lease))
        await asyncio.sleep(0.08)
        heartbeat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await heartbeat

        assert not lease.is_expired
        assert await asyncio.to_thread(queue.renew_lease, lease, 30.0) is True

    @pytest.mark.asyncio
    async def test_worker_loop_settles_completion_under_lease(self) -> None:
        """Verify successful processing terminates the task permanently."""
        queue = RedisTaskQueue(queue_name="settle_q", max_retries=3)
        queue.clear()
        queue.push_task({"task_id": "t1"})
        queue.push_task({"task_id": "t2"})

        worker = DistributedGPUWorker(
            worker_id="lease-worker",
            task_queue=queue,
            lease_duration_sec=30,
        )
        results = await worker.run_worker_loop(
            handler=lambda payload: {"done": payload["task_id"]}, max_tasks=2
        )

        assert [r["lease_action"] for r in results] == ["completed", "completed"]
        assert queue.is_completed("t1") is True
        assert queue.is_completed("t2") is True
        assert queue.qsize() == 0

    @pytest.mark.asyncio
    async def test_worker_never_republishes_completed_tasks(self) -> None:
        """Verify completed work is skipped instead of processed twice."""
        queue = RedisTaskQueue(queue_name="once_only_q", max_retries=3)
        queue.clear()
        queue.push_task({"task_id": "t1"})
        queue.push_task({"task_id": "t2"})

        worker = DistributedGPUWorker(
            worker_id="once-worker",
            task_queue=queue,
            lease_duration_sec=30,
        )
        first = await worker.run_worker_loop(
            handler=lambda payload: {"ok": True}, max_tasks=1
        )
        assert first[0]["task_id"] in {"t1", "t2"}
        done_id = first[0]["task_id"]

        queue.push_task({"task_id": done_id})
        second = await worker.run_worker_loop(
            handler=lambda payload: {"ok": True}, max_tasks=1
        )
        assert second[0]["task_id"] != done_id

    @pytest.mark.asyncio
    async def test_failed_task_dead_letters_via_worker_loop(
        self, tmp_path: Path
    ) -> None:
        """Verify handler failures route exhausted tasks to the DLQ."""

        def exploding_handler(payload: dict) -> dict:
            raise ValueError(f"cannot process {payload['task_id']}")

        dlq = DeadLetterQueue(quarantine_dir=tmp_path / "dlq")
        queue = RedisTaskQueue(queue_name="dlq_worker_q", dlq_handler=dlq)
        queue.clear()
        queue.push_task({"task_id": "poison"})

        worker = DistributedGPUWorker(
            worker_id="doomed-worker",
            task_queue=queue,
            lease_duration_sec=30,
            max_retries=0,
            dlq_handler=dlq,
        )
        results = await worker.run_worker_loop(handler=exploding_handler, max_tasks=1)

        assert results[0]["status"] == "failed"
        assert results[0]["lease_action"] == "dead_lettered"
        records = dlq.list_quarantined_jobs()
        assert len(records) == 1
        assert records[0]["metadata"]["task"]["task_id"] == "poison"
        assert queue.qsize() == 0

    @pytest.mark.asyncio
    async def test_lost_work_recovers_after_lease_expiry(self) -> None:
        """Verify abandoned leases requeue so another worker finishes the job."""
        queue = RedisTaskQueue(queue_name="recovery_q", max_retries=3)
        queue.clear()
        queue.push_task({"task_id": "orphan-task"})

        crashed = DistributedGPUWorker(
            worker_id="crashed-worker",
            task_queue=queue,
            lease_duration_sec=0.02,
        )
        leased = await asyncio.to_thread(queue.lease_task, crashed.worker_id, 0.02, 1)
        assert leased is not None

        await asyncio.sleep(0.04)
        recovered = await asyncio.to_thread(queue.reap_stale_leases)
        assert [entry["action"] for entry in recovered] == ["requeued"]

        successor = DistributedGPUWorker(
            worker_id="successor-worker",
            task_queue=queue,
            lease_duration_sec=30,
        )
        results = await successor.run_worker_loop(
            handler=lambda payload: {"recovered": True}, max_tasks=1
        )
        assert results[0]["task_id"] == "orphan-task"
        assert results[0]["status"] == "completed"
        assert successor.processed_tasks_count == 1
