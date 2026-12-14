from __future__ import annotations

import asyncio
from pathlib import Path
import time

import pytest

from src.orchestration.distributed_worker import DistributedGPUWorker
from src.orchestration.dlq_handler import DeadLetterQueue
from src.orchestration.redis_queue import RedisTaskQueue, TaskLease


class TestWorkerLeaseLifecycle:
    """Test suite verifying task leasing, renewal, and completion."""

    def test_lease_acquire_and_complete(self) -> None:
        """Verify task is leased exclusively and marked complete upon success."""
        queue = RedisTaskQueue(queue_name="test_lease_q")
        queue.clear()
        task_id = queue.push_task({"task_id": "job-1", "data": "test"})
        assert task_id == "job-1"
        leased = queue.lease_task(worker_id="worker-A", lease_duration_sec=30.0)
        assert leased is not None
        payload, lease = leased
        assert payload["task_id"] == "job-1"
        assert lease.worker_id == "worker-A"
        assert not lease.is_expired
        assert queue.lease_task(worker_id="worker-B", timeout_sec=0) is None
        assert queue.complete_task(lease) is True
        assert queue.is_completed("job-1") is True

    def test_renew_lease_success_and_tamper_rejection(self) -> None:
        """Verify lease renewal extends expiry and rejects unauthorized tokens."""
        queue = RedisTaskQueue(queue_name="test_renew_q")
        queue.clear()
        queue.push_task({"task_id": "job-renew"})
        leased = queue.lease_task(worker_id="worker-1", lease_duration_sec=5.0)
        assert leased is not None
        _, lease = leased
        old_expiry = lease.expires_at
        time.sleep(0.01)
        assert queue.renew_lease(lease, lease_duration_sec=10.0) is True
        assert lease.expires_at > old_expiry
        fake_lease = TaskLease(
            task_id="job-renew",
            worker_id="worker-2",
            lease_id="invalid-uuid",
            acquired_at=time.time(),
            expires_at=time.time() + 10.0,
        )
        assert queue.renew_lease(fake_lease) is False

    def test_stale_lease_auto_requeue(self) -> None:
        """Verify expired leases are detected by reaper and requeued."""
        queue = RedisTaskQueue(queue_name="test_reap_q", max_retries=3)
        queue.clear()
        queue.push_task({"task_id": "job-reap", "content": "data"})
        leased_old = queue.lease_task(
            worker_id="crashed-worker", lease_duration_sec=0.01
        )
        assert leased_old is not None
        time.sleep(0.02)
        reaped = queue.reap_stale_leases()
        assert "job-reap" in reaped
        leased = queue.lease_task(worker_id="new-worker", lease_duration_sec=10.0)
        assert leased is not None
        _, new_lease = leased
        assert new_lease.retry_count == 1

    def test_exhausted_retries_routed_to_dlq(self, tmp_path: Path) -> None:
        """Verify tasks exceeding max retries are routed to DeadLetterQueue."""
        dlq = DeadLetterQueue(dlq_dir=str(tmp_path / "dlq"))
        queue = RedisTaskQueue(queue_name="test_dlq_q", max_retries=2, dlq_handler=dlq)
        queue.clear()
        queue.push_task({"task_id": "failing-job", "content": "bad_data"})
        queue.lease_task(worker_id="w1", lease_duration_sec=0.01)
        time.sleep(0.02)
        queue.reap_stale_leases()
        queue.lease_task(worker_id="w2", lease_duration_sec=0.01)
        time.sleep(0.02)
        queue.reap_stale_leases()
        queue.lease_task(worker_id="w3", lease_duration_sec=0.01)
        time.sleep(0.02)
        queue.reap_stale_leases()
        assert queue.lease_task(worker_id="w4", timeout_sec=0) is None
        dlq_records = dlq.list_dead_letters()
        assert any(r.task_id == "failing-job" for r in dlq_records)

    @pytest.mark.asyncio
    async def test_worker_heartbeat_lifecycle(self) -> None:
        """Verify worker heartbeat maintains active lease during processing."""
        queue = RedisTaskQueue(queue_name="test_hb_loop_q")
        queue.clear()
        queue.push_task({"task_id": "hb-task"})
        worker = DistributedGPUWorker(
            worker_id="worker-hb",
            task_queue=queue,
            lease_duration_sec=0.06,
            heartbeat_interval_sec=0.01,
        )
        leased = queue.lease_task("worker-hb", lease_duration_sec=0.06)
        assert leased is not None
        _, lease = leased
        hb_task = asyncio.create_task(worker.heartbeat_loop(lease))
        await asyncio.sleep(0.08)
        assert not lease.is_expired
        hb_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await hb_task
