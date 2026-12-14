from __future__ import annotations

import logging
import time
from pathlib import Path

import pytest

from src.orchestration.dlq_handler import DeadLetterQueue
from src.orchestration.redis_queue import RedisTaskQueue, TaskLease


class TestRedisTaskQueue:
    """Test suite for RedisTaskQueue broker."""

    def test_push_and_pop_task(self) -> None:
        """Verify enqueuing and dequeuing tasks."""
        queue = RedisTaskQueue(queue_name="test_queue")
        queue.clear()

        task_id = queue.push_task({"audio_path": "test.wav", "title": "Test Song"})
        assert task_id is not None
        assert queue.qsize() == 1

        popped = queue.pop_task()
        assert popped is not None
        assert popped["audio_path"] == "test.wav"
        assert popped["title"] == "Test Song"
        assert queue.qsize() == 0

    def test_clear_queue(self) -> None:
        """Verify queue clearing functionality."""
        queue = RedisTaskQueue(queue_name="test_clear_queue")
        queue.push_task({"id": 1})
        queue.push_task({"id": 2})
        assert queue.qsize() == 2

        queue.clear()
        assert queue.qsize() == 0
        assert queue.pop_task() is None


class TestTaskLeases:
    """Test suite for exclusive task lease primitives."""

    def test_lease_task_grants_exclusive_lease(self) -> None:
        """Verify leasing removes a task from circulation under one holder."""
        queue = RedisTaskQueue(queue_name="lease_q")
        queue.clear()
        queue.push_task({"task_id": "t1", "audio_path": "a.wav"})

        task, lease = queue.lease_task("worker-1", lease_duration_sec=5)
        assert task["task_id"] == "t1"
        assert lease.task_id == "t1"
        assert lease.worker_id == "worker-1"
        assert not lease.is_expired
        assert queue.qsize() == 0
        assert queue.lease_task("worker-2", lease_duration_sec=5) is None

    def test_renew_lease_extends_expiry_window(self) -> None:
        """Verify heartbeat renewal pushes the expiry deadline forward."""
        queue = RedisTaskQueue(queue_name="renew_q")
        queue.clear()
        queue.push_task({"task_id": "t1"})

        _, lease = queue.lease_task("worker-1", lease_duration_sec=5)
        original_expiry = lease.expires_at
        time.sleep(0.005)

        renewed = queue.renew_lease(lease, lease_duration_sec=30)
        assert renewed is True
        assert lease.expires_at > original_expiry
        assert not lease.is_expired

    def test_renew_lease_rejects_expired_or_foreign_leases(self) -> None:
        """Verify renewal fails once expired or for non-owner lease tokens."""
        queue = RedisTaskQueue(queue_name="renew_bad_q", max_retries=3)
        queue.clear()
        queue.push_task({"task_id": "t1"})

        _, lease = queue.lease_task("worker-1", lease_duration_sec=0.01)
        time.sleep(0.02)

        forged = TaskLease(
            task_id=lease.task_id,
            worker_id="imposter",
            lease_id="forged-token",
            acquired_at=lease.acquired_at,
            expires_at=lease.expires_at,
        )
        assert queue.renew_lease(forged, lease_duration_sec=30) is False

    def test_complete_task_is_owner_gated_and_idempotent(self) -> None:
        """Verify only the lease owner can complete and repeats are no-ops."""
        queue = RedisTaskQueue(queue_name="complete_q")
        queue.clear()
        queue.push_task({"task_id": "t1"})

        _, lease = queue.lease_task("worker-1", lease_duration_sec=30)

        foreign = TaskLease(
            task_id=lease.task_id,
            worker_id="imposter",
            lease_id="forged-token",
            acquired_at=lease.acquired_at,
            expires_at=lease.expires_at,
        )
        assert queue.complete_task(foreign) is False
        assert queue.is_completed("t1") is False
        assert queue.renew_lease(lease, lease_duration_sec=30) is True

        assert queue.complete_task(lease) is True
        assert queue.is_completed("t1") is True
        assert queue.complete_task(lease) is False

    def test_completed_tasks_never_leased_again(self) -> None:
        """Verify completed tasks are skipped so work is never redelivered."""
        queue = RedisTaskQueue(queue_name="exactly_once_q")
        queue.clear()
        queue.push_task({"task_id": "t1"})
        queue.push_task({"task_id": "t2"})

        _, lease = queue.lease_task("worker-1", lease_duration_sec=30)
        assert queue.complete_task(lease) is True

        task, _ = queue.lease_task("worker-1", lease_duration_sec=30)
        assert task is not None
        assert task["task_id"] == "t2"

    def test_fail_task_requeues_then_dead_letters(self) -> None:
        """Verify failures consume retry budget before terminal drop."""
        queue = RedisTaskQueue(queue_name="fail_q", max_retries=1)
        queue.clear()
        queue.push_task({"task_id": "t1"})

        task, lease = queue.lease_task("worker-1", lease_duration_sec=30)
        outcome = queue.fail_task(lease, ValueError("transient"))
        assert outcome == "requeued"
        assert queue.qsize() == 1

        task, lease = queue.lease_task("worker-1", lease_duration_sec=30)
        assert task is not None
        assert task.get("retry_count") == 1

        outcome = queue.fail_task(lease, ValueError("still failing"))
        assert outcome == "dead_lettered"
        assert queue.qsize() == 0
        assert queue.is_completed("t1") is False


class TestStaleLeaseReaper:
    """Test suite for stale lease recovery."""

    def test_reaper_requeues_expired_lease(self) -> None:
        """Verify abandoned work becomes available after lease expiry."""
        queue = RedisTaskQueue(queue_name="reap_requeue_q", max_retries=3)
        queue.clear()
        queue.push_task({"task_id": "lost-1"})

        queue.lease_task("crashed-worker", lease_duration_sec=0.01)
        time.sleep(0.02)

        handled = queue.reap_stale_leases()
        assert len(handled) == 1
        assert handled[0]["task_id"] == "lost-1"
        assert handled[0]["action"] == "requeued"

        task, _ = queue.lease_task("successor", lease_duration_sec=30)
        assert task is not None
        assert task["task_id"] == "lost-1"
        assert task.get("retry_count") == 1

    def test_reaper_dead_letters_after_retry_budget(self, tmp_path: Path) -> None:
        """Verify repeatedly abandoned tasks exhaust into the reaper DLQ."""
        dlq = DeadLetterQueue(quarantine_dir=tmp_path / "dlq")
        queue = RedisTaskQueue(queue_name="reap_dlq_q", max_retries=1, dlq_handler=dlq)
        queue.clear()
        queue.push_task({"task_id": "flaky"})

        queue.lease_task("w", lease_duration_sec=0.01)
        time.sleep(0.02)
        first = queue.reap_stale_leases()
        assert first[0]["action"] == "requeued"

        queue.lease_task("w", lease_duration_sec=0.01)
        time.sleep(0.02)
        second = queue.reap_stale_leases()
        assert second[0]["action"] == "dead_lettered"
        assert queue.lease_task("w", lease_duration_sec=1) is None

    def test_reaper_respects_active_leases(self) -> None:
        """Verify the reaper never touches leases that are still valid."""
        queue = RedisTaskQueue(queue_name="reap_active_q")
        queue.clear()
        queue.push_task({"task_id": "busy"})

        _, lease = queue.lease_task("live-worker", lease_duration_sec=60)
        handled = queue.reap_stale_leases()
        assert handled == []
        assert queue.renew_lease(lease, lease_duration_sec=60) is True
        assert queue.qsize() == 0


class TestDeadLetterRouting:
    """Test suite for dead-letter routing of exhausted tasks."""

    def test_failed_task_routes_to_dlq_with_diagnostics(self, tmp_path: Path) -> None:
        """Verify dead-lettered tasks produce diagnostic records safely."""
        dlq = DeadLetterQueue(quarantine_dir=tmp_path / "dlq")
        queue = RedisTaskQueue(queue_name="route_dlq_q", max_retries=0, dlq_handler=dlq)
        queue.clear()
        queue.push_task({"task_id": "poison", "audio_path": "song.wav"})

        _, lease = queue.lease_task("worker-1", lease_duration_sec=30)
        outcome = queue.fail_task(lease, RuntimeError("kaboom"))

        assert outcome == "dead_lettered"
        records = dlq.list_quarantined_jobs()
        assert len(records) == 1
        assert records[0]["error_message"] == "kaboom"
        assert records[0]["metadata"]["task"]["task_id"] == "poison"
        assert (tmp_path / "dlq" / "redis-task-poison_error.json").exists()
        assert queue.qsize() == 0

    def test_dead_letter_without_sink_logs_and_drops(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Verify exhaustion without a DLQ handler drops with an error log."""
        queue = RedisTaskQueue(queue_name="no_sink_q", max_retries=0)
        queue.clear()
        queue.push_task({"task_id": "orphan"})

        _, lease = queue.lease_task("worker-1", lease_duration_sec=30)
        with caplog.at_level(logging.ERROR):
            outcome = queue.fail_task(lease, RuntimeError("boom"))
        assert outcome == "dead_lettered"
        assert any("exhausted retries" in rec.message for rec in caplog.records)
