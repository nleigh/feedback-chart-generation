from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
from unittest.mock import patch

import pytest

from src.orchestration.redis_queue import RedisTaskQueue


@pytest.fixture
def broker():
    """Control time without relying on millisecond scheduler timing."""
    clock = [1000.0]
    with patch("redis.Redis.from_url", side_effect=ConnectionError):
        queue = RedisTaskQueue(allow_memory_fallback=True, clock=lambda: clock[0])
    return queue, clock


class TestAtomicMemoryTransitions:
    """Exercise the reference transition contract with concurrent callers."""

    def test_competing_claims_grant_one_detached_lease(self, broker):
        queue, _ = broker
        queue.push_task({"task_id": "one", "items": []})
        with ThreadPoolExecutor(max_workers=8) as pool:
            claims = list(
                pool.map(
                    lambda worker: queue.lease_task(str(worker), timeout_sec=0),
                    range(16),
                )
            )
        granted = [claim for claim in claims if claim]
        assert len(granted) == 1
        payload, lease = granted[0]
        assert payload["items"] == []
        lease.expires_at = -1
        assert queue.get_record("one")["lease"]["expires_at"] > 1000

    def test_expiry_inspection_preserves_recovery_and_fences_old_owner(self, broker):
        queue, clock = broker
        queue.push_task({"task_id": "recover", "source": "original"})
        _, old = queue.lease_task("old", lease_duration_sec=1)
        clock[0] += 2
        assert not queue.renew_lease(old)
        assert not queue.complete_task(old)
        assert queue.get_record("recover")["task_json"]
        assert queue.reap_stale_leases()[0]["action"] == "requeued"
        payload, current = queue.lease_task("new")
        assert payload["source"] == "original"
        assert not queue.renew_lease(old)
        assert not queue.complete_task(old)
        assert queue.fail_task(old, "late failure") == "lost"
        assert queue.get_record("recover")["lease"]["lease_id"] == current.lease_id
        assert queue.complete_task(current)

    def test_concurrent_reapers_requeue_once(self, broker):
        queue, clock = broker
        queue.push_task({"task_id": "reap"})
        queue.lease_task("old", lease_duration_sec=1)
        clock[0] += 2
        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(lambda _: queue.reap_stale_leases(), range(16)))
        assert sum(len(result) for result in outcomes) == 1
        assert queue.qsize() == 1
        assert queue.get_record("reap")["retry_count"] == 1

    def test_completion_and_failure_have_one_winner(self, broker):
        queue, _ = broker
        queue.push_task({"task_id": "settle"})
        _, lease = queue.lease_task("worker")
        barrier = threading.Barrier(2)

        def complete():
            barrier.wait(timeout=5)
            return queue.complete_task(lease)

        def fail():
            barrier.wait(timeout=5)
            return queue.fail_task(lease, "failed")

        with ThreadPoolExecutor(max_workers=2) as pool:
            completed, failed = pool.submit(complete), pool.submit(fail)
            result = (completed.result(), failed.result())
        assert result in {(True, "lost"), (False, "requeued")}
        assert queue.qsize() == (0 if result[0] else 1)

    def test_live_payload_outlasts_original_ttl(self, broker):
        queue, clock = broker
        queue.push_task({"task_id": "long", "source": "preserved"})
        _, lease = queue.lease_task("worker", lease_duration_sec=10, payload_ttl_sec=1)
        for _ in range(10):
            clock[0] += 5
            assert queue.renew_lease(lease, lease_duration_sec=10)
        clock[0] += 20
        queue.reap_stale_leases()
        payload, _ = queue.lease_task("successor")
        assert payload["source"] == "preserved"

    def test_failed_dlq_export_keeps_recoverable_record(self, broker):
        queue, _ = broker
        queue.push_task({"task_id": "poison", "source": "preserved"})
        _, lease = queue.lease_task("worker")

        class UnavailableSink:
            def quarantine_failed_job(self, **kwargs):
                raise OSError("disk unavailable")

        assert (
            queue.fail_task(
                lease, "bad data", max_retries=0, dlq_handler=UnavailableSink()
            )
            == "dead_lettered"
        )
        record = queue.get_record("poison")
        assert record["state"] == "dead_lettered"
        assert '"source":"preserved"' in record["task_json"]
        assert queue.qsize() == 0

    def test_record_limit_preserves_completed_identity(self, broker):
        queue, _ = broker
        queue.max_records = 1
        queue.push_task({"task_id": "first"})
        _, lease = queue.lease_task("worker")
        assert queue.complete_task(lease)
        assert queue.push_task({"task_id": "first"}) == "first"
        with pytest.raises(RuntimeError, match="capacity"):
            queue.push_task({"task_id": "second"})
        assert queue.is_completed("first")

    @pytest.mark.parametrize(
        "operation", ["read", "claim", "renew", "complete", "reap", "clear", "size"]
    )
    def test_mid_operation_failure_never_changes_broker(self, broker, operation):
        queue, _ = broker

        class Disconnected:
            def eval(self, *args):
                raise ConnectionError("reply lost")

        connection = Disconnected()
        queue.redis_client = connection
        with pytest.raises(RuntimeError, match="outcome is unknown"):
            queue._transition(operation)
        assert queue.redis_client is connection
        assert not queue._records
