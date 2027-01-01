from __future__ import annotations

import asyncio
from dataclasses import replace
import threading
from typing import Any
from unittest.mock import Mock, patch

import pytest
import redis

from src.orchestration.distributed_worker import DistributedGPUWorker
from src.orchestration.owned_call import run_owned_call
from src.orchestration.redis_queue import (
    BrokerOutcomeUnknown,
    RedisTaskQueue,
    TaskLease,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("lost_reply", [False, True])
async def test_shutdown_during_claim(lost_reply: bool) -> None:
    """Drain a pending reply without starting the handler or guessing ownership."""
    queue = RedisTaskQueue(max_retries=0)
    queue.push_task({"task_id": "first"})
    queue.push_task({"task_id": "second"})
    worker = DistributedGPUWorker(task_queue=queue)
    claim = queue.lease_task
    claimed = threading.Event()
    release = threading.Event()
    handler = Mock(return_value={})

    def delayed_claim(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], TaskLease]:
        result = claim(*args, **kwargs)
        assert result is not None
        claimed.set()
        assert release.wait(5)
        if lost_reply:
            raise BrokerOutcomeUnknown("claim") from redis.ConnectionError()
        return result

    with patch.object(queue, "lease_task", delayed_claim):
        running = asyncio.create_task(worker.run_worker_loop(handler))
        try:
            assert await asyncio.to_thread(claimed.wait, 3)
            running.cancel()
            await asyncio.sleep(0)
            running.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(running, 5)
        finally:
            release.set()
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)

    handler.assert_not_called()
    if lost_reply:
        record = queue.get_record("first")
        assert record and record["state"] == "leased"
        assert queue.qsize() == 1
        return
    assert queue.qsize() == 2
    successor = claim("successor")
    assert successor is not None
    assert successor[1].task_id == "first"
    assert successor[1].retry_count == 0


def test_return_unstarted_is_fenced_and_idempotent() -> None:
    """Reject stale, foreign and repeated returns without changing the queue."""
    queue = RedisTaskQueue()
    queue.push_task({"task_id": "job"})
    first = queue.lease_task("worker")
    assert first is not None
    _, old = first
    assert not queue.return_unstarted(replace(old, worker_id="other"))
    assert queue.return_unstarted(old)
    assert not queue.return_unstarted(old)
    second = queue.lease_task("worker")
    assert second is not None
    assert not queue.return_unstarted(old)
    assert not queue.complete_task(old)
    assert queue.complete_task(second[1])
    assert not queue.return_unstarted(second[1])
    assert queue.qsize() == 0


@pytest.mark.asyncio
async def test_ambiguous_claim_is_recovered_by_reaper() -> None:
    """Never guess a lost claim identity or replay the original command."""
    queue = RedisTaskQueue()
    queue.push_task({"task_id": "orphan"})
    worker = DistributedGPUWorker(task_queue=queue, lease_duration_sec=0.2)
    original = queue.lease_task
    handler = Mock(return_value={})
    lost = False

    def claim(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], TaskLease] | None:
        nonlocal lost
        leased = original(*args, **kwargs)
        if not lost:
            assert leased is not None
            lost = True
            raise BrokerOutcomeUnknown("claim") from redis.TimeoutError()
        return leased

    with patch.object(queue, "lease_task", claim):
        results = await asyncio.wait_for(worker.run_worker_loop(handler, 1), 5)
    assert results[0]["status"] == "completed"
    handler.assert_called_once()
    assert handler.call_args.args[0]["retry_count"] == 1
    assert queue.is_completed("orphan")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        redis.ResponseError("Invalid queue schema"),
        redis.AuthenticationError("Authentication failed"),
    ],
)
async def test_invalid_configuration_stops_worker(error: Exception) -> None:
    """Avoid polling forever on an incompatible schema or rejected credentials."""
    queue = RedisTaskQueue()
    worker = DistributedGPUWorker(task_queue=queue)
    queue.redis_client = Mock()
    queue.redis_client.eval.side_effect = error
    with pytest.raises(BrokerOutcomeUnknown):
        await asyncio.wait_for(worker.run_worker_loop(), 2)
    assert not worker.is_running


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        redis.ConnectionError(),
        redis.exceptions.ReadOnlyError(),
        redis.exceptions.MasterDownError("Primary unavailable"),
    ],
)
async def test_heartbeat_resumes_after_lost_renewal_reply(error: Exception) -> None:
    """Keep renewing the same lease after a transient transport error."""
    queue = RedisTaskQueue()
    queue.push_task({"task_id": "job"})
    worker = DistributedGPUWorker(task_queue=queue, heartbeat_interval_sec=0.01)
    renewed = threading.Event()
    original = queue.renew_lease
    tokens: list[str] = []

    def renew(lease: TaskLease, duration: float) -> bool:
        tokens.append(lease.lease_id)
        result = original(lease, duration)
        if len(tokens) == 1:
            raise BrokerOutcomeUnknown("renew") from error
        renewed.set()
        return result

    def handler(task: dict[str, Any]) -> dict[str, Any]:
        assert renewed.wait(2)
        return {}

    with patch.object(queue, "renew_lease", renew):
        results = await asyncio.wait_for(worker.run_worker_loop(handler, 1), 5)
    assert len(set(tokens)) == 1
    assert results[0]["status"] == "completed"
    assert queue.is_completed("job")


@pytest.mark.asyncio
async def test_lost_failure_reply_does_not_double_charge_retry() -> None:
    """Let Redis own the outcome even when the failure response is lost."""
    queue = RedisTaskQueue(max_retries=1)
    queue.push_task({"task_id": "retry"})
    worker = DistributedGPUWorker(task_queue=queue)
    original = queue.fail_task
    handler = Mock(side_effect=[ValueError("retry me"), {}])

    def fail(*args: Any, **kwargs: Any) -> str:
        assert original(*args, **kwargs) == "requeued"
        raise BrokerOutcomeUnknown("fail") from redis.ConnectionError()

    with patch.object(queue, "fail_task", fail):
        results = await asyncio.wait_for(worker.run_worker_loop(handler, 2), 5)
    assert [r["status"] for r in results] == ["broker_unknown", "completed"]
    assert handler.call_args.args[0]["retry_count"] == 1
    assert queue.is_completed("retry")


@pytest.mark.asyncio
async def test_worker_honours_supplied_queue_budget() -> None:
    """Inherit the configured queue budget for handler errors."""
    queue = RedisTaskQueue(max_retries=0)
    queue.push_task({"task_id": "poison"})
    worker = DistributedGPUWorker(task_queue=queue)
    results = await worker.run_worker_loop(Mock(side_effect=ValueError("bad")), 1)
    assert results[0]["lease_action"] == "dead_lettered"
    assert queue.qsize() == 0


@pytest.mark.asyncio
async def test_worker_override_applies_to_lease_expiry() -> None:
    """Apply the worker's explicit budget when reaping an abandoned claim."""
    now = [100.0]
    queue = RedisTaskQueue(max_retries=3, clock=lambda: now[0])
    queue.push_task({"task_id": "expired"})
    assert queue.lease_task("old", lease_duration_sec=1)
    now[0] += 2
    worker = DistributedGPUWorker(
        task_queue=queue, max_retries=0, heartbeat_interval_sec=0.01
    )
    handler = Mock(return_value={})
    running = asyncio.create_task(worker.run_worker_loop(handler))
    try:
        async with asyncio.timeout(3):
            while True:
                record = queue.get_record("expired")
                assert record is not None
                if record["state"] != "leased":
                    break
                await asyncio.sleep(0.01)
        assert record["state"] == "dead_lettered"
        handler.assert_not_called()
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_broker_call_cannot_restart_loop_on_error() -> None:
    """Preserve cancellation if a native call fails while draining."""
    started = threading.Event()
    release = threading.Event()

    def delayed_failure() -> None:
        started.set()
        assert release.wait(5)
        raise BrokerOutcomeUnknown("renew") from redis.TimeoutError()

    running = asyncio.create_task(run_owned_call(delayed_failure))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        running.cancel()
        await asyncio.sleep(0)
        running.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError) as error:
            await running
        assert isinstance(error.value.__cause__, BrokerOutcomeUnknown)
    finally:
        release.set()
        await asyncio.gather(running, return_exceptions=True)
