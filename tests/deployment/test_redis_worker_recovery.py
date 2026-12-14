from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Iterator
import multiprocessing
import os
from pathlib import Path
import threading
from typing import Any
from uuid import uuid4

import pytest

from src.orchestration.distributed_worker import DistributedGPUWorker
from src.orchestration.redis_queue import RedisTaskQueue, TaskLease

pytestmark = pytest.mark.integration


@pytest.fixture
def broker() -> Iterator[RedisTaskQueue]:
    """Use only an explicitly provisioned Redis and a fresh test namespace."""
    url = os.environ.get("FEEDBACK_TEST_REDIS_URL")
    if not url:
        pytest.skip("Set FEEDBACK_TEST_REDIS_URL to an isolated Redis instance")
    queue = RedisTaskQueue(url, f"recovery-{uuid4().hex}", allow_memory_fallback=False)
    try:
        yield queue
    finally:
        queue.clear()
        queue.redis_client.close()


def _crash_worker(url: str, namespace: str, root: Path) -> None:
    def crash(task: dict[str, Any]) -> dict[str, Any]:
        (Path(task["output_dir"]) / "partial.feedpak").write_bytes(b"unfinished")
        os._exit(23)

    queue = RedisTaskQueue(url, namespace, allow_memory_fallback=False)
    worker = DistributedGPUWorker(
        "worker-0", queue, publication_root=root, lease_duration_sec=0.5
    )
    asyncio.run(worker.run_worker_loop(crash, max_tasks=1))


def _publish(task: dict[str, Any]) -> dict[str, Any]:
    task_id = task["task_id"]
    if task_id == "poison" or (task_id == "job-0" and not task["retry_count"]):
        raise ValueError("Synthetic failure")
    path = Path(task["output_dir"]) / "result.feedpak"
    path.write_bytes(task_id.encode())
    return {"artifact": path}


def test_redis_return_fences_reused_worker_id(broker: RedisTaskQueue) -> None:
    """The same worker name cannot release or complete a successor's lease."""
    broker.push_task({"task_id": "claim"})
    first = broker.lease_task("worker")
    assert first is not None
    old = first[1]
    assert broker.return_unstarted(old)
    assert not broker.return_unstarted(old)
    current = broker.lease_task("worker")
    assert current is not None and current[1].retry_count == 0
    assert not broker.return_unstarted(old)
    assert not broker.complete_task(old)
    assert broker.complete_task(current[1])
    assert broker.qsize() == 0


@pytest.mark.asyncio
async def test_redis_worker_restart_and_drain_under_load(
    broker: RedisTaskQueue, tmp_path: Path
) -> None:
    """Recover a crashed process while a cancelled worker drains under load."""
    broker.push_task({"task_id": "orphan"})
    child = multiprocessing.get_context("spawn").Process(
        target=_crash_worker, args=(broker.redis_url, broker.queue_name, tmp_path)
    )
    child.start()
    try:
        child.join(15)
        assert child.exitcode == 23
    finally:
        if child.is_alive():
            child.kill()
            child.join(5)
        child.close()
    record = broker.get_record("orphan")
    assert record and record["state"] == "leased"
    abandoned = TaskLease(**record["lease"])
    assert broker.get_publication("orphan") is None

    def make_worker(name: str) -> DistributedGPUWorker:
        queue = RedisTaskQueue(
            broker.redis_url,
            broker.queue_name,
            allow_memory_fallback=False,
            max_retries=1,
        )
        return DistributedGPUWorker(
            name,
            queue,
            publication_root=tmp_path,
            lease_duration_sec=1.5,
            heartbeat_interval_sec=0.1,
        )

    started = threading.Event()
    release = threading.Event()

    def blocked(task: dict[str, Any]) -> dict[str, Any]:
        started.set()
        assert release.wait(40)
        return _publish(task)

    broker.push_task({"task_id": "draining"})
    jobs = [f"job-{i}" for i in range(128)]
    for identifier in [*jobs, "poison"]:
        broker.push_task({"task_id": identifier})
    draining = make_worker("draining-worker")
    pool = [make_worker(f"worker-{i}") for i in range(4)]
    running = asyncio.create_task(draining.run_worker_loop(blocked))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        running.cancel()
        await asyncio.sleep(0)
        running.cancel()
        attempts = len(jobs) + 1 + 1 + 2
        async with asyncio.timeout(30), asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(
                    worker.run_worker_loop(_publish, attempts // len(pool))
                )
                for worker in pool
            ]
            while True:
                active = await asyncio.to_thread(broker.get_record, "draining")
                assert active and active["state"] == "leased"
                lease = active["lease"]
                if (
                    lease["expires_at"] - lease["acquired_at"]
                    > 2 * draining.lease_duration_sec
                ):
                    break
                await asyncio.sleep(0.05)
        assert not running.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, 5)
    finally:
        release.set()
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        for worker in [draining, *pool]:
            worker.task_queue.redis_client.close()

    results = [row for task in tasks for row in task.result()]
    assert Counter(row["lease_action"] for row in results) == {
        "completed": len(jobs) + 1,
        "requeued": 2,
        "dead_lettered": 1,
    }
    assert not broker.renew_lease(abandoned)
    assert not broker.complete_task(abandoned)
    assert broker.fail_task(abandoned, "late") == "lost"
    assert broker.qsize() == 0
    poison = broker.get_record("poison")
    assert poison and poison["state"] == "dead_lettered" and poison["retry_count"] == 2
    assert broker.get_publication("poison") is None
    for identifier in [*jobs, "orphan", "draining"]:
        record = broker.get_record(identifier)
        assert record and record["state"] == "completed"
        assert record["retry_count"] == int(identifier in {"orphan", "job-0"})
        receipt = record["publication"]
        assert record["completed_lease_id"] == Path(receipt["path"]).parent.name
        assert (
            draining.publication_store.verify(receipt).read_bytes()
            == identifier.encode()
        )
