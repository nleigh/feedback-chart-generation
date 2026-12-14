from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from pathlib import Path
import signal
import threading
from typing import Any, Callable
from uuid import uuid4

from src.orchestration.dlq_handler import DeadLetterQueue
from src.orchestration.owned_call import run_owned_call, wait_owned_task
from src.orchestration.publication_store import PublicationStore
from src.orchestration.redis_queue import (
    BrokerOutcomeUnknown,
    RedisTaskQueue,
    TaskLease,
)

logger = logging.getLogger(__name__)


class DistributedGPUWorker:
    """Worker node agent managing distributed GPU pipeline task execution.

    Tasks are consumed under exclusive leases with a periodic heartbeat
    that renews the lease while long-running work executes. Successful
    tasks are terminally completed; failed tasks are requeued or routed to
    the dead-letter queue once the retry budget is exhausted. Per-node GPU
    VRAM lock reservations remain enforced.

    Parameters:
        worker_id: Unique identifier string for this worker instance.
        task_queue: Target task queue broker, by default None.
        max_vram_gb: VRAM allocation limit in GB for reservation check,
            by default 31.0.
        lease_duration_sec: Validity window for each acquired task lease,
            by default 30.0.
        heartbeat_interval_sec: Delay between lease renewal heartbeats. Defaults
            to one third of the lease duration with a 0.05 second floor.
        max_retries: Override the queue retry budget for failures and expiry.
        dlq_handler: Dead-letter sink for exhausted tasks, by default None.
    """

    def __init__(
        self,
        worker_id: str = "gpu-worker-1",
        task_queue: RedisTaskQueue | None = None,
        max_vram_gb: float = 31.0,
        lease_duration_sec: float = 30.0,
        heartbeat_interval_sec: float | None = None,
        max_retries: int | None = None,
        dlq_handler: DeadLetterQueue | None = None,
        publication_root: str | Path | None = None,
    ) -> None:
        self.worker_id = worker_id
        self.task_queue = task_queue or RedisTaskQueue(
            max_retries=3 if max_retries is None else max_retries,
            dlq_handler=dlq_handler,
        )
        self.max_vram_gb = max_vram_gb
        self.lease_duration_sec = lease_duration_sec
        self.heartbeat_interval_sec = heartbeat_interval_sec or max(
            lease_duration_sec / 3.0, 0.05
        )
        self.max_retries = (
            self.task_queue.max_retries if max_retries is None else max_retries
        )
        self.dlq_handler = dlq_handler
        self._vram_lock = threading.Lock()
        self.is_running = False
        self.processed_tasks_count = 0
        self.publication_store = PublicationStore(
            publication_root
            or os.environ.get("PIPELINE_PUBLICATION_ROOT", "data/distributed")
        )

    def acquire_vram_lock(self, timeout_sec: float = 5.0) -> bool:
        """Acquire single-worker GPU VRAM reservation lock.

        Parameters:
            timeout_sec: Timeout in seconds to acquire lock, by default 5.0.

        Returns:
            bool: True if lock was successfully acquired, else False.
        """
        return self._vram_lock.acquire(timeout=timeout_sec)

    def release_vram_lock(self) -> None:
        """Release single-worker GPU VRAM reservation lock."""
        if self._vram_lock.locked():
            self._vram_lock.release()

    async def heartbeat_loop(self, lease: TaskLease) -> None:
        """Renew a held lease periodically until cancelled or lost.

        Runs as a background asyncio task while leased work executes so the
        broker never mistakes a busy worker for a dead one.

        Parameters:
            lease: Lease obtained from :meth:`RedisTaskQueue.lease_task`.
        """
        while True:
            await asyncio.sleep(self.heartbeat_interval_sec)
            try:
                renewed = await run_owned_call(
                    self.task_queue.renew_lease, lease, self.lease_duration_sec
                )
            except BrokerOutcomeUnknown as exc:
                if not exc.is_transport_error:
                    raise
                logger.warning(
                    "Renewal unconfirmed for %s, retrying with the same lease",
                    lease.task_id,
                )
                continue
            if not renewed:
                logger.warning(
                    "Heartbeat lost lease on task %s; stopping renewals",
                    lease.task_id,
                )
                return

    def process_single_task(
        self,
        task: dict[str, Any],
        handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        lease: TaskLease | None = None,
    ) -> dict[str, Any]:
        """Execute processing for a single task payload under GPU VRAM lock.

        When a lease is supplied the outcome is settled against the broker:
        success terminates the task permanently and failure triggers
        requeue or dead-letter routing per retry budget.

        Parameters:
            task: Task parameters dictionary.
            handler: Custom processing function, by default None.
            lease: Lease governing broker settlement, by default None.

        Returns:
            dict[str, Any]: Execution result dictionary including ``lease_action``
                when a lease was provided.
        """
        task_id = str(task.get("task_id", "unknown"))
        if not self.acquire_vram_lock():
            return {
                "task_id": task_id,
                "status": "failed",
                "error": "Failed to acquire GPU VRAM reservation lock",
                **({"lease_action": "lost"} if lease else {}),
            }

        try:
            if handler is not None:
                work = dict(task)
                if lease is not None:
                    work["output_dir"] = str(
                        self.publication_store.attempt_directory(lease)
                    )
                output = handler(work)
            else:
                raise RuntimeError("A concrete distributed task handler is required")

            result: dict[str, Any] = {
                "task_id": task_id,
                "status": "completed",
                "worker_id": self.worker_id,
                "output": output,
            }
            if lease is not None:
                publication = None
                if "artifact" in output:
                    publication = self.publication_store.prepare(
                        lease, output["artifact"]
                    )
                completed = self.task_queue.complete_task(
                    lease, publication=publication
                )
                result["lease_action"] = "completed" if completed else "lost"
                if not completed:
                    result.update(status="lease_lost", output={})
                    return result
                if publication is not None:
                    result["output"] = {
                        **output,
                        "artifact": publication["path"],
                        "publication": publication,
                    }
            self.processed_tasks_count += 1
            return result
        except BrokerOutcomeUnknown as exc:
            return self._uncertain_result(task_id, exc)
        except Exception as exc:
            result = {
                "task_id": task_id,
                "status": "failed",
                "worker_id": self.worker_id,
                "error": str(exc),
            }
            if lease is not None:
                try:
                    result["lease_action"] = self.task_queue.fail_task(
                        lease,
                        exc,
                        max_retries=self.max_retries,
                        dlq_handler=self.dlq_handler,
                    )
                except BrokerOutcomeUnknown as unknown:
                    return self._uncertain_result(task_id, unknown)
            return result
        finally:
            self.release_vram_lock()

    def _uncertain_result(
        self, task_id: str, error: BrokerOutcomeUnknown
    ) -> dict[str, Any]:
        logger.warning("Task %s requires reconciliation after %s", task_id, error)
        return {
            "task_id": task_id,
            "status": "broker_unknown",
            "worker_id": self.worker_id,
            "lease_action": "reconcile",
        }

    async def run_worker_loop(
        self,
        handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        max_tasks: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run asynchronous worker loop consuming lease-protected tasks.

        Each iteration acquires an exclusive lease, starts a heartbeat to
        keep it alive during processing, settles completion or failure
        against the broker, and stops the heartbeat before continuing.

        Parameters:
            handler: Processing handler function, by default None.
            max_tasks: Maximum tasks to process before exiting loop, by default None.

        Returns:
            list[dict[str, Any]]: List of completed task result dictionaries.
        """
        if self.is_running:
            raise RuntimeError("Worker loop already running")
        stopping = asyncio.Event()
        results: list[dict[str, Any]] = []
        reaper = self.task_queue.start_reaper_task(
            interval_sec=max(self.heartbeat_interval_sec, 0.05),
            max_retries=self.max_retries,
            dlq_handler=self.dlq_handler,
        )
        self.is_running = True
        backoff = 0.25
        try:
            while self.is_running:
                if max_tasks is not None and len(results) >= max_tasks:
                    break
                current = asyncio.create_task(self._run_next(handler, stopping))
                try:
                    result = await wait_owned_task(current, on_cancel=stopping.set)
                except BrokerOutcomeUnknown as exc:
                    if exc.operation != "claim" or not exc.is_transport_error:
                        raise
                    logger.warning(
                        "Claim unconfirmed, leaving recovery to lease expiry. "
                        "Polling again in %.2fs",
                        backoff,
                    )
                    await asyncio.sleep(backoff)
                    backoff = min(5.0, backoff * 2)
                    continue
                backoff = 0.25
                if result is None:
                    await asyncio.sleep(0.05)
                elif max_tasks is not None:
                    results.append(result)
        finally:
            self.is_running = False
            reaper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reaper
        return results

    async def _run_next(
        self,
        handler: Callable[[dict[str, Any]], dict[str, Any]] | None,
        stopping: asyncio.Event,
    ) -> dict[str, Any] | None:
        """Own claim, native handler and settlement until all have finished."""
        if stopping.is_set() or not self.is_running:
            return None
        leased = await asyncio.to_thread(
            self.task_queue.lease_task,
            self.worker_id,
            self.lease_duration_sec,
            timeout_sec=0,
        )
        if leased is None:
            return None
        task, lease = leased
        if stopping.is_set() or not self.is_running:
            try:
                await run_owned_call(self.task_queue.return_unstarted, lease)
            except BrokerOutcomeUnknown as exc:
                return self._uncertain_result(lease.task_id, exc)
            return None
        heartbeat = asyncio.create_task(self.heartbeat_loop(lease))
        try:
            return await asyncio.to_thread(
                self.process_single_task, task, handler, lease
            )
        finally:
            heartbeat.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat


def default_task_handler(task: dict[str, Any]) -> dict[str, Any]:
    """Execute pipeline processing for leased task payload."""
    source = task.get("source") or task.get("staged_path")
    source_kind = task.get("source_kind", "audio")
    output_dir = task.get("output_dir", "data/output")
    crnn_checkpoint_path = task.get(
        "crnn_checkpoint_path", os.environ.get("CRNN_CHECKPOINT_PATH")
    )
    job_id = task.get("job_id", task.get("task_id", "job"))

    if not source:
        raise ValueError("Task payload missing 'source' or 'staged_path'")

    from src.models.checkpoints import require_production_crnn_checkpoint

    crnn_checkpoint_path = require_production_crnn_checkpoint(crnn_checkpoint_path)

    from src.pipeline.orchestrator import process_single_audio_file

    if source_kind != "audio":
        raise ValueError(f"Unsupported source kind: {source_kind}")
    coro = process_single_audio_file(
        source,
        output_dir,
        crnn_checkpoint_path=crnn_checkpoint_path,
        job_id=job_id,
    )

    artifact = asyncio.run(coro)
    return {"artifact": artifact, "job_id": job_id}


async def _serve(worker: DistributedGPUWorker) -> None:
    """Drain the worker on a container stop while its lease is still protected."""
    loop = asyncio.get_running_loop()
    running = asyncio.create_task(worker.run_worker_loop(handler=default_task_handler))
    if os.name != "nt":
        loop.add_signal_handler(signal.SIGTERM, running.cancel)
    try:
        await running
    except asyncio.CancelledError:
        logger.info("Worker %s stopped", worker.worker_id)
    finally:
        if os.name != "nt":
            loop.remove_signal_handler(signal.SIGTERM)


def main() -> None:
    """CLI entrypoint for Distributed GPU Worker service."""
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="FeedBack Distributed GPU Worker")
    parser.add_argument(
        "--worker-id",
        default=os.environ.get("WORKER_ID") or f"gpu-worker-{uuid4().hex}",
        help="Unique worker identifier",
    )
    parser.add_argument(
        "--redis-url",
        default=os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
        help="Redis broker connection URL",
    )
    args = parser.parse_args()

    queue = RedisTaskQueue(redis_url=args.redis_url, allow_memory_fallback=False)
    worker = DistributedGPUWorker(worker_id=args.worker_id, task_queue=queue)
    logger.info("Starting DistributedGPUWorker %s", args.worker_id)
    asyncio.run(_serve(worker))


if __name__ == "__main__":
    main()
