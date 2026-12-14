from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any


class JobRunner:
    """Track background jobs so shutdown and cancellation are deterministic."""

    def __init__(self) -> None:
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def submit(
        self, job_id: str, operation: Callable[[], Coroutine[Any, Any, None]]
    ) -> None:
        """Start and retain a job operation."""
        if job_id in self._tasks:
            raise ValueError(f"Job {job_id} is already active")
        task: asyncio.Task[None] = asyncio.create_task(
            operation(), name=f"pipeline-job-{job_id}"
        )
        self._tasks[job_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(job_id, None))

    def cancel(self, job_id: str) -> bool:
        """Request cancellation of an active job."""
        task = self._tasks.get(job_id)
        if task is None:
            return False
        task.cancel()
        return True

    def is_active(self, job_id: str) -> bool:
        """Check whether a retained operation is still running."""
        task = self._tasks.get(job_id)
        return task is not None and not task.done()

    def active_count(self) -> int:
        """Return the number of active jobs."""
        return len(self._tasks)

    async def shutdown(self) -> None:
        """Cancel and await every active job."""
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
