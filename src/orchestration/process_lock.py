"""Cancellation-safe asynchronous access to an operating-system file lock."""

from __future__ import annotations

import asyncio
import errno
import math
import os
from pathlib import Path
import sys
import time
from types import TracebackType


class ProcessLock:
    """Serialize cooperating processes using one persistent local lock file.

    The operating system releases ownership when the descriptor closes or its
    process dies. Callers must use the same path and must never unlink the file.
    This lock does not coordinate machines or nonparticipating GPU applications.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._descriptor: int | None = None

    def _try_acquire(self) -> bool:
        if self._descriptor is not None:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if sys.platform == "win32":
                import msvcrt

                if os.fstat(descriptor).st_size == 0:
                    os.write(descriptor, b"0")
                os.lseek(descriptor, 0, os.SEEK_SET)
                msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(descriptor)
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                return False
            raise
        except BaseException:
            os.close(descriptor)
            raise
        self._descriptor = descriptor
        return True

    def locked(self) -> bool:
        """Probe ownership without retaining a reservation or trusting metadata."""
        if self._descriptor is not None:
            return True
        if self._try_acquire():
            self.release()
            return False
        return True

    def acquire_blocking(self, timeout_seconds: float = 60.0) -> bool:
        """Acquire on a synchronous worker thread with a bounded wait."""
        if (
            isinstance(timeout_seconds, bool)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds < 0
        ):
            raise ValueError("Lock timeout must be finite and nonnegative")
        deadline = time.monotonic() + timeout_seconds
        while not self._try_acquire():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Process lock acquisition timed out")
            time.sleep(min(0.02, remaining))
        return True

    async def acquire(self) -> bool:
        """Wait without blocking the event loop or retaining abandoned waiters."""
        while not self._try_acquire():
            await asyncio.sleep(0.02)
        return True

    def release(self) -> None:
        """Release ownership; fail if this instance does not hold the lock."""
        if self._descriptor is None:
            raise RuntimeError("Process lock is not acquired")
        descriptor, self._descriptor = self._descriptor, None
        os.close(descriptor)

    async def __aenter__(self) -> ProcessLock:
        """Acquire ownership for an asynchronous context."""
        await self.acquire()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release ownership after context completion, error or cancellation."""
        self.release()
