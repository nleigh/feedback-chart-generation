"""Retain a GPU lease until a supervised Windows process is cleaned up."""

from __future__ import annotations

import subprocess
import threading
from typing import Sequence

from src.agents.windows_job import WindowsJobProcess
from src.orchestration.vram_manager import get_vram_manager


_failed_owners: list[LeasedWindowsProcess] = []


class LeasedWindowsProcess:
    """Expose process controls while a watcher owns shutdown and lease release."""

    def __init__(self, command: Sequence[str]) -> None:
        self.args = list(command)
        self.returncode: int | None = None
        self._done = threading.Event()
        self._control = threading.Lock()
        self._error: BaseException | None = None
        self._lease = get_vram_manager().reserve_gpu_sync(
            "gemma-server", timeout_seconds=0
        )
        self._lease.__enter__()
        try:
            self._child = WindowsJobProcess(command)
        except BaseException:
            self._lease.__exit__(None, None, None)
            raise
        self.pid = self._child.pid
        try:
            threading.Thread(
                target=self._watch, name="gemma-process-owner", daemon=True
            ).start()
        except BaseException:
            try:
                self._child.close()
            except BaseException as exc:
                self._error = exc
                _failed_owners.append(self)
                self._done.set()
                raise
            self._lease.__exit__(None, None, None)
            raise

    def _watch(self) -> None:
        try:
            code = self._child.wait()
            with self._control:
                self._child.close()
                self._lease.__exit__(None, None, None)
                self.returncode = code
        except BaseException as exc:
            self._error = exc
            _failed_owners.append(self)
        finally:
            self._done.set()

    def poll(self) -> int | None:
        """Return exit status only after child cleanup and lease release."""
        if self._error is not None:
            raise RuntimeError(
                "Server cleanup failed; GPU lease retained"
            ) from self._error
        return self.returncode if self._done.is_set() else None

    def wait(self, timeout: float | None = None) -> int:
        """Wait until cleanup completes, not merely until the child exits."""
        if not self._done.wait(timeout):
            raise subprocess.TimeoutExpired(self.args, timeout)
        result = self.poll()
        if result is None:
            raise RuntimeError("Missing server exit status")
        return result

    def terminate(self) -> None:
        """Request termination of the owned job; the watcher releases its lease."""
        with self._control:
            if not self._done.is_set():
                self._child.terminate()

    def kill(self) -> None:
        """Terminate the owned Windows job."""
        self.terminate()

    def close(self) -> None:
        """Stop the server and wait for ownership cleanup."""
        self.terminate()
        self.wait()
