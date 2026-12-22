from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from src.agents.windows_job import WindowsJobProcess
from src.orchestration.native_work import await_completion, run_native_work

T = TypeVar("T")


class CommandCleanupIncomplete(RuntimeError):
    """Require callers to retain staging and capacity when job cleanup is unknown."""


@dataclass(frozen=True)
class CommandResult:
    """Describe command outcome after the entire owned job has terminated."""

    returncode: int
    stderr: str


_failed_owners: list[tuple[WindowsJobProcess | _PosixCommand, Path]] = []


def require_native_admission() -> None:
    """Hold new native work while this process retains unresolved job owners."""
    if _failed_owners:
        raise CommandCleanupIncomplete(
            "A prior command job has unresolved cleanup; new native admission is held"
        )


class _PosixCommand:
    """Supervise a command helper and its inherited process group."""

    def __init__(self, command: list[str]) -> None:
        self._lock = threading.Lock()
        self.process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, start_new_session=True
        )

    def poll(self) -> int | None:
        if hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
            state = os.waitid(
                os.P_PID, self.process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT
            )
            return None if state is None else state.si_status
        with self._lock:
            return self.process.poll()

    def close(self) -> None:
        pgid = self.process.pid
        with self._lock:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.process.wait(timeout=10)
        deadline = time.monotonic() + 10.0
        while True:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Process group {pgid} did not terminate in time")
            time.sleep(0.01)


def run_windows_command(
    command: Sequence[str],
    *,
    timeout_seconds: float = 120.0,
    stdout_path: str | Path | None = None,
    max_stdout_bytes: int = 512 * 1024 * 1024,
    memory_limit_bytes: int = 2 * 1024**3,
    active_process_limit: int = 16,
    cancelled: threading.Event | None = None,
    job_name: str | None = None,
    staging_parent: Path | None = None,
) -> CommandResult:
    """Own bounded command capture and every Windows job member before returning."""
    if os.name != "nt":
        raise RuntimeError("Windows command ownership requires Windows")
    return run_owned_command(
        command,
        timeout_seconds=timeout_seconds,
        stdout_path=stdout_path,
        max_stdout_bytes=max_stdout_bytes,
        memory_limit_bytes=memory_limit_bytes,
        active_process_limit=active_process_limit,
        cancelled=cancelled,
        job_name=job_name,
        staging_parent=staging_parent,
    )


def run_owned_command(
    command: Sequence[str],
    *,
    timeout_seconds: float = 120.0,
    stdout_path: str | Path | None = None,
    max_stdout_bytes: int = 512 * 1024 * 1024,
    memory_limit_bytes: int | None = 2 * 1024**3,
    active_process_limit: int | None = 16,
    cancelled: threading.Event | None = None,
    job_name: str | None = None,
    staging_parent: Path | None = None,
    merge_stderr: bool = False,
    check_progress: Callable[[], None] | None = None,
) -> CommandResult:
    """Run a command with bounded capture, timeout, and process tree ownership."""
    require_native_admission()
    if (
        isinstance(command, (str, bytes))
        or not command
        or any(not isinstance(arg, str) or "\x00" in arg for arg in command)
    ):
        raise ValueError("A command argument sequence is required")
    if (
        isinstance(timeout_seconds, bool)
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("Command timeout must be finite and positive")
    if (
        isinstance(max_stdout_bytes, bool)
        or not isinstance(max_stdout_bytes, int)
        or max_stdout_bytes < 1
    ):
        raise ValueError("A positive stdout byte limit is required")
    if cancelled is not None and cancelled.is_set():
        raise asyncio.CancelledError
    root = Path(tempfile.mkdtemp(prefix="owned-command-", dir=staging_parent))
    clean = True
    child = None
    try:
        config = {
            "command": list(command),
            "stdout_path": str(Path(stdout_path).absolute())
            if stdout_path is not None
            else None,
            "max_stdout_bytes": max_stdout_bytes,
            "stderr_bytes": 65536,
            "merge_stderr": merge_stderr,
            "stream_output": check_progress is not None,
        }
        path = root / "command.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        deadline = time.monotonic() + timeout_seconds
        helper = Path(__file__).with_name("command_capture.py")
        launch = [sys.executable, "-I", str(helper), str(path)]
        if os.name == "nt":
            child = WindowsJobProcess(
                launch,
                memory_limit_bytes=memory_limit_bytes,
                active_process_limit=active_process_limit,
                **({"job_name": job_name} if job_name is not None else {}),
            )
        else:
            child = _PosixCommand(launch)
        try:
            while child.poll() is None:
                if cancelled is not None and cancelled.is_set():
                    raise asyncio.CancelledError
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(list(command), timeout_seconds)
                if check_progress is not None:
                    check_progress()
                time.sleep(0.01)
        finally:
            try:
                child.close()
            except BaseException as exc:
                clean = False
                _failed_owners.append((child, root))
                raise CommandCleanupIncomplete(
                    f"Command job cleanup failed; private evidence retained at {root}"
                ) from exc
        if cancelled is not None and cancelled.is_set():
            raise asyncio.CancelledError
        if time.monotonic() >= deadline:
            raise subprocess.TimeoutExpired(list(command), timeout_seconds)
        result_path = root / "result.json"
        if not result_path.is_file() or result_path.stat().st_size > 1024 * 1024:
            raise RuntimeError("Command capture did not produce a bounded result")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result["errors"]:
            raise RuntimeError("Command capture failed: " + ", ".join(result["errors"]))
        return CommandResult(result["returncode"], result["stderr"])
    finally:
        if clean:
            shutil.rmtree(root)


async def run_windows_command_async(command: Sequence[str], **kwargs) -> CommandResult:
    """Run a command in an owned Windows job."""
    return await run_cancellable_native(run_windows_command, command, **kwargs)


async def run_owned_command_async(command: Sequence[str], **kwargs) -> CommandResult:
    """Run a portable owned command and await cleanup on cancellation."""
    return await run_cancellable_native(run_owned_command, command, **kwargs)


async def run_cancellable_native(
    worker: Callable[..., T], *args: Any, **kwargs: Any
) -> T:
    """Signal the worker's cancellation event and wait for owned process cleanup."""
    cancelled = threading.Event()
    work = asyncio.create_task(
        run_native_work(worker, *args, cancelled=cancelled, **kwargs)
    )
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        cancelled.set()
        try:
            await await_completion(work)
        except asyncio.CancelledError:
            pass
        if work.done() and not work.cancelled():
            error = work.exception()
            if isinstance(error, CommandCleanupIncomplete):
                raise error
        raise
