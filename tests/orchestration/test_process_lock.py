"""Real-process exclusion and cancellation tests without GPU allocation."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import subprocess
import sys

import pytest

from src.orchestration.process_lock import ProcessLock


class TestProcessLock:
    """Check descriptor ownership across independent processes and waiters."""

    @pytest.mark.asyncio
    async def test_process_exclusion_and_crash_recovery(self, tmp_path: Path) -> None:
        path = tmp_path / "gpu.lock"
        code = (
            "import asyncio,sys; from pathlib import Path; "
            "from src.orchestration.process_lock import ProcessLock; "
            "lock=ProcessLock(Path(sys.argv[1])); "
            "asyncio.run(lock.acquire()); print('held',flush=True); "
            "sys.stdin.read()"
        )
        process = subprocess.Popen(
            [sys._base_executable, "-c", code, str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        waiter = ProcessLock(path)
        try:
            assert process.stdout is not None
            line = await asyncio.wait_for(
                asyncio.to_thread(process.stdout.readline), timeout=15
            )
            assert line.strip() == "held"
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(waiter.acquire(), timeout=0.1)
            process.kill()
            await asyncio.to_thread(process.wait, 10)
            await asyncio.wait_for(waiter.acquire(), timeout=2)
            waiter.release()
        finally:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=10)

    @pytest.mark.asyncio
    async def test_cancelled_waiter_cannot_acquire_later(self, tmp_path: Path) -> None:
        owner = ProcessLock(tmp_path / "gpu.lock")
        waiter = ProcessLock(owner.path)
        async with owner:
            task = asyncio.create_task(waiter.acquire())
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        async with ProcessLock(owner.path):
            with pytest.raises(RuntimeError, match="not acquired"):
                waiter.release()

    @pytest.mark.asyncio
    async def test_context_error_releases_lock(self, tmp_path: Path) -> None:
        lock = ProcessLock(tmp_path / "gpu.lock")
        with pytest.raises(ValueError):
            async with lock:
                raise ValueError("work failed")
        successor = ProcessLock(lock.path)
        await asyncio.wait_for(successor.acquire(), timeout=1)
        successor.release()

    @pytest.mark.asyncio
    async def test_io_error_fails_closed(self, tmp_path: Path) -> None:
        path = tmp_path / "not-a-directory"
        path.write_text("file")
        with pytest.raises(OSError):
            await ProcessLock(path / "gpu.lock").acquire()


class TestSharedGPUReservation:
    """Verify owner visibility and crash cleanup across real processes."""

    @pytest.mark.asyncio
    async def test_remote_owner_and_crash_cleanup(self, tmp_path: Path) -> None:
        from src.orchestration.vram_manager import SharedGPULock

        path = tmp_path / "gpu.lock"
        observer = SharedGPULock(path)
        code = """
import asyncio
from src.orchestration.vram_manager import get_vram_manager
async def main():
    async with get_vram_manager().reserve_gpu("child-model", 123):
        print("held", flush=True)
        await asyncio.sleep(30)
asyncio.run(main())
"""
        process = subprocess.Popen(
            [sys._base_executable, "-c", code],
            env={
                **os.environ,
                "FEEDBACK_GPU_LOCK_PATH": str(path),
                "MAX_GPU_WORKERS": "1",
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert process.stdout is not None
            line = await asyncio.wait_for(
                asyncio.to_thread(process.stdout.readline), timeout=15
            )
            assert line.strip() == "held"
            rows = observer.snapshot()
            assert len(rows) == 1
            assert rows[0]["pid"] == process.pid
            assert rows[0]["model_name"] == "child-model"
            assert rows[0]["vram_estimate_mb"] == 123
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(observer.acquire(), timeout=0.1)
            process.kill()
            await asyncio.to_thread(process.wait, 10)
            assert observer.metadata_path.exists()
            assert observer.snapshot() == []
            async with observer:
                assert observer.snapshot()[0]["pid"] == os.getpid()
            assert observer.snapshot() == []
        finally:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=10)

    @pytest.mark.asyncio
    async def test_metadata_failure_releases_ownership(self, tmp_path: Path) -> None:
        from src.orchestration.vram_manager import SharedGPULock

        lock = SharedGPULock(tmp_path / "gpu.lock")
        lock.metadata_path.mkdir()
        with pytest.raises(OSError):
            await lock.acquire()
        async with ProcessLock(lock.path):
            assert lock.locked()


class TestSynchronousReservations:
    """Synchronous work must contend with existing asynchronous GPU owners."""

    @pytest.mark.asyncio
    async def test_sync_and_async_share_ownership(self) -> None:
        from src.orchestration.vram_manager import get_vram_manager

        manager = get_vram_manager()
        async with manager.reserve_gpu("async-owner"):
            with pytest.raises(RuntimeError, match="GPU reservation timeout"):
                with manager.reserve_gpu_sync("sync-waiter", timeout_seconds=0.02):
                    pytest.fail("Concurrent acquisition")
        with manager.reserve_gpu_sync("training"):
            assert manager.get_active_reservations()[0]["model_name"] == "training"
            with pytest.raises(RuntimeError, match="GPU reservation timeout"):
                async with manager.reserve_gpu("async-waiter", timeout_seconds=0.02):
                    pytest.fail("Concurrent acquisition")
        assert manager.get_active_reservations() == []

    def test_sync_error_releases(self) -> None:
        from src.orchestration.vram_manager import get_vram_manager

        manager = get_vram_manager()
        with pytest.raises(ValueError, match="failed"):
            with manager.reserve_gpu_sync("training"):
                raise ValueError("failed")
        assert manager.get_active_reservations() == []

    @pytest.mark.parametrize("timeout", [-1, float("nan"), float("inf"), True])
    def test_invalid_timeout_rejected(self, tmp_path: Path, timeout: float) -> None:
        with pytest.raises(ValueError, match="timeout"):
            ProcessLock(tmp_path / "gpu.lock").acquire_blocking(timeout)
