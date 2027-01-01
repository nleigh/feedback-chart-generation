from __future__ import annotations

import asyncio
import os
from pathlib import Path
import subprocess
import sys
import time
import threading

import pytest

from src.orchestration.windows_command import (
    run_windows_command,
    run_windows_command_async,
)

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows job qualification")


class TestWindowsCommand:
    """Run actual owned children and prove descendants are gone before return."""

    @pytest.mark.asyncio
    async def test_specialist_progress_denial_drains_descendant(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import _winapi
        from src.pipeline import specialist_service

        progress = tmp_path / "progress.json"
        marker = tmp_path / "child.pid"
        child = (
            "import os,time,pathlib,json; "
            f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid())); "
            f"pathlib.Path({str(progress)!r}).write_text(json.dumps(dict(stage='transcription'))); "
            "time.sleep(30)"
        )
        parent = (
            "import sys,subprocess,time; "
            f"subprocess.Popen([sys._base_executable,'-c',{child!r}]); time.sleep(30)"
        )
        handle = None

        async def launch(
            *args: object, **kwargs: object
        ) -> windows_command.CommandResult:
            return await run_windows_command_async(
                [sys._base_executable, "-c", parent], timeout_seconds=10
            )

        async def deny(stage: str, data: dict[str, object]) -> None:
            nonlocal handle
            assert stage == "transcription"
            handle = _winapi.OpenProcess(0x100000, False, int(marker.read_text()))
            assert _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT
            raise RuntimeError("cancelled during transcription")

        from src.orchestration import windows_command

        monkeypatch.setattr(specialist_service, "run_owned_command_async", launch)
        try:
            with pytest.raises(RuntimeError, match="transcription"):
                await specialist_service.run_song_worker(
                    {"work_dir": str(tmp_path)}, deny
                )
            assert handle is not None
            assert _winapi.WaitForSingleObject(handle, 0) == 0
        finally:
            if handle is not None:
                _winapi.CloseHandle(handle)

    def test_success_and_bounded_stderr(self, tmp_path):
        output = tmp_path / "stdout.bin"
        result = run_windows_command(
            [
                sys._base_executable,
                "-c",
                "import sys; sys.stdout.buffer.write(b'owned'); sys.stderr.write('x'*200000+'TAIL')",
            ],
            stdout_path=output,
            timeout_seconds=10,
        )
        assert result.returncode == 0
        assert output.read_bytes() == b"owned"
        assert result.stderr.endswith("TAIL") and len(result.stderr) == 65536

    def test_stdout_never_exceeds_limit(self, tmp_path):
        output = tmp_path / "bounded.bin"
        with pytest.raises(RuntimeError, match="stdout_limit"):
            run_windows_command(
                [
                    sys._base_executable,
                    "-c",
                    "import sys; sys.stdout.buffer.write(b'x'*1000000)",
                ],
                stdout_path=output,
                max_stdout_bytes=1000,
                timeout_seconds=10,
            )
        assert output.stat().st_size <= 1000

    def test_existing_output_is_not_overwritten(self, tmp_path):
        output = tmp_path / "prior.bin"
        output.write_bytes(b"prior")
        with pytest.raises(RuntimeError, match="stdout_capture_failed"):
            run_windows_command(
                [sys._base_executable, "-c", "print('new')"], stdout_path=output
            )
        assert output.read_bytes() == b"prior"

    def test_job_memory_limit_rejects_large_allocation(self):
        code = "import sys\ntry:\n data=bytearray(128*1024*1024)\nexcept MemoryError:\n sys.exit(23)\n"
        result = run_windows_command(
            [sys._base_executable, "-c", code], memory_limit_bytes=96 * 1024 * 1024
        )
        assert result.returncode == 23

    def test_job_process_limit_rejects_extra_descendants(self, tmp_path):
        output = tmp_path / "quota.txt"
        code = (
            "import subprocess,sys\n"
            "for i in range(16):\n"
            " try: subprocess.Popen([sys._base_executable,'-c','import time; time.sleep(30)'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\n"
            " except OSError:\n  print('LIMIT',i); break\n"
            "else: print('UNBOUNDED')\n"
        )
        result = run_windows_command(
            [sys._base_executable, "-c", code],
            stdout_path=output,
            active_process_limit=8,
        )
        assert result.returncode == 0
        assert output.read_text().startswith("LIMIT")

    @pytest.mark.asyncio
    async def test_cleanup_failure_survives_repeated_cancellation(self, monkeypatch):
        from src.orchestration import windows_command

        started = threading.Event()

        class FailedOwner:
            def __init__(self, *args, **kwargs):
                pass

            def poll(self):
                started.set()
                return None

            def close(self):
                raise RuntimeError("synthetic cleanup failure")

        retained = []
        monkeypatch.setattr(windows_command, "WindowsJobProcess", FailedOwner)
        monkeypatch.setattr(windows_command, "_failed_owners", retained)
        running = asyncio.create_task(run_windows_command_async(["fixture"]))
        assert await asyncio.to_thread(started.wait, 2)
        running.cancel()
        await asyncio.sleep(0)
        running.cancel()
        try:
            with pytest.raises(windows_command.CommandCleanupIncomplete):
                await running
            assert len(retained) == 1 and retained[0][1].is_dir()
            with pytest.raises(
                windows_command.CommandCleanupIncomplete, match="admission is held"
            ):
                run_windows_command(["fixture"])
        finally:
            import shutil

            for _, root in retained:
                shutil.rmtree(root)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ending", ["normal", "timeout", "cancel"])
    async def test_descendant_exits_before_owner_returns(self, tmp_path, ending):
        import _winapi

        marker = tmp_path / "grandchild.pid"
        finish = tmp_path / "finish"
        writes = tmp_path / "writes"
        grandchild = (
            "import os,time; from pathlib import Path; "
            f"Path({str(marker)!r}).write_text(str(os.getpid())); "
            f"target=Path({str(writes)!r})\n"
            "while True:\n target.write_text(str(time.time_ns())); time.sleep(.01)\n"
        )
        parent = (
            "import subprocess,sys,time; from pathlib import Path; "
            f"subprocess.Popen([sys._base_executable,'-c',{grandchild!r}],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); "
            f"finish=Path({str(finish)!r})\n"
            "while not finish.exists(): time.sleep(.01)\n"
        )
        running = asyncio.create_task(
            run_windows_command_async(
                [sys._base_executable, "-c", parent],
                timeout_seconds=3 if ending == "timeout" else 10,
            )
        )
        handle = None
        try:
            deadline = time.monotonic() + 5
            while not marker.exists() or not marker.read_text().strip().isdigit():
                assert time.monotonic() < deadline and not running.done()
                await asyncio.sleep(0.01)
            handle = _winapi.OpenProcess(0x100000, False, int(marker.read_text()))
            assert _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT
            if ending == "normal":
                finish.touch()
                assert (await running).returncode == 0
            elif ending == "timeout":
                with pytest.raises(subprocess.TimeoutExpired):
                    await running
            else:
                running.cancel()
                await asyncio.sleep(0)
                running.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await running
            assert _winapi.WaitForSingleObject(handle, 0) == 0
            snapshot = writes.read_bytes() if writes.exists() else b""
            await asyncio.sleep(0.05)
            assert (writes.read_bytes() if writes.exists() else b"") == snapshot
        finally:
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)
            if handle is not None:
                _winapi.CloseHandle(handle)
