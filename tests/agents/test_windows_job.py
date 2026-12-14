"""Native Windows supervision tests using lightweight Python children."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import time
import subprocess
import sys

import pytest

from src.agents.windows_job import WindowsJobProcess

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows job API")


class TestWindowsJobProcess:
    """Verify direct completion and supervisor-death cleanup."""

    def test_child_exit_code(self) -> None:
        child = WindowsJobProcess([sys._base_executable, "-c", "raise SystemExit(7)"])
        try:
            assert child.wait(5) == 7
            assert child.poll() == 7
        finally:
            child.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("before_constructor_return", [False, True])
    async def test_supervisor_death_terminates_child(
        self, before_constructor_return: bool
    ) -> None:
        import _winapi

        code = (
            "import sys,time; from src.agents.windows_job import WindowsJobProcess; "
            "child=WindowsJobProcess([sys._base_executable,'-c','import time; time.sleep(60)']); "
            "print(child.pid,flush=True); time.sleep(60)"
        )
        if before_constructor_return:
            code = """
import sys
import time
from src.agents import windows_job
original = windows_job._create_process_in_job

def intercepted(*args):
    result = original(*args)
    print(result[2], flush=True)
    time.sleep(60)
    return result

windows_job._create_process_in_job = intercepted
windows_job.WindowsJobProcess([
    sys._base_executable, "-c", "import time; time.sleep(60)"
])
"""
        supervisor = subprocess.Popen(
            [sys._base_executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        child_handle = None
        try:
            assert supervisor.stdout is not None
            line = await asyncio.wait_for(
                asyncio.to_thread(supervisor.stdout.readline), timeout=15
            )
            child_pid = int(line.strip())
            child_handle = _winapi.OpenProcess(0x100001, False, child_pid)
            assert _winapi.WaitForSingleObject(child_handle, 0) == _winapi.WAIT_TIMEOUT
            supervisor.kill()
            await asyncio.to_thread(supervisor.wait, 10)
            assert _winapi.WaitForSingleObject(child_handle, 5000) == 0
        finally:
            if supervisor.poll() is None:
                supervisor.kill()
            supervisor.communicate(timeout=10)
            if child_handle is not None:
                if _winapi.WaitForSingleObject(child_handle, 0) != 0:
                    _winapi.TerminateProcess(child_handle, 1)
                    _winapi.WaitForSingleObject(child_handle, 5000)
                _winapi.CloseHandle(child_handle)


class TestLeasedWindowsProcess:
    """The native child must retain capacity until supervised cleanup finishes."""

    def test_lease_retained_until_terminated(self) -> None:
        from src.agents.leased_windows_process import LeasedWindowsProcess
        from src.orchestration.vram_manager import get_vram_manager

        manager = get_vram_manager()
        child = LeasedWindowsProcess(
            [sys._base_executable, "-c", "import time; time.sleep(30)"]
        )
        try:
            assert manager.get_active_reservations()[0]["model_name"] == "gemma-server"
            with pytest.raises(subprocess.TimeoutExpired):
                child.wait(0.01)
            with pytest.raises(RuntimeError, match="GPU reservation timeout"):
                with manager.reserve_gpu_sync("training", timeout_seconds=0):
                    pytest.fail("Training overlapped native child")
            child.terminate()
            assert child.wait(5) is not None
            assert manager.get_active_reservations() == []
        finally:
            child.close()

    def test_startup_failure_releases_lease(self, tmp_path: Path) -> None:
        from src.agents.leased_windows_process import LeasedWindowsProcess
        from src.orchestration.vram_manager import get_vram_manager

        with pytest.raises(OSError):
            LeasedWindowsProcess([str(tmp_path / "missing.exe")])
        assert get_vram_manager().get_active_reservations() == []

    @pytest.mark.parametrize("explicit_termination", [False, True])
    def test_descendant_stops_before_lease_release(
        self, tmp_path: Path, explicit_termination: bool
    ) -> None:
        import _winapi
        from src.agents.leased_windows_process import LeasedWindowsProcess
        from src.orchestration.vram_manager import get_vram_manager

        marker = tmp_path / "descendant.pid"
        finish = tmp_path / "finish"
        descendant = (
            "import os,time; from pathlib import Path; "
            f"Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(30)"
        )
        parent = (
            "import subprocess,sys,time; from pathlib import Path; "
            f"subprocess.Popen([sys._base_executable,'-c',{descendant!r}]); "
            f"finish=Path({str(finish)!r})\n"
            "while not finish.exists(): time.sleep(.01)\n"
        )
        child = LeasedWindowsProcess([sys._base_executable, "-c", parent])
        handle = None
        try:
            deadline = time.monotonic() + 5
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert marker.exists()
            handle = _winapi.OpenProcess(0x100000, False, int(marker.read_text()))
            assert _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT
            if explicit_termination:
                child.terminate()
            else:
                finish.touch()
            assert child.wait(5) == (1 if explicit_termination else 0)
            assert _winapi.WaitForSingleObject(handle, 0) == 0
            assert get_vram_manager().get_active_reservations() == []
        finally:
            child.close()
            if handle is not None:
                _winapi.CloseHandle(handle)

    def test_cleanup_failure_retains_owner(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import Mock
        from src.agents import leased_windows_process as module
        from src.orchestration.vram_manager import get_vram_manager

        fake = Mock(pid=123)
        fake.wait.return_value = 0
        fake.close.side_effect = OSError("cleanup failed")
        monkeypatch.setattr(module, "WindowsJobProcess", lambda command: fake)
        child = module.LeasedWindowsProcess(["dummy"])
        try:
            with pytest.raises(RuntimeError, match="lease retained"):
                child.wait(5)
            assert child in module._failed_owners
            assert get_vram_manager().semaphore.locked()
        finally:
            module._failed_owners.remove(child)
            child._lease.__exit__(None, None, None)

    def test_watcher_start_failure_retains_failed_cleanup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import Mock
        from src.agents import leased_windows_process as module
        from src.orchestration.vram_manager import get_vram_manager

        fake = Mock(pid=123)
        fake.close.side_effect = OSError("cleanup failed")
        thread = Mock()
        thread.start.side_effect = RuntimeError("thread failed")
        monkeypatch.setattr(module, "WindowsJobProcess", lambda command: fake)
        monkeypatch.setattr(module.threading, "Thread", lambda **kwargs: thread)
        previous_count = len(module._failed_owners)
        try:
            with pytest.raises(OSError, match="cleanup failed"):
                module.LeasedWindowsProcess(["dummy"])
            assert len(module._failed_owners) == previous_count + 1
            assert get_vram_manager().semaphore.locked()
        finally:
            if len(module._failed_owners) > previous_count:
                owner = module._failed_owners.pop()
                owner._lease.__exit__(None, None, None)
