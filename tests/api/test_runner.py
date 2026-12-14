from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys

import pytest

from src.api.runner import api_event_loop


class TestApiRunner:
    """Check the real networking loop and its owned native-work compatibility."""

    def test_loop_is_current_and_closed(self):
        with asyncio.Runner(loop_factory=api_event_loop) as runner:
            loop = runner.get_loop()
            assert asyncio.get_event_loop() is loop
            if os.name == "nt":
                assert isinstance(loop, asyncio.SelectorEventLoop)
        assert loop.is_closed()
        asyncio.set_event_loop(None)

    @pytest.mark.skipif(os.name != "nt", reason="Windows native ownership")
    def test_selector_runs_owned_native_command(self, tmp_path: Path):
        from src.orchestration.windows_command import run_windows_command_async

        output = tmp_path / "output.txt"
        with asyncio.Runner(loop_factory=api_event_loop) as runner:
            result = runner.run(
                run_windows_command_async(
                    [sys._base_executable, "-c", "print('owned-native')"],
                    stdout_path=output,
                    timeout_seconds=10,
                )
            )
        assert result.returncode == 0
        assert output.read_text().strip() == "owned-native"
        asyncio.set_event_loop(None)

    @pytest.mark.skipif(os.name != "nt", reason="Windows native ownership")
    def test_selector_cancellation_reaps_native_child(self, tmp_path: Path):
        import psutil
        from src.orchestration.windows_command import run_windows_command_async

        marker = tmp_path / "identity.txt"
        code = (
            "import os,time,pathlib,sys; "
            "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)"
        )

        async def cancel_owned():
            running = asyncio.create_task(
                run_windows_command_async(
                    [sys._base_executable, "-c", code, str(marker)],
                    timeout_seconds=10,
                )
            )
            try:
                async with asyncio.timeout(8):
                    while not marker.exists():
                        await asyncio.sleep(0.02)
                process = psutil.Process(int(marker.read_text()))
                created = process.create_time()
                running.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await running
                assert not process.is_running() or process.create_time() != created
            finally:
                if not running.done():
                    running.cancel()
                    try:
                        await running
                    except asyncio.CancelledError:
                        pass

        with asyncio.Runner(loop_factory=api_event_loop) as runner:
            runner.run(cancel_owned())
        asyncio.set_event_loop(None)
