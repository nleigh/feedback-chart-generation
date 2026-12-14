"""Explicit startup cannot race or duplicate an existing native server."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import os
import socket
import subprocess
import sys
from unittest.mock import AsyncMock, Mock, patch

import pytest

from src.agents.launch_llama_server import launch_llama_server_daemon
from src.agents.multimodal_qa import resolve_gemma_endpoint
from src.agents.server_launch_guard import ensure_server_absent, server_launch_lock


class TestServerLaunchGuard:
    """Read-only discovery and locked launch admission preserve existing servers."""

    @pytest.mark.asyncio
    async def test_discovery_does_not_start_a_server_by_default(self):
        with patch(
            "src.agents.multimodal_qa.is_vllm_service_available",
            new=AsyncMock(return_value=False),
        ), patch("src.agents.launch_llama_server.launch_llama_server_daemon") as start:
            assert await resolve_gemma_endpoint(["http://localhost:8080/v1"]) is None
            start.assert_not_called()

    @pytest.mark.asyncio
    async def test_explicit_start_remains_available(self):
        with patch(
            "src.agents.multimodal_qa.is_vllm_service_available",
            new=AsyncMock(side_effect=[False, True]),
        ), patch("src.agents.multimodal_qa.os.path.isfile", return_value=True), patch(
            "src.agents.multimodal_qa.asyncio.sleep", new=AsyncMock()
        ), patch("src.agents.launch_llama_server.launch_llama_server_daemon") as start:
            assert (
                await resolve_gemma_endpoint(
                    ["http://localhost:8080/v1"], auto_start_daemon=True
                )
                == "http://localhost:8080/v1"
            )
            start.assert_called_once_with()

    def test_busy_port_is_rejected_without_process_probe(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            with patch("src.agents.server_launch_guard.subprocess.run") as probe:
                with pytest.raises(RuntimeError, match="occupied"):
                    ensure_server_absent(listener.getsockname()[1])
                probe.assert_not_called()

    def test_nonlistening_native_process_is_rejected(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        output = "[12345]" if os.name == "nt" else "llama-server\n"
        with patch(
            "src.agents.server_launch_guard.subprocess.run",
            return_value=Mock(stdout=output),
        ):
            with pytest.raises(RuntimeError, match="already exists"):
                ensure_server_absent(port)

    def test_rejected_launch_never_calls_popen(self):
        with patch(
            "src.agents.launch_llama_server.os.path.isfile", return_value=True
        ), patch(
            "src.agents.launch_llama_server.server_launch_lock",
            return_value=nullcontext(),
        ), patch(
            "src.agents.launch_llama_server.ensure_server_absent",
            side_effect=RuntimeError("existing"),
        ), patch("src.agents.launch_llama_server._launch_native") as start:
            with pytest.raises(RuntimeError, match="existing"):
                launch_llama_server_daemon()
            start.assert_not_called()

    @pytest.mark.parametrize(
        "settings,expected",
        [
            ({}, (32768, 512, 128)),
            (
                {"ctx_size": 131072, "batch_size": 4096, "ubatch_size": 1024},
                (131072, 4096, 1024),
            ),
        ],
    )
    def test_explicit_clear_launch_is_guarded(self, settings, expected):
        process = Mock()
        process.poll.return_value = None
        with patch(
            "src.agents.launch_llama_server.os.path.isfile", return_value=True
        ), patch(
            "src.agents.launch_llama_server.server_launch_lock",
            return_value=nullcontext(),
        ) as lock, patch(
            "src.agents.launch_llama_server.ensure_server_absent"
        ) as absent, patch("src.agents.launch_llama_server.time.sleep"), patch(
            "src.agents.launch_llama_server._launch_native", return_value=process
        ) as start:
            assert launch_llama_server_daemon(**settings) is process
            lock.assert_called_once_with(8080)
            absent.assert_called_once_with(8080)
            command = start.call_args.args[0]
            assert (
                tuple(
                    int(command[command.index(flag) + 1])
                    for flag in ("--ctx-size", "--batch-size", "--ubatch-size")
                )
                == expected
            )

    @pytest.mark.parametrize(
        "settings",
        [
            {"ctx_size": 0},
            {"ctx_size": True},
            {"ctx_size": 1.5},
            {"batch_size": -1},
            {"ubatch_size": False},
            {"batch_size": 128, "ubatch_size": 256},
        ],
    )
    def test_invalid_memory_settings_do_not_start_process(self, settings):
        with patch("src.agents.launch_llama_server._launch_native") as start:
            with pytest.raises(ValueError):
                launch_llama_server_daemon(**settings)
            start.assert_not_called()

    def test_mutex_excludes_other_threads_and_releases(self):
        def acquire():
            with server_launch_lock(18091):
                return True

        with ThreadPoolExecutor(max_workers=1) as worker:
            with server_launch_lock(18091):
                with pytest.raises(RuntimeError, match="Another launcher"):
                    worker.submit(acquire).result(timeout=5)
            assert worker.submit(acquire).result(timeout=5)

    def test_mutex_excludes_another_process(self):
        script = (
            "from src.agents.server_launch_guard import server_launch_lock\n"
            "with server_launch_lock(18093):\n"
            " print('acquired')\n"
        )
        with server_launch_lock(18093):
            result = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=15,
            )
        assert result.returncode != 0
        assert "Another launcher" in result.stderr
        assert "acquired" not in result.stdout

    def test_failed_process_inspection_rejects_startup(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        with patch(
            "src.agents.server_launch_guard.subprocess.run",
            side_effect=subprocess.TimeoutExpired("fixture", 10),
        ):
            with pytest.raises(subprocess.TimeoutExpired):
                ensure_server_absent(port)

    @pytest.mark.parametrize("port", [0, 65536, True])
    def test_invalid_port_rejected(self, port):
        with pytest.raises(ValueError, match="Server port"):
            with server_launch_lock(port):
                pytest.fail("Invalid port admitted")

    def test_interrupted_startup_stops_owned_process(self) -> None:
        process = Mock()
        with patch(
            "src.agents.launch_llama_server.os.path.isfile", return_value=True
        ), patch(
            "src.agents.launch_llama_server.server_launch_lock",
            return_value=nullcontext(),
        ), patch("src.agents.launch_llama_server.ensure_server_absent"), patch(
            "src.agents.launch_llama_server._launch_native", return_value=process
        ), patch(
            "src.agents.launch_llama_server.time.sleep", side_effect=KeyboardInterrupt
        ):
            with pytest.raises(KeyboardInterrupt):
                launch_llama_server_daemon()
        process.terminate.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=10)
