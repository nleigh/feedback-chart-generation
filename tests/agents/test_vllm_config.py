from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

import pytest

from src.agents.launch_vllm import launch_vllm_daemon


@patch("src.agents.launch_vllm.time.sleep", return_value=None)
@patch("src.agents.launch_vllm.subprocess.Popen")
def test_launch_vllm_daemon(mock_popen: MagicMock, mock_sleep: MagicMock) -> None:
    mock_process = MagicMock()
    mock_process.pid = 12345
    mock_process.poll.return_value = None
    mock_popen.return_value = mock_process

    process = launch_vllm_daemon(
        model="test-model", gpu_memory_utilization=0.5, max_model_len=4096, port=8080
    )

    expected_cmd = [
        "uvx",
        "--python",
        "3.11",
        "--from",
        "vllm==0.35.0",
        "vllm",
        "serve",
        "test-model",
        "--host",
        "127.0.0.1",
        "--gpu-memory-utilization",
        "0.5",
        "--max-model-len",
        "4096",
        "--port",
        "8080",
        "--enable-lora",
    ]

    mock_popen.assert_called_once_with(
        expected_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        text=True,
    )

    assert process == mock_process
    assert process.pid == 12345


@patch("src.agents.launch_vllm.time.sleep", return_value=None)
@patch("src.agents.launch_vllm.subprocess.Popen")
def test_launch_vllm_daemon_with_lora_string(
    mock_popen: MagicMock, mock_sleep: MagicMock
) -> None:
    mock_process = MagicMock()
    mock_process.pid = 54321
    mock_process.poll.return_value = None
    mock_popen.return_value = mock_process

    launch_vllm_daemon(
        model="test-model",
        enable_lora=True,
        lora_modules="gemma-lora=/path/to/lora",
    )

    expected_cmd = [
        "uvx",
        "--python",
        "3.11",
        "--from",
        "vllm==0.35.0",
        "vllm",
        "serve",
        "test-model",
        "--host",
        "127.0.0.1",
        "--gpu-memory-utilization",
        "0.7",
        "--max-model-len",
        "8192",
        "--port",
        "8000",
        "--enable-lora",
        "--lora-modules",
        "gemma-lora=/path/to/lora",
    ]

    mock_popen.assert_called_once_with(
        expected_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        text=True,
    )


@patch("src.agents.launch_vllm.time.sleep", return_value=None)
@patch("src.agents.launch_vllm.subprocess.Popen")
def test_launch_vllm_daemon_disable_lora_and_list_modules(
    mock_popen: MagicMock, mock_sleep: MagicMock
) -> None:
    mock_process = MagicMock()
    mock_process.pid = 999
    mock_process.poll.return_value = None
    mock_popen.return_value = mock_process

    launch_vllm_daemon(
        model="test-model",
        enable_lora=False,
        lora_modules=["mod1", "mod2"],
    )

    expected_cmd = [
        "uvx",
        "--python",
        "3.11",
        "--from",
        "vllm==0.35.0",
        "vllm",
        "serve",
        "test-model",
        "--host",
        "127.0.0.1",
        "--gpu-memory-utilization",
        "0.7",
        "--max-model-len",
        "8192",
        "--port",
        "8000",
        "--lora-modules",
        "mod1",
        "--lora-modules",
        "mod2",
    ]

    mock_popen.assert_called_once_with(
        expected_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        text=True,
    )


@patch("src.agents.launch_vllm.time.sleep", return_value=None)
@patch("src.agents.launch_vllm.subprocess.Popen")
def test_launch_vllm_daemon_failure(
    mock_popen: MagicMock, mock_sleep: MagicMock
) -> None:
    mock_process = MagicMock()
    mock_process.poll.return_value = 1
    mock_popen.return_value = mock_process

    with pytest.raises(RuntimeError, match="vLLM failed to start"):
        launch_vllm_daemon(model="test-model")
