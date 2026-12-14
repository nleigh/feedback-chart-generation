from __future__ import annotations

import os
import subprocess
import time

from src.agents.server_launch_guard import ensure_server_absent, server_launch_lock
from src.agents.leased_windows_process import LeasedWindowsProcess
from src.config import resolve_llama_server_executable, resolve_llm_model_path


def _launch_native(command: list[str]) -> subprocess.Popen[str] | LeasedWindowsProcess:
    if os.name == "nt":
        return LeasedWindowsProcess(command)
    return subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        text=True,
    )


def launch_llama_server_daemon(
    model_path: str | None = None,
    mmproj_path: str | None = "auto",
    draft_model_path: str | None = "auto",
    executable_path: str | None = None,
    port: int = 8080,
    ctx_size: int = 32768,
    n_gpu_layers: int = 99,
    threads: int = 16,
    batch_size: int = 512,
    ubatch_size: int = 128,
) -> subprocess.Popen[str] | LeasedWindowsProcess:
    """Launch the llama-server native executable as a background daemon.

    Parameters
    ----------
    model_path : str
        Path to the primary GGUF model file.
    mmproj_path : Optional[str]
        Path to the multimodal projector GGUF for audio/image capabilities.
    draft_model_path : Optional[str]
        Optional path to speculative decoding draft model.
    executable_path : str
        Path to llama-server.exe.
    port : int
        Port to bind the OpenAI-compatible API (default: 8080).
    ctx_size : int
        Context window size (default: 32768).
    n_gpu_layers : int
        Number of layers offloaded to GPU (default: 99).
    threads : int
        CPU compute threads (default: 16).
    batch_size : int
        Logical processing batch size (default: 512).
    ubatch_size : int
        Physical processing microbatch size, at most batch_size (default: 128).

    Returns
    -------
    subprocess.Popen or LeasedWindowsProcess
        Process controls; Windows ownership includes supervised GPU cleanup.
    """
    for name, value in (
        ("ctx_size", ctx_size),
        ("batch_size", batch_size),
        ("ubatch_size", ubatch_size),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if ubatch_size > batch_size:
        raise ValueError("ubatch_size must not exceed batch_size")
    resolved_exe = executable_path or str(resolve_llama_server_executable())
    resolved_model = model_path or str(resolve_llm_model_path())
    if not os.path.isfile(resolved_exe):
        raise FileNotFoundError(f"llama-server executable not found: {resolved_exe}")
    if not os.path.isfile(resolved_model):
        raise FileNotFoundError(f"Gemma model file not found: {resolved_model}")

    command = [
        resolved_exe,
        "--model",
        resolved_model,
        "--port",
        str(port),
        "--ctx-size",
        str(ctx_size),
        "--n-gpu-layers",
        str(n_gpu_layers),
        "--threads",
        str(threads),
        "--parallel",
        "1",
        "--batch-size",
        str(batch_size),
        "--ubatch-size",
        str(ubatch_size),
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "--flash-attn",
        "on",
        "--jinja",
        "--reasoning",
        "on",
    ]

    resolved_mmproj: str | None
    if mmproj_path == "auto":
        bf16 = str(resolve_llm_model_path("mmproj-BF16.gguf"))
        f16 = str(resolve_llm_model_path("mmproj-F16.gguf"))
        resolved_mmproj = bf16 if os.path.isfile(bf16) else f16
    else:
        resolved_mmproj = mmproj_path

    if resolved_mmproj and os.path.isfile(resolved_mmproj):
        command.extend(["--mmproj", resolved_mmproj])

    resolved_draft = (
        str(resolve_llm_model_path("mtp-gemma-4-12b-it-Q8_0.gguf"))
        if draft_model_path == "auto"
        else draft_model_path
    )
    if resolved_draft and os.path.isfile(resolved_draft):
        command.extend(
            [
                "--spec-draft-model",
                resolved_draft,
                "--spec-draft-ngl",
                str(n_gpu_layers),
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                "2",
            ]
        )

    with server_launch_lock(port):
        ensure_server_absent(port)
        process = _launch_native(command)

        try:
            time.sleep(3)
            if process.poll() is not None:
                raise RuntimeError(f"llama-server failed to start on port {port}.")
        except BaseException:
            process.terminate()
            process.wait(timeout=10)
            raise

    return process


if __name__ == "__main__":
    server = launch_llama_server_daemon()
    print(f"Launched llama-server for Gemma on port 8080 with PID {server.pid}")
    try:
        server.wait()
    except KeyboardInterrupt:
        print("Shutting down llama-server...")
        server.terminate()
