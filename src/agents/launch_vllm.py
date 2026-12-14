from __future__ import annotations

import subprocess
import time


def launch_vllm_daemon(
    model: str = "google/gemma-4-12b-it",
    gpu_memory_utilization: float = 0.70,
    max_model_len: int = 8192,
    port: int = 8000,
    enable_lora: bool = True,
    lora_modules: str | list[str] | None = None,
) -> subprocess.Popen[str]:
    """Launch the vLLM server module as a background daemon.

    Parameters
    ----------
    model : str
        The HuggingFace model identifier, by default "google/gemma-4-12b-it".
    gpu_memory_utilization : float
        Fraction of GPU memory to reserve, by default 0.70.
    max_model_len : int
        Maximum context window size, by default 8192.
    port : int
        The local port to bind the OpenAI-compatible API, by default 8000.
    enable_lora : bool
        Whether to enable dynamic LoRA adapter loading via ``--enable-lora``,
        by default True.
    lora_modules : str | list[str] | None
        Optional LoRA module definition string(s) or path(s) passed to
        ``--lora-modules``, by default None.

    Returns
    -------
    subprocess.Popen
        The running daemon process object.
    """
    command = [
        "uvx",
        "--python",
        "3.11",
        "--from",
        "vllm==0.35.0",
        "vllm",
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-model-len",
        str(max_model_len),
        "--port",
        str(port),
    ]

    if enable_lora:
        command.append("--enable-lora")

    if lora_modules:
        if isinstance(lora_modules, str):
            command.extend(["--lora-modules", lora_modules])
        else:
            for lora_module in lora_modules:
                command.extend(["--lora-modules", lora_module])

    print(f"Starting vLLM: {' '.join(command)}")

    # Launch daemon detached from python stdout blocking
    process = subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        text=True,
    )

    # Give server time to load model into VRAM
    time.sleep(10)

    if process.poll() is not None:
        raise RuntimeError(
            f"vLLM failed to start. Ensure uvx is installed and HF_TOKEN is set for {model}."
        )

    return process


if __name__ == "__main__":
    process = launch_vllm_daemon()
    print(
        f"Launched vLLM daemon for google/gemma-4-12b-it on port 8000 with PID {process.pid}"
    )
    try:
        process.wait()
    except KeyboardInterrupt:
        print("Shutting down vLLM daemon...")
        process.terminate()
