"""Serialize explicit local server startup and reject existing native instances."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
from typing import Iterator


@contextmanager
def server_launch_lock(port: int) -> Iterator[None]:
    """Hold a cross-process startup lock shared with the Windows batch wrapper."""
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("Server port must be an integer from 1 through 65535")
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateMutexW.argtypes = [
            ctypes.c_void_p,
            wintypes.BOOL,
            wintypes.LPCWSTR,
        ]
        kernel.CreateMutexW.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.CreateMutexW(
            None, False, f"Global\\FeedBack.LocalModel.Port.{port}"
        )
        if not handle:
            raise OSError(ctypes.get_last_error(), "Cannot create server startup mutex")
        acquired = False
        try:
            acquired = kernel.WaitForSingleObject(handle, 0) in (0, 128)
            if not acquired:
                raise RuntimeError(
                    "Another launcher is starting or running this server"
                )
            yield
        finally:
            if acquired:
                kernel.ReleaseMutex(handle)
            kernel.CloseHandle(handle)
    else:
        import fcntl

        path = Path(tempfile.gettempdir()) / f"feedback-local-model-{port}.lock"
        with path.open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(
                    "Another launcher is starting this server"
                ) from error
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


def ensure_server_absent(port: int) -> None:
    """Refuse occupied ports and native servers, including non-listening ones."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as error:
            raise RuntimeError(
                f"Port {port} is occupied; preserve the existing service"
            ) from error
    if os.name == "nt":
        command = [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "$ErrorActionPreference='Stop'; @(Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | Select-Object -ExpandProperty ProcessId) | ConvertTo-Json -Compress",
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        values = json.loads(result.stdout) if result.stdout.strip() else []
        present = bool(values)
    else:
        result = subprocess.run(
            ["ps", "-eo", "comm="],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        present = any(
            Path(name.strip()).name == "llama-server"
            for name in result.stdout.splitlines()
        )
    if present:
        raise RuntimeError(
            "A llama-server process already exists; wait for it or close it explicitly"
        )
