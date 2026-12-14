"""Bounded Windows job-name queries for ingestion ownership reconciliation."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import re


def validate_job_name(name: str) -> None:
    """Require an application-owned session-local random job identity."""
    if not isinstance(name, str) or not re.fullmatch(
        r"Local\\FeedBackIngestion-[0-9a-f]{32}", name
    ):
        raise ValueError("Invalid ingestion job identity")


def named_job_present(name: str) -> bool:
    """Check the current session namespace without retaining an observer handle.

    Absence alone does not authorize cleanup: callers must separately validate
    their durable ownership record and its session and host identity.
    """
    validate_job_name(name)
    if os.name != "nt":
        raise OSError("Windows job identity requires Windows")
    import _winapi

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenJobObjectW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.OpenJobObjectW.restype = wintypes.HANDLE
    handle = kernel.OpenJobObjectW(4, False, name)
    if not handle:
        error = ctypes.get_last_error()
        if error == 2:
            return False
        raise ctypes.WinError(error)
    try:
        return True
    finally:
        _winapi.CloseHandle(handle)
