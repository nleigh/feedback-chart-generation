"""Windows child processes confined before execution to a kill-on-close job."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import subprocess
import time
from typing import Sequence

from src.agents.windows_job_identity import validate_job_name


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_int64),
        ("job_time", ctypes.c_int64),
        ("flags", wintypes.DWORD),
        ("minimum", ctypes.c_size_t),
        ("maximum", ctypes.c_size_t),
        ("active", wintypes.DWORD),
        ("affinity", ctypes.c_size_t),
        ("priority", wintypes.DWORD),
        ("scheduling", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("basic", _BasicLimits),
        ("io", ctypes.c_uint64 * 6),
        ("process_memory", ctypes.c_size_t),
        ("job_memory", ctypes.c_size_t),
        ("peak_process", ctypes.c_size_t),
        ("peak_job", ctypes.c_size_t),
    ]


class _Accounting(ctypes.Structure):
    _fields_ = [
        ("times", ctypes.c_int64 * 4),
        ("faults", wintypes.DWORD),
        ("total", wintypes.DWORD),
        ("active", wintypes.DWORD),
        ("terminated", wintypes.DWORD),
    ]


class _StartupInfo(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("reserved", wintypes.LPWSTR),
        ("desktop", wintypes.LPWSTR),
        ("title", wintypes.LPWSTR),
        ("x", wintypes.DWORD),
        ("y", wintypes.DWORD),
        ("width", wintypes.DWORD),
        ("height", wintypes.DWORD),
        ("columns", wintypes.DWORD),
        ("rows", wintypes.DWORD),
        ("fill", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("show", wintypes.WORD),
        ("reserved_size", wintypes.WORD),
        ("reserved_bytes", ctypes.c_void_p),
        ("stdin", wintypes.HANDLE),
        ("stdout", wintypes.HANDLE),
        ("stderr", wintypes.HANDLE),
    ]


class _StartupInfoEx(ctypes.Structure):
    _fields_ = [("startup", _StartupInfo), ("attributes", ctypes.c_void_p)]


class _ProcessInformation(ctypes.Structure):
    _fields_ = [
        ("process", wintypes.HANDLE),
        ("thread", wintypes.HANDLE),
        ("pid", wintypes.DWORD),
        ("tid", wintypes.DWORD),
    ]


def _create_process_in_job(
    kernel: ctypes.CDLL, job: int, command: Sequence[str]
) -> tuple[int, int, int]:
    """Create a suspended child atomically assigned to its Windows 10+ job."""
    kernel.InitializeProcThreadAttributeList.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    kernel.InitializeProcThreadAttributeList.restype = wintypes.BOOL
    kernel.UpdateProcThreadAttribute.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    kernel.UpdateProcThreadAttribute.restype = wintypes.BOOL
    kernel.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
    kernel.DeleteProcThreadAttributeList.restype = None
    kernel.CreateProcessW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.BOOL,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.LPCWSTR,
        ctypes.POINTER(_StartupInfoEx),
        ctypes.POINTER(_ProcessInformation),
    ]
    kernel.CreateProcessW.restype = wintypes.BOOL
    size = ctypes.c_size_t()
    kernel.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
    if not size.value:
        raise ctypes.WinError(ctypes.get_last_error())
    attributes = ctypes.create_string_buffer(size.value)
    if not kernel.InitializeProcThreadAttributeList(
        attributes, 1, 0, ctypes.byref(size)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        jobs = (wintypes.HANDLE * 1)(job)
        if not kernel.UpdateProcThreadAttribute(
            attributes, 0, 0x0002000D, jobs, ctypes.sizeof(jobs), None, None
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        startup = _StartupInfoEx()
        startup.startup.cb = ctypes.sizeof(startup)
        startup.attributes = ctypes.cast(attributes, ctypes.c_void_p)
        process = _ProcessInformation()
        command_line = ctypes.create_unicode_buffer(subprocess.list2cmdline(command))
        if not kernel.CreateProcessW(
            command[0],
            command_line,
            None,
            None,
            False,
            0x4 | 0x00080000 | subprocess.CREATE_NO_WINDOW,
            None,
            None,
            ctypes.byref(startup),
            ctypes.byref(process),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return process.process, process.thread, process.pid
    finally:
        kernel.DeleteProcThreadAttributeList(attributes)


class WindowsJobProcess:
    """Own a native child whose job is terminated when its supervisor exits.

    Windows 10+ creation atomically assigns the suspended child. The job handle is not
    inherited, so supervisor death closes its last handle. Call close explicitly
    before releasing resources reserved for this process.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        memory_limit_bytes: int | None = None,
        active_process_limit: int | None = None,
        job_name: str | None = None,
    ) -> None:
        if os.name != "nt":
            raise OSError("Windows job supervision requires Windows")
        if not command:
            raise ValueError("A child command is required")
        for value in (memory_limit_bytes, active_process_limit):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 1 <= value < 2**63
            ):
                raise ValueError("Job resource limits must be positive integers")
        if active_process_limit is not None and active_process_limit > 65536:
            raise ValueError("Job process limit exceeds supervision capacity")
        if job_name is not None:
            validate_job_name(job_name)
        import _winapi

        self.args = list(command)
        self._api = _winapi
        self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel = self._kernel
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.ResumeThread.argtypes = [wintypes.HANDLE]
        kernel.ResumeThread.restype = wintypes.DWORD
        kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel.TerminateJobObject.restype = wintypes.BOOL
        kernel.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.c_void_p,
        ]
        kernel.QueryInformationJobObject.restype = wintypes.BOOL
        ctypes.set_last_error(0)
        self._job = kernel.CreateJobObjectW(None, job_name)
        creation_error = ctypes.get_last_error()
        self._process = None
        self._termination_handles: list[int] = []
        self._termination_requested = False
        self.returncode = None
        if not self._job:
            raise ctypes.WinError(creation_error)
        if job_name is not None and creation_error == 183:
            _winapi.CloseHandle(self._job)
            self._job = None
            raise FileExistsError("Ingestion job identity already exists")
        thread = None
        try:
            limits = _ExtendedLimits()
            limits.basic.flags = 0x2000
            if memory_limit_bytes is not None:
                limits.basic.flags |= 0x200
                limits.job_memory = memory_limit_bytes
            if active_process_limit is not None:
                limits.basic.flags |= 0x8
                limits.basic.active = active_process_limit
            if not kernel.SetInformationJobObject(
                self._job, 9, ctypes.byref(limits), ctypes.sizeof(limits)
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            self._process, thread, self.pid = _create_process_in_job(
                kernel, self._job, command
            )
            if kernel.ResumeThread(thread) == 0xFFFFFFFF:
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            if self._process is not None:
                _winapi.TerminateProcess(self._process, 1)
                _winapi.WaitForSingleObject(self._process, _winapi.INFINITE)
            self.close()
            raise
        finally:
            if thread is not None:
                _winapi.CloseHandle(thread)

    def poll(self) -> int | None:
        """Return the child exit code only once its process is signaled."""
        if (
            self._process is not None
            and self._api.WaitForSingleObject(self._process, 0) == 0
        ):
            self.returncode = self._api.GetExitCodeProcess(self._process)
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        """Wait for the owned child, preserving subprocess timeout behavior."""
        if self._process is None:
            if self.returncode is None:
                raise RuntimeError("Process is closed")
            return self.returncode
        milliseconds = (
            self._api.INFINITE if timeout is None else max(0, int(timeout * 1000))
        )
        result = self._api.WaitForSingleObject(self._process, milliseconds)
        if result == self._api.WAIT_TIMEOUT:
            raise subprocess.TimeoutExpired(self.args, timeout)
        self.returncode = self._api.GetExitCodeProcess(self._process)
        return self.returncode

    def terminate(self) -> None:
        """Terminate the entire owned job, including ordinary descendants."""
        if self._job and not self._termination_requested:
            self._termination_handles.extend(self._member_handles())
            if not self._kernel.TerminateJobObject(self._job, 1):
                raise ctypes.WinError(ctypes.get_last_error())
            self._termination_requested = True

    def _member_handles(self) -> list[int]:
        capacity = 64
        while capacity <= 65536:
            size = 8 + capacity * ctypes.sizeof(ctypes.c_size_t)
            buffer = ctypes.create_string_buffer(size)
            if self._kernel.QueryInformationJobObject(self._job, 3, buffer, size, None):
                count = ctypes.c_uint32.from_buffer(buffer, 4).value
                pids = (ctypes.c_size_t * count).from_buffer(buffer, 8)
                handles = []
                try:
                    for pid in pids:
                        try:
                            handles.append(self._api.OpenProcess(0x100000, False, pid))
                        except OSError as exc:
                            if exc.winerror != 87:
                                raise
                    return handles
                except BaseException:
                    for handle in handles:
                        self._api.CloseHandle(handle)
                    raise
            if ctypes.get_last_error() != 234:
                raise ctypes.WinError(ctypes.get_last_error())
            capacity *= 2
        raise RuntimeError("Owned process tree exceeds inspection limit")

    def close(self) -> None:
        """Terminate the owned job and close all retained native handles."""
        if self._job:
            self.terminate()
            for handle in self._termination_handles:
                if self._api.WaitForSingleObject(handle, 10000) != 0:
                    raise RuntimeError("Owned process did not finish terminating")
            for handle in self._termination_handles:
                self._api.CloseHandle(handle)
            self._termination_handles.clear()
            deadline = time.monotonic() + 10
            while True:
                accounting = _Accounting()
                if not self._kernel.QueryInformationJobObject(
                    self._job,
                    1,
                    ctypes.byref(accounting),
                    ctypes.sizeof(accounting),
                    None,
                ):
                    raise ctypes.WinError(ctypes.get_last_error())
                if accounting.active == 0:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("Owned process tree did not finish terminating")
                time.sleep(0.01)
            self._api.CloseHandle(self._job)
            self._job = None
        if self._process is not None:
            self.wait()
            self._api.CloseHandle(self._process)
            self._process = None
