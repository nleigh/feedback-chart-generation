"""Cross-process GPU lockfile preventing concurrent RTX 5090 collisions across sessions."""

from __future__ import annotations

import atexit
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import socket
import sys
import time
from typing import Any, Iterator
import uuid

from src.config import resolve_models_dir

DEFAULT_GPU_LOCK_PATH = resolve_models_dir() / ".gpu.lock"
FALLBACK_GPU_LOCK_PATH = Path(__file__).resolve().parents[2] / "scratch" / ".gpu.lock"
GPU_LOCK_TOKEN_ENV = "RS_GPU_LOCK_TOKEN"
GPU_LOCK_PATH_ENV = "RS_GPU_LOCK_PATH"
VRAM_LOCK_PATH_ENV = "FEEDBACK_GPU_LOCK_PATH"


class GPULockError(RuntimeError):
    """Raised when another active process already owns the exclusive GPU lock."""

    def __init__(self, message: str, holder: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.holder = holder or {}


def resolve_default_gpu_lock_path() -> Path:
    """Resolve the canonical cross-process GPU lockfile path."""
    override = os.environ.get(GPU_LOCK_PATH_ENV, "").strip()
    if override:
        return Path(override)
    if DEFAULT_GPU_LOCK_PATH.parent.is_dir():
        return DEFAULT_GPU_LOCK_PATH
    return FALLBACK_GPU_LOCK_PATH


def resolve_os_gpu_lock_path(lock_path: Path | None = None) -> Path:
    """Resolve the companion OS file-lock path shared with `VRAMManager`."""
    if lock_path is not None:
        return lock_path.with_suffix(lock_path.suffix + ".oslock")
    explicit_vram = os.environ.get(VRAM_LOCK_PATH_ENV, "").strip()
    if explicit_vram:
        return Path(explicit_vram)
    base = resolve_default_gpu_lock_path()
    return base.with_suffix(base.suffix + ".oslock")


def get_pid_create_time(pid: int) -> float | None:
    """Return an OS-level process creation timestamp for PID-reuse detection."""
    if pid <= 0:
        return None
    if sys.platform == "win32":

        class _FileTime(ctypes.Structure):
            _fields_ = [
                ("dwLowDateTime", ctypes.c_uint32),
                ("dwHighDateTime", ctypes.c_uint32),
            ]

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return None
        try:
            creation = _FileTime()
            exit_t = _FileTime()
            kernel_t = _FileTime()
            user_t = _FileTime()
            ok = kernel32.GetProcessTimes(
                handle,
                ctypes.byref(creation),
                ctypes.byref(exit_t),
                ctypes.byref(kernel_t),
                ctypes.byref(user_t),
            )
            if not ok:
                return None
            ticks = (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)
            return float(ticks) / 1e7
        finally:
            kernel32.CloseHandle(handle)
    stat_path = Path(f"/proc/{int(pid)}/stat")
    if stat_path.is_file():
        try:
            raw = stat_path.read_text(encoding="utf-8", errors="ignore")
            after_comm = raw.rsplit(")", 1)[1].split()
            return float(after_comm[19])
        except Exception:
            return None
    return None


def is_pid_alive(pid: int, *, expected_create_time: float | None = None) -> bool:
    """Return True if the operating system reports the same active process for ``pid``."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    alive = False
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        process_query_limited = 0x1000
        still_active = 259
        handle = kernel32.OpenProcess(process_query_limited, False, int(pid))
        if not handle:
            err = int(ctypes.GetLastError())
            alive = err == 5
        else:
            try:
                code = ctypes.c_ulong(0)
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)) == 0:
                    alive = False
                else:
                    alive = int(code.value) == still_active
            finally:
                kernel32.CloseHandle(handle)
    else:
        try:
            os.kill(int(pid), 0)
            alive = True
        except PermissionError:
            alive = True
        except OSError:
            alive = False
    if not alive:
        return False
    if expected_create_time is not None:
        actual = get_pid_create_time(pid)
        if actual is not None and abs(actual - expected_create_time) > 1.0:
            return False
    return True


def read_gpu_lock_info(lock_path: Path | None = None) -> dict[str, Any] | None:
    """Read lockfile metadata JSON if present, returning None when absent or unreadable."""
    target = lock_path or resolve_default_gpu_lock_path()
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


class CrossProcessGPULock:
    """Exclusive PID-tracked GPU lease with stale-lock recovery and child inheritance."""

    def __init__(
        self,
        job_name: str,
        *,
        lock_path: Path | None = None,
        force: bool = False,
        command: str | None = None,
    ) -> None:
        self.job_name = str(job_name)
        self._explicit_lock_path = lock_path
        self.lock_path = lock_path or resolve_default_gpu_lock_path()
        self.os_lock_path = resolve_os_gpu_lock_path(lock_path)
        self.force = bool(force)
        self.command = command or " ".join(sys.argv[:6])
        self.token = str(uuid.uuid4())
        self._acquired = False
        self._inherited = False
        self._prev_env_token: str | None = None
        self._atexit_registered = False
        self._os_lock: Any = None

    def _write_lock_exclusive(self, payload: dict[str, Any]) -> bool:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(payload, indent=2).encode("utf-8")
        staging = (
            self.lock_path.parent / f".gpu.lock.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            fd = os.open(str(staging), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                os.write(fd, encoded)
            finally:
                os.close(fd)
            try:
                os.link(str(staging), str(self.lock_path))
                return True
            except FileExistsError:
                return False
            except OSError:
                flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
                try:
                    direct_fd = os.open(str(self.lock_path), flags, 0o600)
                except FileExistsError:
                    return False
                try:
                    os.write(direct_fd, encoded)
                finally:
                    os.close(direct_fd)
                return True
        finally:
            try:
                staging.unlink(missing_ok=True)
            except OSError:
                pass

    def acquire(self) -> dict[str, Any]:
        """Acquire the GPU lock atomically, recovering dead locks or raising GPULockError."""
        env_token = os.environ.get(GPU_LOCK_TOKEN_ENV, "").strip()
        existing = read_gpu_lock_info(self.lock_path)
        if existing is not None and env_token and existing.get("token") == env_token:
            holder_pid = int(existing.get("pid", 0) or 0)
            holder_ct = existing.get("process_create_time")
            expected_ct = (
                float(holder_ct) if isinstance(holder_ct, (int, float)) else None
            )
            if is_pid_alive(holder_pid, expected_create_time=expected_ct):
                self._inherited = True
                return existing

        from src.orchestration.process_lock import ProcessLock

        os_lock = ProcessLock(self.os_lock_path)
        os_lock_acquired = os_lock._try_acquire()
        if not os_lock_acquired and not self.force:
            holder_info = existing or read_gpu_lock_info(self.lock_path) or {}
            holder_job = holder_info.get("job", "VRAMManager")
            holder_pid = holder_info.get("pid", "unknown")
            raise GPULockError(
                f"GPU OS lock active at {self.os_lock_path}: held by PID {holder_pid} "
                f"({holder_job}). Wait for it to finish or pass --force-gpu-lock.",
                holder=holder_info or {"os_lock_path": str(self.os_lock_path)},
            )

        payload = {
            "pid": os.getpid(),
            "parent_pid": os.getppid(),
            "process_create_time": get_pid_create_time(os.getpid()),
            "job": self.job_name,
            "command": self.command[:240],
            "hostname": socket.gethostname(),
            "token": self.token,
            "acquired_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        try:
            for _ in range(3):
                if self._write_lock_exclusive(payload):
                    self._os_lock = os_lock if os_lock_acquired else None
                    self._acquired = True
                    self._prev_env_token = os.environ.get(GPU_LOCK_TOKEN_ENV)
                    os.environ[GPU_LOCK_TOKEN_ENV] = self.token
                    if not self._atexit_registered:
                        atexit.register(self.release)
                        self._atexit_registered = True
                    return payload

                holder = read_gpu_lock_info(self.lock_path)
                if holder is None:
                    time.sleep(0.025)
                    holder = read_gpu_lock_info(self.lock_path)
                if holder is None:
                    try:
                        age = time.time() - self.lock_path.stat().st_mtime
                    except OSError:
                        continue
                    if age >= 1.0:
                        try:
                            self.lock_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                    continue

                holder_pid = int(holder.get("pid", 0) or 0)
                holder_ct = holder.get("process_create_time")
                expected_ct = (
                    float(holder_ct) if isinstance(holder_ct, (int, float)) else None
                )
                if self.force or not is_pid_alive(
                    holder_pid, expected_create_time=expected_ct
                ):
                    try:
                        self.lock_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue

                raise GPULockError(
                    f"GPU lock active at {self.lock_path}: held by PID {holder_pid} "
                    f"({holder.get('job', 'unknown')}) since {holder.get('acquired_at', 'unknown')}. "
                    f"Wait for it to finish or pass --force-gpu-lock.",
                    holder=holder,
                )

            raise GPULockError(
                f"Unable to acquire GPU lock at {self.lock_path} after stale cleanup retries."
            )
        except BaseException:
            if not self._acquired and os_lock_acquired:
                try:
                    os_lock.release()
                except Exception:
                    pass
            raise

    def release(self) -> None:
        """Release the GPU lock if this instance owns the active token."""
        if not self._acquired:
            return
        self._acquired = False
        if self._prev_env_token is None:
            os.environ.pop(GPU_LOCK_TOKEN_ENV, None)
        else:
            os.environ[GPU_LOCK_TOKEN_ENV] = self._prev_env_token
        holder = read_gpu_lock_info(self.lock_path)
        if holder is None or holder.get("token") == self.token:
            try:
                self.lock_path.unlink(missing_ok=True)
            except OSError:
                pass
        if self._os_lock is not None:
            os_lock, self._os_lock = self._os_lock, None
            try:
                os_lock.release()
            except Exception:
                pass

    def __enter__(self) -> dict[str, Any]:
        return self.acquire()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


@contextmanager
def acquire_gpu_lock(
    job_name: str,
    *,
    lock_path: Path | None = None,
    force: bool = False,
    enabled: bool = True,
) -> Iterator[dict[str, Any] | None]:
    """Context manager acquiring the exclusive cross-process GPU lock."""
    if not enabled:
        yield None
        return
    lock = CrossProcessGPULock(job_name, lock_path=lock_path, force=force)
    info = lock.acquire()
    try:
        yield info
    finally:
        lock.release()
