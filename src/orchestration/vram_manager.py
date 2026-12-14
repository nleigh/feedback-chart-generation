from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
import datetime
import os
import json
from pathlib import Path
import threading
from typing import AsyncGenerator, Any, Iterator
import logging

from src.orchestration.process_lock import ProcessLock

logger = logging.getLogger(__name__)


@dataclass
class GPUReservation:
    """Active GPU memory allocation tracking record."""

    reservation_id: str
    model_name: str
    vram_estimate_mb: int
    acquired_at: str = field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )


class SharedGPULock(ProcessLock):
    """Publish advisory owner metadata while OS locking enforces exclusion."""

    @property
    def metadata_path(self) -> Path:
        """Return the shared reservation metadata path."""
        return self.path.with_suffix(self.path.suffix + ".json")

    def publish(self, record: dict[str, Any]) -> None:
        """Publish advisory metadata while exclusively owning the lock."""
        if self._descriptor is None:
            raise RuntimeError("Cannot publish without owning the GPU lock")
        with self.metadata_path.open("w", encoding="utf-8") as stream:
            json.dump({**record, "pid": os.getpid()}, stream)

    async def acquire(self) -> bool:
        """Acquire the shared lock and publish a generic pipeline reservation."""
        await super().acquire()
        try:
            self.publish(
                {
                    "reservation_id": f"gpu_res_{os.urandom(8).hex()}",
                    "model_name": "pipeline",
                    "vram_estimate_mb": None,
                    "acquired_at": datetime.datetime.now(
                        datetime.timezone.utc
                    ).isoformat(),
                }
            )
        except BaseException:
            self.release()
            raise
        return True

    def snapshot(self) -> list[dict[str, Any]]:
        """Report live contention; owner metadata is advisory during transitions."""
        if not self.locked():
            return []
        try:
            with self.metadata_path.open(encoding="utf-8") as stream:
                record = json.loads(stream.read(65537))
            if not isinstance(record, dict):
                raise ValueError("Invalid owner metadata")
        except (OSError, ValueError):
            record = {"model_name": "unknown"}
        return [{**record, "metadata_advisory": True}]


class VRAMManager:
    """Serialize cooperating local processes using a shared GPU lock path.

    External model servers and training runners must join the same protocol to
    be coordinated. Reservations are not measurements of free RAM or VRAM.
    """

    _instance: VRAMManager | None = None
    _lock = threading.Lock()
    _max_workers: int = 1
    _semaphore: SharedGPULock

    def __new__(cls) -> VRAMManager:
        with cls._lock:
            if cls._instance is None:
                if int(os.environ.get("MAX_GPU_WORKERS", "1")) != 1:
                    raise ValueError("MAX_GPU_WORKERS must be 1 for exclusive GPU use")
                instance = super().__new__(cls)
                explicit = os.environ.get("FEEDBACK_GPU_LOCK_PATH", "").strip()
                if explicit:
                    path = Path(explicit).resolve()
                else:
                    from src.utils.gpu_lock import resolve_os_gpu_lock_path

                    path = resolve_os_gpu_lock_path().resolve()
                instance._semaphore = SharedGPULock(path)
                cls._instance = instance
        return cls._instance

    @property
    def semaphore(self) -> SharedGPULock:
        """Return the cross-process lock retained by legacy pipeline callers."""
        return self._semaphore

    @asynccontextmanager
    async def reserve_gpu(
        self,
        model_name: str,
        vram_estimate_mb: int = 1000,
        timeout_seconds: float = 60.0,
    ) -> AsyncGenerator[GPUReservation, None]:
        """Reserve one cooperating process's GPU stage until context exit."""
        res = GPUReservation(
            reservation_id=f"gpu_res_{os.urandom(8).hex()}",
            model_name=model_name,
            vram_estimate_mb=vram_estimate_mb,
        )
        try:
            await asyncio.wait_for(self.semaphore.acquire(), timeout=timeout_seconds)
        except asyncio.TimeoutError as exc:
            raise RuntimeError(f"GPU reservation timeout for {model_name}") from exc
        try:
            res.acquired_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
            self.semaphore.publish(
                {
                    "reservation_id": res.reservation_id,
                    "model_name": res.model_name,
                    "vram_estimate_mb": res.vram_estimate_mb,
                    "acquired_at": res.acquired_at,
                }
            )
            yield res
        finally:
            self.semaphore.release()

    @contextmanager
    def reserve_gpu_sync(
        self,
        model_name: str,
        vram_estimate_mb: int = 1000,
        timeout_seconds: float = 60.0,
    ) -> Iterator[GPUReservation]:
        """Reserve the same OS lock for synchronous training or native work."""
        try:
            self.semaphore.acquire_blocking(timeout_seconds)
        except TimeoutError as exc:
            raise RuntimeError(f"GPU reservation timeout for {model_name}") from exc
        try:
            res = GPUReservation(
                reservation_id=f"gpu_res_{os.urandom(8).hex()}",
                model_name=model_name,
                vram_estimate_mb=vram_estimate_mb,
            )
            self.semaphore.publish(
                {
                    "reservation_id": res.reservation_id,
                    "model_name": res.model_name,
                    "vram_estimate_mb": res.vram_estimate_mb,
                    "acquired_at": res.acquired_at,
                }
            )
            yield res
        finally:
            self.semaphore.release()

    def get_active_reservations(self) -> list[dict[str, Any]]:
        """Observe shared lock ownership, ignoring stale metadata after a crash."""
        return self.semaphore.snapshot()

    def check_readiness(self) -> dict[str, Any]:
        """Report reservation coordination, not model or memory readiness."""
        reservations = self.get_active_reservations()
        return {
            "status": "ready",
            "active_leases": len(reservations),
            "max_workers": self._max_workers,
            "reservations": reservations,
            "coordination_scope": "cooperating processes sharing a local lock path",
        }


def get_vram_manager() -> VRAMManager:
    """Return this process's handle to the shared GPU coordinator."""
    return VRAMManager()
