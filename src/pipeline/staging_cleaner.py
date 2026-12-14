from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil


class StagingCleaner:
    """Remove abandoned per-job staging directories after a retention period."""

    def __init__(
        self,
        root: str | Path,
        retention_hours: float = 24.0,
        protected: Callable[[Path], bool] | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.retention = timedelta(hours=retention_hours)
        self.protected = protected

    def prune(self, now: datetime | None = None) -> list[Path]:
        """Remove expired job directories and return the paths that were removed."""
        reference = now or datetime.now(timezone.utc)
        removed: list[Path] = []
        if not self.root.exists():
            return removed
        for candidate in self.root.iterdir():
            if candidate.name.startswith(".browser-") or not candidate.is_dir():
                continue
            if self.protected is not None and self.protected(candidate):
                continue
            modified = datetime.fromtimestamp(candidate.stat().st_mtime, timezone.utc)
            if reference - modified >= self.retention:
                shutil.rmtree(candidate)
                removed.append(candidate)
        return removed

    async def run(self, interval_seconds: float = 3600.0) -> None:
        """Prune staging repeatedly until the task is cancelled."""
        while True:
            await asyncio.to_thread(self.prune)
            await asyncio.sleep(interval_seconds)
