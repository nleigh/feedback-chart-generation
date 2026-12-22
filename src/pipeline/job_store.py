"""Atomically persist and retrieve pipeline job state with cross-platform resilience."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time

from src.models.job import JobState, JobStatus, utc_now


class JobReceiptError(ValueError):
    """A stored job cannot be safely reused or treated as absent."""


def settled(state: JobState) -> bool:
    """Check the same cleanup and broker holds on archive reads and writes."""
    return (
        state.status in {JobStatus.COMPLETED, JobStatus.CANCELLED, JobStatus.FAILED}
        and not state.cleanup_required
        and state.stage not in {"broker_unknown", "outcome_unknown", "cleanup_required"}
    )


def _read_receipt(path: Path) -> JobState:
    if path.is_symlink():
        raise JobReceiptError("Redirected job receipt")
    try:
        state = JobState.model_validate_json(path.read_bytes())
    except ValueError as exc:
        raise JobReceiptError("Unreadable job receipt") from exc
    if path.name != f"{state.job_id}.json":
        raise JobReceiptError("Job record identity mismatch")
    return state


class JobStore:
    """Atomically persist and retrieve pipeline job state."""

    def __init__(self, root: str | Path) -> None:
        self.unreadable: set[Path] = set()
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, job_id: str) -> Path:
        if len(job_id) != 32 or any(char not in "0123456789abcdef" for char in job_id):
            raise ValueError("Invalid job ID")
        return self.root / f"{job_id}.json"

    def save(self, state: JobState) -> JobState:
        """Persist a job atomically and return its updated state."""
        state.updated_at = utc_now()
        payload = state.model_dump(mode="json")
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{state.job_id}.", suffix=".tmp", dir=self.root
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            for attempt in range(10):
                try:
                    os.replace(temporary_name, self._path(state.job_id))
                    break
                except (PermissionError, OSError):
                    if attempt == 9:
                        raise
                    time.sleep(0.01)
        finally:
            temporary_path = Path(temporary_name)
            if temporary_path.exists():
                temporary_path.unlink()
        return state

    def get(self, job_id: str) -> JobState | None:
        """Return a job or ``None`` when it does not exist."""
        path = self._path(job_id)
        for attempt in range(5):
            try:
                return _read_receipt(path)
            except FileNotFoundError:
                return self.archived(job_id)
            except (PermissionError, OSError):
                if attempt == 4:
                    raise
                time.sleep(0.01)
        return None

    def archived(self, job_id: str) -> JobState | None:
        """Read a settled receipt for reconnects without returning it in live history."""
        archive = self.root / "archive" / self._path(job_id).name
        if archive.resolve() != archive:
            raise JobReceiptError("Redirected job archive")
        try:
            state = _read_receipt(archive)
        except FileNotFoundError:
            return None
        if not settled(state):
            raise JobReceiptError("Invalid archived job receipt")
        return state

    def list(self) -> list[JobState]:
        """Return all persisted jobs ordered newest first."""
        states: list[JobState] = []
        unreadable = set()
        for path in self.root.glob("*.json"):
            for attempt in range(5):
                try:
                    states.append(_read_receipt(path))
                    break
                except ValueError:
                    unreadable.add(path)
                    break
                except (PermissionError, OSError):
                    if attempt == 4:
                        raise
                    time.sleep(0.01)
        self.unreadable = unreadable
        return sorted(
            states, key=lambda state: (state.created_at, state.job_id), reverse=True
        )
