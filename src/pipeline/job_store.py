"""Atomically persist and retrieve pipeline job state with cross-platform resilience."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import re
import tempfile
from threading import RLock
import time
from typing import NamedTuple
from uuid import uuid4

from src.models.job import JobState, JobStatus, utc_now
from src.orchestration.process_lock import ProcessLock


class JobReceiptError(ValueError):
    """A stored job cannot be safely reused or treated as absent."""


class StaleAttempt(JobReceiptError):
    """A different worker or a terminal transition has superseded this write."""


def settled(state: JobState) -> bool:
    """Check the same cleanup and broker holds on archive reads and writes."""
    return (
        state.status in {JobStatus.COMPLETED, JobStatus.CANCELLED, JobStatus.FAILED}
        and not state.cancellation_pending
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
    if (
        not {"created_at", "updated_at"} <= state.model_fields_set
        or state.created_at.utcoffset() is None
        or state.updated_at.utcoffset() is None
    ):
        raise JobReceiptError("Missing or timezone-naive job timestamp")
    return state


class _Entry(NamedTuple):
    owner: str
    status: JobStatus
    created: datetime
    updated: datetime

    @classmethod
    def from_state(cls, state: JobState) -> _Entry:
        return cls(state.owner_id, state.status, state.created_at, state.updated_at)


class _History:
    def __init__(self, stamp: int, states: list[JobState]) -> None:
        self.stamp = stamp
        self.entries: dict[str, _Entry] = {}
        self.groups: dict[tuple[str, JobStatus | None], list[tuple[datetime, str]]] = {}
        for state in reversed(states):
            self.update(state)

    def update(self, state: JobState) -> None:
        entry = _Entry.from_state(state)
        old = self.entries.get(state.job_id)
        self.entries[state.job_id] = entry
        if old and old._replace(updated=entry.updated) == entry:
            return
        if old:
            for group in ((old.owner, None), (old.owner, old.status)):
                keys = self.groups[group]
                keys.pop(bisect_left(keys, (old.created, state.job_id)))
                if not keys:
                    del self.groups[group]
        for group in ((entry.owner, None), (entry.owner, entry.status)):
            insort(self.groups.setdefault(group, []), (entry.created, state.job_id))


class JobStore:
    """Atomically persist and retrieve pipeline job state."""

    def __init__(self, root: str | Path) -> None:
        self.unreadable: set[Path] = set()
        self.quarantined: set[Path] = set()
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._history: _History | None = None

    def _path(self, job_id: str) -> Path:
        if len(job_id) != 32 or any(char not in "0123456789abcdef" for char in job_id):
            raise ValueError("Invalid job ID")
        return self.root / f"{job_id}.json"

    def quarantine_entries(self) -> dict[Path, Path]:
        """Map held live names to their offline evidence, including after restart."""
        directory = self.root / "quarantine"
        if not directory.exists() and not directory.is_symlink():
            return {}
        if directory.is_symlink() or directory.resolve() != directory:
            raise JobReceiptError("Redirected job quarantine")
        entries: dict[Path, Path] = {}
        if not directory.is_dir():
            raise JobReceiptError("Invalid job quarantine")
        for path in directory.iterdir():
            digest, _, name = path.name.partition(".")
            live = self.root / name
            if (
                not re.fullmatch("[0-9a-f]{64}", digest)
                or not name.endswith(".json")
                or live in entries
                or path.is_symlink()
                or not path.is_file()
            ):
                raise JobReceiptError("Invalid quarantine entry")
            entries[live] = path
        return entries

    def _available_path(self, job_id: str) -> Path:
        path = self._path(job_id)
        if path in self.quarantine_entries():
            raise JobReceiptError("Job receipt quarantined")
        return path

    def _process_lock(self, job_id: str, kind: str) -> ProcessLock:
        self._path(job_id)
        key = job_id[:2] if kind == "receipt" else job_id
        path = self.root / ".locks" / f"{kind}-{key}.lock"
        if path.resolve() != path or path.is_symlink():
            raise JobReceiptError("Redirected job lock")
        return ProcessLock(path)

    @contextmanager
    def _writer(self, job_id: str) -> Iterator[None]:
        with self._lock:
            lock = self._process_lock(job_id, "receipt")
            lock.acquire_blocking()
            try:
                yield
            finally:
                lock.release()

    @contextmanager
    def attempt(
        self, job_id: str, *, expected: JobState | None = None, recovery: bool = False
    ) -> Iterator[JobState | None]:
        """Own execution through cleanup, or decline a busy or superseded job."""
        lock = self._process_lock(job_id, "worker")
        try:
            lock.acquire_blocking(timeout_seconds=0)
        except TimeoutError:
            yield None
            return
        try:
            with self._writer(job_id):
                state = self.get(job_id)
                eligible = (
                    {JobStatus.PENDING, JobStatus.PROCESSING}
                    if recovery
                    else {JobStatus.PENDING}
                )
                if (
                    state is None
                    or state.status not in eligible
                    or (expected is not None and state != expected)
                    or (recovery and expected is None)
                ):
                    state = None
                else:
                    state.attempt_id = uuid4().hex
                    if not recovery:
                        state.status = JobStatus.PROCESSING
                        state.stage = "starting"
                    self._history = None
                    self._save(state, claim=True)
            yield state
        finally:
            lock.release()

    @contextmanager
    def submission(self, job_id: str) -> Iterator[bool]:
        """Protect a submission's staged bytes until admission is durable."""
        lock = self._process_lock(job_id, "upload")
        try:
            lock.acquire_blocking(timeout_seconds=0)
        except TimeoutError:
            yield False
            return
        try:
            yield True
        finally:
            lock.release()

    def uploading(self, job_id: str) -> bool:
        """Probe the per-submission lock during pruning and restart."""
        return self._process_lock(job_id, "upload").locked()

    def save(self, state: JobState) -> JobState:
        """Persist a job atomically and return its updated state."""
        with self._writer(state.job_id):
            if state.created_at.utcoffset() is None:
                raise JobReceiptError("Timezone-naive job creation timestamp")
            history = self._history
            self._history = None
            stamp = self.root.stat().st_mtime_ns
            self._save(state)
            if history and stamp == history.stamp:
                history.update(state)
                history.stamp = self.root.stat().st_mtime_ns
                self._history = history
            return state

    def worker_active(self, job_id: str) -> bool:
        """Probe the execution lock without trusting the lock file's presence."""
        return self._process_lock(job_id, "worker").locked()

    def finish_cancellation(self, worker: JobState) -> None:
        """Release the staging hold only after the owning local worker has drained."""
        with self._writer(worker.job_id):
            state = self.get(worker.job_id)
            if (
                not state
                or not worker.attempt_id
                or worker.attempt_id != state.attempt_id
            ):
                raise StaleAttempt("Cannot acknowledge another job attempt")
            if state.status != JobStatus.CANCELLED or not state.cancellation_pending:
                return
            self._history = None
            self._save(state, drained=True)

    def _save(
        self, state: JobState, *, claim: bool = False, drained: bool = False
    ) -> None:
        destination = self._available_path(state.job_id)
        if destination.exists():
            previous = _read_receipt(destination)
            if not claim and previous.attempt_id != state.attempt_id:
                raise StaleAttempt("Job attempt no longer owns this receipt")
            if previous.status == JobStatus.CANCELLED:
                state.cancellation_pending = (
                    previous.cancellation_pending and not drained
                )
            elif state.status == JobStatus.CANCELLED:
                state.cancellation_pending = bool(
                    previous.status == JobStatus.PROCESSING and previous.attempt_id
                )
            if previous.attempt_id is not None or claim:
                if any(
                    getattr(previous, field) != getattr(state, field)
                    for field in (
                        "owner_id",
                        "workflow",
                        "source_kind",
                        "source_name",
                        "request_sha256",
                        "qa_mode",
                        "preset",
                        "melody_mode",
                        "compact_grips",
                        "separator",
                        "stage1_backend",
                        "corroborator",
                        "exporters",
                        "staged_path",
                        "created_at",
                    )
                ):
                    raise StaleAttempt("Cannot change a claimed job identity")
                if (
                    state.status == JobStatus.PENDING
                    and previous.status != JobStatus.PENDING
                ):
                    raise StaleAttempt("Cannot requeue a claimed job")
                if previous.status in {
                    JobStatus.CANCELLED,
                    JobStatus.COMPLETED,
                    JobStatus.FAILED,
                } and (
                    (previous.cleanup_required and not state.cleanup_required)
                    or any(
                        getattr(previous, field) != getattr(state, field)
                        for field in JobState.model_fields
                        if field
                        not in {
                            "progress",
                            "stage",
                            "updated_at",
                            "cleanup_required",
                            "cleanup_notes",
                            "cancellation_pending",
                            "error",
                        }
                    )
                ):
                    raise StaleAttempt("Cannot replace a terminal job result")
        elif state.attempt_id is not None:
            raise StaleAttempt("Missing job receipt for claimed attempt")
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
                    os.replace(temporary_name, destination)
                    break
                except (PermissionError, OSError):
                    if attempt == 9:
                        raise
                    time.sleep(0.01)
        finally:
            temporary_path = Path(temporary_name)
            if temporary_path.exists():
                temporary_path.unlink()

    def get(self, job_id: str) -> JobState | None:
        """Return a job or ``None`` when it does not exist."""
        path = self._available_path(job_id)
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
        archive = self.root / "archive" / self._available_path(job_id).name
        if archive.resolve() != archive:
            raise JobReceiptError("Redirected job archive")
        try:
            state = _read_receipt(archive)
        except FileNotFoundError:
            return None
        if not settled(state):
            raise JobReceiptError("Invalid archived job receipt")
        return state

    def invalidate_history(self) -> None:
        """Discard derived page keys before offline receipt moves."""
        with self._lock:
            self._history = None

    def page(
        self,
        owner: str,
        *,
        status: JobStatus | None,
        before: tuple[datetime, str] | None,
        offset: int,
        limit: int,
    ) -> list[JobState]:
        """Seek an owner page and revalidate each live receipt before disclosure."""
        with self._lock:
            for _ in range(2):
                history = self._history
                if not history or history.stamp != self.root.stat().st_mtime_ns:
                    self.list()
                    history = self._history
                if not history:
                    continue
                keys = history.groups.get((owner, status), [])
                end = bisect_left(keys, before) if before else len(keys)
                end = max(0, end - offset)
                states = []
                quarantined = self.quarantine_entries()
                for _, job_id in reversed(keys[max(0, end - limit) : end]):
                    path = self._path(job_id)
                    if path in quarantined:
                        break
                    try:
                        state = _read_receipt(path)
                    except (JobReceiptError, FileNotFoundError, PermissionError):
                        break
                    if _Entry.from_state(state) != history.entries[job_id]:
                        break
                    states.append(state)
                else:
                    if history.stamp == self.root.stat().st_mtime_ns:
                        return states
                self._history = None
            raise JobReceiptError("Job history changed during pagination")

    def _scan(self) -> list[JobState]:
        states: list[JobState] = []
        unreadable = set()
        self.quarantined = set(self.quarantine_entries())
        for path in self.root.glob("*.json"):
            if path in self.quarantined:
                unreadable.add(path)
                continue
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

    def list(self) -> list[JobState]:
        """Return all persisted jobs ordered newest first and rebuild the index."""
        with self._lock:
            self._history = None
            stamp = self.root.stat().st_mtime_ns
            states = self._scan()
            if self.root.stat().st_mtime_ns == stamp:
                self._history = _History(stamp, states)
            return states
