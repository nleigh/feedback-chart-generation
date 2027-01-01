from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from typing import Any
from uuid import uuid4

from src.orchestration.dlq_handler import DeadLetterQueue
from src.orchestration.owned_call import run_owned_call
from src.orchestration.queue_script import TRANSITION

logger = logging.getLogger(__name__)


class BrokerOutcomeUnknown(RuntimeError):
    """Require broker reconciliation after a response or connection failure."""

    def __init__(self, operation: str) -> None:
        self.operation = operation
        super().__init__(
            f"Redis {operation} outcome is unknown; retained broker state requires reconciliation"
        )

    @property
    def is_transport_error(self) -> bool:
        """Recognize transient transport and promotion errors, excluding bad credentials."""
        from redis import exceptions

        return isinstance(
            self.__cause__,
            (
                exceptions.ConnectionError,
                exceptions.TimeoutError,
                exceptions.ReadOnlyError,
                exceptions.MasterDownError,
                ConnectionError,
                TimeoutError,
            ),
        ) and not isinstance(
            self.__cause__,
            (exceptions.AuthenticationError, exceptions.AuthorizationError),
        )


class SubmissionOutcomeUnknown(RuntimeError):
    """Retain the assigned identity for retry after a lost broker response."""

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        super().__init__(
            f"Redis submission outcome is unknown for {task_id}; retry the same task_id and payload"
        )


@dataclass
class TaskLease:
    """Broker-issued identity and deadline for one exclusive processing attempt."""

    task_id: str
    worker_id: str
    lease_id: str
    acquired_at: float
    expires_at: float
    retry_count: int = 0

    @property
    def is_expired(self) -> bool:
        """Return a local-clock estimate; broker transitions decide ownership."""
        return time.time() >= self.expires_at


class ReapResult(dict[str, Any]):
    """Recovery outcome with compatibility accessors for existing consumers."""

    @property
    def task_id(self) -> str:
        """Return the recovered task identity."""
        return str(self.get("task_id", ""))

    @property
    def action(self) -> str:
        """Return requeued or dead_lettered."""
        return str(self.get("action", ""))

    @property
    def retry_count(self) -> int:
        """Return the consumed retry count."""
        return int(self.get("retry_count", 0))

    def __eq__(self, other: object) -> bool:
        """Compare to a result dictionary or task identifier."""
        return (
            self.task_id == other if isinstance(other, str) else super().__eq__(other)
        )


def _positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _budget(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 1000:
        raise ValueError("Retry budget must be an integer between 0 and 1000")
    return value


class RedisTaskQueue:
    """Serialize broker transitions and retain records until explicit archival.

    Redis mode never falls back after connecting. Local fallback is ephemeral,
    thread-safe and selected only at construction outside production. Pending
    and leased payloads have no TTL. Completed identities and dead letters count
    toward max_records; capacity exhaustion rejects new identities without
    deleting recovery evidence. Redis deployment requires a dedicated namespace
    and persistent, non-evicting storage; server durability is an operator gate.
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        queue_name: str = "pipeline_tasks",
        allow_memory_fallback: bool | None = None,
        max_retries: int = 3,
        dlq_handler: DeadLetterQueue | None = None,
        *,
        max_records: int = 10000,
        max_payload_bytes: int = 65536,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not isinstance(queue_name, str) or not re.fullmatch(
            r"[A-Za-z0-9_.-]{1,128}", queue_name
        ):
            raise ValueError("A safe nonempty queue namespace is required")
        for value in (max_records, max_payload_bytes):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Queue limits must be positive integers")
        self.redis_url = redis_url
        self.queue_name = queue_name
        self.max_retries = _budget(max_retries)
        self.max_records = max_records
        self.max_payload_bytes = max_payload_bytes
        self.dlq_handler = dlq_handler
        self._clock = clock
        self._lock = threading.RLock()
        self._records: dict[str, dict[str, Any]] = {}
        self._in_memory_queue: list[str] = []
        self.redis_client: Any = None
        production = os.environ.get("PIPELINE_ENV", "").lower() == "production"
        self.allow_memory_fallback = (
            not production if allow_memory_fallback is None else allow_memory_fallback
        )
        if production and self.allow_memory_fallback:
            raise ValueError("Production cannot use memory fallback")
        try:
            import redis
            from redis.backoff import NoBackoff
            from redis.retry import Retry

            self.redis_client = redis.Redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=0.1,
                socket_timeout=2,
                retry=Retry(NoBackoff(), 0),
            )
            self.redis_client.ping()
        except Exception as exc:
            if not self.allow_memory_fallback:
                raise RuntimeError("Redis is required but unavailable") from exc
            logger.warning(
                "Redis unavailable; using explicit ephemeral memory fallback"
            )
            self.redis_client = None

    @property
    def _keys(self) -> list[str]:
        prefix = f"{self.queue_name}:v2"
        return [
            f"{prefix}:ready",
            f"{prefix}:records",
            f"{prefix}:inflight",
            self.queue_name,
            f"{self.queue_name}:inflight",
            f"{self.queue_name}:completed",
            f"{self.queue_name}:submissions",
        ]

    def _transition(self, operation: str, **args: Any) -> Any:
        if self.redis_client is not None:
            try:
                raw = self.redis_client.eval(
                    TRANSITION,
                    len(self._keys),
                    *self._keys,
                    operation,
                    json.dumps(args, allow_nan=False),
                )
                return json.loads(raw)
            except Exception as exc:
                raise BrokerOutcomeUnknown(operation) from exc
        with self._lock:
            result = self._memory_transition(operation, args)
            return json.loads(json.dumps(result))

    def _memory_transition(self, operation: str, args: dict[str, Any]) -> Any:
        now = self._clock()
        task_id = args.get("task_id")
        record = self._records.get(task_id)
        if operation == "submit":
            if record is not None:
                return "duplicate" if record["digest"] == args["digest"] else "conflict"
            if len(self._records) >= self.max_records:
                return "capacity"
            self._records[task_id] = {
                "digest": args["digest"],
                "task_json": args["task_json"],
                "retry_count": 0,
                "state": "pending",
                "updated_at": now,
            }
            self._in_memory_queue.append(task_id)
            return "submitted"
        if operation == "claim":
            if not self._in_memory_queue:
                return False
            task_id = self._in_memory_queue[0]
            record = self._records[task_id]
            if record["state"] != "pending":
                raise RuntimeError("Pending record is inconsistent")
            record["state"] = "leased"
            record["lease"] = dict(
                task_id=task_id,
                worker_id=args["worker_id"],
                lease_id=args["lease_id"],
                acquired_at=now,
                expires_at=now + args["duration"],
                retry_count=record["retry_count"],
            )
            record["updated_at"] = now
            self._in_memory_queue.pop(0)
            return record
        if operation in {"renew", "complete", "fail", "return_unstarted"}:
            if not record or record["state"] != "leased":
                return False
            lease = record["lease"]
            if (
                lease["lease_id"] != args["lease_id"]
                or lease["worker_id"] != args["worker_id"]
                or lease["expires_at"] <= now
            ):
                return False
            if operation == "return_unstarted":
                record.update(state="pending", updated_at=now)
                record.pop("lease")
                self._in_memory_queue.insert(0, task_id)
                return True
            if operation == "renew":
                lease["expires_at"] = now + args["duration"]
                record["updated_at"] = now
                return lease
            if operation == "complete":
                record.update(
                    state="completed",
                    completed_lease_id=lease["lease_id"],
                    updated_at=now,
                )
                record.pop("lease")
                record.pop("task_json")
                if "publication" in args:
                    record["publication"] = dict(args["publication"])
                return True
            return self._memory_retry(
                task_id, record, args["budget"], args["error"], now
            )
        if operation == "reap":
            now = args.get("now", now)
            expired = [
                (identifier, item)
                for identifier, item in self._records.items()
                if item["state"] == "leased" and item["lease"]["expires_at"] <= now
            ]
            return [
                self._memory_retry(
                    identifier, item, args["budget"], "Lease expired", now
                )
                for identifier, item in expired[: args["limit"]]
            ]
        if operation == "read":
            return record or False
        if operation == "size":
            return len(self._in_memory_queue)
        if operation == "clear":
            self._records.clear()
            self._in_memory_queue.clear()
            return True
        raise ValueError("Unknown queue operation")

    def _memory_retry(
        self, task_id: str, record: dict[str, Any], budget: int, error: str, now: float
    ) -> dict[str, Any]:
        record["retry_count"] += 1
        record.pop("lease")
        record["updated_at"] = now
        if record["retry_count"] > budget:
            record.update(state="dead_lettered", error=error)
            action = "dead_lettered"
        else:
            record["state"] = "pending"
            self._in_memory_queue.append(task_id)
            action = "requeued"
        return dict(
            task_id=task_id,
            action=action,
            retry_count=record["retry_count"],
            task_json=record["task_json"],
            error=error,
        )

    def push_task(self, task_data: dict[str, Any]) -> str:
        """Assign a UUID or replay an immutable supplied identity exactly once."""
        task_id = task_data.get("task_id") if "task_id" in task_data else uuid4().hex
        if not isinstance(task_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", task_id
        ):
            raise ValueError("task_id must be a nonempty safe identifier")
        payload = {**task_data, "task_id": task_id}
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        if len(encoded.encode("utf-8")) > self.max_payload_bytes:
            raise ValueError("Task payload exceeds the admission limit")
        try:
            result = self._transition(
                "submit",
                task_id=task_id,
                task_json=encoded,
                digest=hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
                max_records=self.max_records,
            )
        except RuntimeError as exc:
            if self.redis_client is not None:
                raise SubmissionOutcomeUnknown(task_id) from exc
            raise
        if result == "conflict":
            raise ValueError("task_id already belongs to a different payload")
        if result == "capacity":
            raise RuntimeError(
                "Queue record capacity reached; archive or reconcile retained records explicitly"
            )
        return task_id

    @staticmethod
    def _payload(record: dict[str, Any]) -> dict[str, Any]:
        payload = json.loads(record["task_json"])
        payload["retry_count"] = record["retry_count"]
        return payload

    def lease_task(
        self,
        worker_id: str,
        lease_duration_sec: float = 30.0,
        timeout_sec: float = 1,
        payload_ttl_sec: float | None = None,
    ) -> tuple[dict[str, Any], TaskLease] | None:
        """Atomically claim using broker time; payload_ttl_sec cannot expire live work."""
        if (
            not isinstance(worker_id, str)
            or not worker_id.strip()
            or len(worker_id) > 128
        ):
            raise ValueError("A bounded worker identity is required")
        _positive(lease_duration_sec, "Lease duration")
        if not math.isfinite(timeout_sec) or timeout_sec < 0:
            raise ValueError("Claim timeout must be finite and nonnegative")
        if payload_ttl_sec is not None:
            _positive(payload_ttl_sec, "Legacy payload TTL")
        deadline = time.monotonic() + timeout_sec
        while True:
            record = self._transition(
                "claim",
                worker_id=worker_id,
                lease_id=uuid4().hex,
                duration=lease_duration_sec,
            )
            if record:
                return self._payload(record), TaskLease(**record["lease"])
            if self.redis_client is None or time.monotonic() >= deadline:
                return None
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))

    def pop_task(self, timeout_sec: int = 1) -> dict[str, Any] | None:
        """Support destructive local consumers; durable Redis callers must lease."""
        if self.redis_client is not None:
            raise RuntimeError(
                "Redis consumers must use lease_task and explicit settlement"
            )
        leased = self.lease_task("local-pop", timeout_sec=timeout_sec)
        if leased is None:
            return None
        task, lease = leased
        if not self.complete_task(lease):
            raise RuntimeError("Local pop lost its lease")
        return task

    def get_record(self, task_id: str) -> dict[str, Any] | None:
        """Read a detached broker record for recovery without changing expiry."""
        return self._transition("read", task_id=task_id) or None

    def is_completed(self, task_id: str) -> bool:
        """Return whether the broker holds a terminal completion receipt."""
        record = self.get_record(task_id)
        return bool(record and record["state"] == "completed")

    def return_unstarted(self, lease: TaskLease) -> bool:
        """Return a still-owned claim before dispatch without consuming a retry."""
        return bool(
            self._transition(
                "return_unstarted",
                task_id=lease.task_id,
                worker_id=lease.worker_id,
                lease_id=lease.lease_id,
            )
        )

    def renew_lease(self, lease: TaskLease, lease_duration_sec: float = 30.0) -> bool:
        """Compare token, worker and expiry and update deadline in one transition."""
        result = self._transition(
            "renew",
            task_id=lease.task_id,
            worker_id=lease.worker_id,
            lease_id=lease.lease_id,
            duration=_positive(lease_duration_sec, "Lease duration"),
        )
        if not result:
            return False
        lease.expires_at = result["expires_at"]
        return True

    def complete_task(
        self, lease: TaskLease, publication: dict[str, Any] | None = None
    ) -> bool:
        """Commit a receipt and settle atomically; uncommitted objects stay private."""
        extra: dict[str, Any] = {}
        if publication is not None:
            if (
                set(publication) != {"path", "sha256", "size"}
                or publication["path"]
                != f".objects/{lease.task_id}/{lease.lease_id}/artifact.feedpak"
                or not isinstance(publication["sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", publication["sha256"])
                or not isinstance(publication["size"], int)
                or isinstance(publication["size"], bool)
                or publication["size"] < 1
            ):
                raise ValueError("Publication receipt must belong to the current lease")
            extra["publication"] = dict(publication)
        return bool(
            self._transition(
                "complete",
                task_id=lease.task_id,
                worker_id=lease.worker_id,
                lease_id=lease.lease_id,
                **extra,
            )
        )

    def get_publication(self, task_id: str) -> dict[str, Any] | None:
        """Return only the winning committed receipt; never expose pending objects."""
        record = self.get_record(task_id)
        return (
            record.get("publication")
            if record and record["state"] == "completed"
            else None
        )

    def _route_to_dlq(
        self, outcome: dict[str, Any], handler: DeadLetterQueue | None
    ) -> None:
        sink = handler or self.dlq_handler
        if outcome["action"] != "dead_lettered":
            return
        logger.error(
            "Task %s exhausted retries; durable broker record retained",
            outcome["task_id"],
        )
        if sink is None:
            return
        try:
            sink.quarantine_failed_job(
                file_path=f"redis-task-{outcome['task_id']}",
                error=outcome["error"],
                job_metadata={"source": "redis_queue", "task": self._payload(outcome)},
            )
        except Exception:
            logger.exception("DLQ export failed; broker record remains available")

    def fail_task(
        self,
        lease: TaskLease,
        error: Exception | str,
        max_retries: int | None = None,
        dlq_handler: DeadLetterQueue | None = None,
    ) -> str:
        """Atomically retry or retain a terminal dead letter before optional export."""
        result = self._transition(
            "fail",
            task_id=lease.task_id,
            worker_id=lease.worker_id,
            lease_id=lease.lease_id,
            error=str(error)[:4096],
            budget=_budget(self.max_retries if max_retries is None else max_retries),
        )
        if not result:
            return "lost"
        self._route_to_dlq(result, dlq_handler)
        return str(result["action"])

    def reap_stale_leases(
        self,
        max_retries: int | None = None,
        dlq_handler: DeadLetterQueue | None = None,
        now: float | None = None,
    ) -> list[ReapResult]:
        """Atomically recover a bounded batch; Redis expiry always uses broker time."""
        args: dict[str, Any] = {
            "budget": _budget(self.max_retries if max_retries is None else max_retries),
            "limit": 100,
        }
        if now is not None:
            if self.redis_client is not None:
                raise ValueError("Redis reaping must use broker time")
            if not math.isfinite(now):
                raise ValueError("Reaper time must be finite")
            args["now"] = now
        outcomes = self._transition("reap", **args)
        for outcome in outcomes:
            self._route_to_dlq(outcome, dlq_handler)
        return [
            ReapResult({key: item[key] for key in ("task_id", "action", "retry_count")})
            for item in outcomes
        ]

    def start_reaper_task(
        self,
        interval_sec: float = 15.0,
        *,
        max_retries: int | None = None,
        dlq_handler: DeadLetterQueue | None = None,
    ) -> asyncio.Task[None]:
        """Run recovery off the event loop and retain native call ownership on stop."""
        _positive(interval_sec, "Reaper interval")
        budget = _budget(self.max_retries if max_retries is None else max_retries)

        async def reap_loop() -> None:
            while True:
                await asyncio.sleep(interval_sec)
                try:
                    await run_owned_call(self.reap_stale_leases, budget, dlq_handler)
                except Exception:
                    logger.exception("Lease reaper failed; retrying next sweep")

        return asyncio.create_task(reap_loop())

    def qsize(self) -> int:
        """Return pending count without changing the selected broker."""
        return int(self._transition("size"))

    def clear(self) -> None:
        """Explicitly destroy this v2 namespace; never use on live production work."""
        self._transition("clear")
