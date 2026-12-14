from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
from typing import Any

from src.orchestration.redis_queue import TaskLease


class PublicationStore:
    """Prepare private attempt objects; only a broker receipt makes one visible."""

    def __init__(self, root: str | Path, max_bytes: int = 1024**3) -> None:
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes < 1
        ):
            raise ValueError("Artifact byte limit must be a positive integer")
        self.root = Path(root).resolve()
        self.max_bytes = max_bytes

    def attempt_directory(self, lease: TaskLease) -> Path:
        """Return the private working directory for one validated lease identity."""
        if not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", lease.task_id
        ) or not re.fullmatch(r"[0-9a-f]{32}", lease.lease_id):
            raise ValueError("Invalid publication identity")
        directory = self.root / ".attempts" / lease.task_id / lease.lease_id
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        if directory.resolve() != directory:
            raise ValueError("Attempt directory cannot traverse filesystem links")
        return directory

    def prepare(self, lease: TaskLease, artifact: str | Path) -> dict[str, Any]:
        """Copy and fsync a bounded private object before requesting broker commit."""
        attempt = self.attempt_directory(lease)
        source = Path(artifact).resolve(strict=True)
        if not source.is_relative_to(attempt) or source.suffix != ".feedpak":
            raise ValueError("Artifact must be a FeedPak inside the owned attempt")
        relative = f".objects/{lease.task_id}/{lease.lease_id}/artifact.feedpak"
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if target.parent.resolve() != target.parent:
            raise ValueError("Object directory cannot traverse filesystem links")
        digest = hashlib.sha256()
        size = 0
        with source.open("rb") as incoming, target.open("xb") as outgoing:
            while chunk := incoming.read(1024 * 1024):
                size += len(chunk)
                if size > self.max_bytes:
                    raise ValueError("Artifact exceeds the publication byte limit")
                digest.update(chunk)
                outgoing.write(chunk)
            outgoing.flush()
            os.fsync(outgoing.fileno())
        if size == 0:
            raise ValueError("An empty artifact cannot be published")
        return {"path": relative, "sha256": digest.hexdigest(), "size": size}

    def verify(self, receipt: dict[str, Any]) -> Path:
        """Resolve a committed receipt and reject absent or changed object bytes."""
        relative = receipt.get("path", "")
        if not isinstance(relative, str) or not re.fullmatch(
            r"\.objects/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}/[0-9a-f]{32}/artifact\.feedpak",
            relative,
        ):
            raise ValueError("Invalid publication path")
        path = self.root / relative
        if path.resolve() != path or not path.is_file():
            raise ValueError("Publication object is missing or linked")
        if (
            path.stat().st_size != receipt.get("size")
            or path.stat().st_size > self.max_bytes
        ):
            raise ValueError("Publication object size changed")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != receipt.get("sha256"):
            raise ValueError("Publication object digest changed")
        return path
