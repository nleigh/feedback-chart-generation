from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.pipeline.chart_options import ChartPreset


class JobStatus(StrEnum):
    """Durable pipeline job states."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class JobState(BaseModel):
    """Durable state for one isolated pipeline request."""

    job_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    owner_id: str
    request_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    attempt_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    cancellation_pending: bool = False
    artifact_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    export_sha256: dict[str, str] = Field(default_factory=dict)
    interchange_sha256: dict[str, str] = Field(default_factory=dict)
    status: JobStatus = JobStatus.PENDING
    source_name: str
    source_kind: str
    workflow: Literal["legacy", "specialist"] = "legacy"
    qa_mode: Literal["none", "local", "frontier", "both"] = "none"
    melody_mode: Literal["adaptive", "instrument", "vocal", "spotlight"] = "instrument"
    compact_grips: bool = False
    preset: ChartPreset = "default"
    separator: str | None = None
    stage1_backend: str | None = None
    corroborator: str | None = None
    exporters: tuple[str, ...] | None = None
    qa_completion: dict[str, Any] | None = None
    model_summary: dict[str, str] | None = None
    staged_path: str | None = None
    artifact_path: str | None = None
    stage: str = "queued"
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    error: str | None = None
    cleanup_required: bool = False
    cleanup_notes: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
