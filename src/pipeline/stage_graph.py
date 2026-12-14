"""Typed pipeline stage graph and execution coordinator."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import logging
from typing import Any, Callable, Coroutine

logger = logging.getLogger(__name__)


class PipelineStage(str, Enum):
    """Enumeration of canonical pipeline stages."""

    QUEUED = "queued"
    UNPACK = "unpack"
    STEM_SEPARATION = "stem_separation"
    TRANSCRIPTION = "transcription"
    ALIGNMENT = "alignment"
    PACKAGING = "packaging"
    QA = "qa"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class StageContext:
    """State and artifacts accumulated across pipeline execution."""

    job_id: str
    source_kind: str  # audio
    source_path: str
    working_dir: str
    output_dir: str
    metadata: dict[str, Any] = field(default_factory=dict)
    stem_paths: dict[str, str] = field(default_factory=dict)
    logits_path: str | None = None
    feedpak_path: str | None = None
    cancelled: bool = False
    error: str | None = None


StageHandler = Callable[[StageContext], Coroutine[Any, Any, None]]


class PipelineExecutionGraph:
    """Directed execution graph coordinating sequential pipeline stages."""

    def __init__(self, context: StageContext) -> None:
        self.context = context
        self.stages: list[tuple[PipelineStage, StageHandler]] = []

    def add_stage(
        self, stage: PipelineStage, handler: StageHandler
    ) -> PipelineExecutionGraph:
        """Register a stage and its async handler function."""
        self.stages.append((stage, handler))
        return self

    async def execute(
        self,
        progress_callback: Callable[[PipelineStage, float], Coroutine[Any, Any, None]]
        | None = None,
    ) -> StageContext:
        """Execute all registered stages sequentially with cooperative cancellation checks."""
        total_stages = max(len(self.stages), 1)

        for idx, (stage_name, handler) in enumerate(self.stages):
            if self.context.cancelled:
                logger.info(f"Pipeline execution cancelled prior to {stage_name}")
                self.context.error = "Operation cancelled by user"
                break

            progress_frac = idx / total_stages
            if progress_callback:
                await progress_callback(stage_name, progress_frac)

            logger.info(f"Starting stage {stage_name} for job {self.context.job_id}")
            try:
                await handler(self.context)
            except asyncio.CancelledError:
                self.context.cancelled = True
                self.context.error = "Operation cancelled by user"
                logger.info(f"Stage {stage_name} cancelled")
                raise
            except Exception as exc:
                logger.error(f"Stage {stage_name} failed: {exc}")
                self.context.error = str(exc)
                break

        if self.context.cancelled:
            final_stage = PipelineStage.CANCELLED
        elif self.context.error:
            final_stage = PipelineStage.FAILED
        else:
            final_stage = PipelineStage.COMPLETED

        if progress_callback:
            await progress_callback(
                final_stage, 1.0 if final_stage == PipelineStage.COMPLETED else 0.0
            )

        return self.context
