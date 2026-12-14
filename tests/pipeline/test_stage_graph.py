"""Tests for typed pipeline stage graph execution and cancellation."""

from __future__ import annotations

import pytest

from src.pipeline.stage_graph import (
    PipelineExecutionGraph,
    PipelineStage,
    StageContext,
)


class TestStageGraph:
    """Validate stage graph execution order, error trapping, and cooperative cancellation."""

    @pytest.mark.asyncio
    async def test_sequential_execution_accumulates_context(self) -> None:
        context = StageContext(
            job_id="job_001",
            source_kind="audio",
            source_path="/dummy/test.wav",
            working_dir="/tmp/work",
            output_dir="/tmp/out",
        )

        async def stage1(ctx: StageContext) -> None:
            ctx.metadata["title"] = "Test Song"

        async def stage2(ctx: StageContext) -> None:
            ctx.stem_paths["guitar"] = "/tmp/guitar.wav"

        graph = PipelineExecutionGraph(context)
        graph.add_stage(PipelineStage.UNPACK, stage1)
        graph.add_stage(PipelineStage.STEM_SEPARATION, stage2)

        progress_events = []

        async def on_progress(stage: PipelineStage, progress: float) -> None:
            progress_events.append((stage, progress))

        res = await graph.execute(progress_callback=on_progress)
        assert res.error is None
        assert res.metadata["title"] == "Test Song"
        assert res.stem_paths["guitar"] == "/tmp/guitar.wav"
        assert (PipelineStage.COMPLETED, 1.0) in progress_events

    @pytest.mark.asyncio
    async def test_cancellation_aborts_subsequent_stages(self) -> None:
        context = StageContext(
            job_id="job_002",
            source_kind="audio",
            source_path="/dummy/test.wav",
            working_dir="/tmp/work",
            output_dir="/tmp/out",
        )

        async def stage1(ctx: StageContext) -> None:
            ctx.cancelled = True

        async def stage2(ctx: StageContext) -> None:
            ctx.metadata["unreached"] = True

        graph = PipelineExecutionGraph(context)
        graph.add_stage(PipelineStage.UNPACK, stage1)
        graph.add_stage(PipelineStage.STEM_SEPARATION, stage2)

        res = await graph.execute()
        assert res.cancelled is True
        assert "unreached" not in res.metadata

    @pytest.mark.asyncio
    async def test_error_trapping_stops_pipeline(self) -> None:
        context = StageContext(
            job_id="job_003",
            source_kind="audio",
            source_path="/dummy/song.wav",
            working_dir="/tmp/work",
            output_dir="/tmp/out",
        )

        async def faulty_stage(ctx: StageContext) -> None:
            raise RuntimeError("Audio stem corrupted")

        async def subsequent_stage(ctx: StageContext) -> None:
            ctx.metadata["unreached"] = True

        graph = PipelineExecutionGraph(context)
        graph.add_stage(PipelineStage.STEM_SEPARATION, faulty_stage)
        graph.add_stage(PipelineStage.PACKAGING, subsequent_stage)

        res = await graph.execute()
        assert res.error == "Audio stem corrupted"
        assert "unreached" not in res.metadata
