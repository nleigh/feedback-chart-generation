from __future__ import annotations

import json
import logging
import sys
from unittest.mock import patch

from prometheus_client import CollectorRegistry, generate_latest
import pytest

from src.api import server
from src.pipeline.telemetry import TelemetryCollector
from src.utils.logger import JSONFormatter, get_job_logger


def _sample_value(
    collector: object,
    sample_name: str,
    labels: dict[str, str] | None = None,
) -> float:
    expected_labels = labels or {}
    for metric in collector.collect():
        for sample in metric.samples:
            if sample.name == sample_name and sample.labels == expected_labels:
                return float(sample.value)
    raise AssertionError(f"Missing metric sample {sample_name} {expected_labels}")


class TestTelemetryCollector:
    """Test the isolated Prometheus telemetry collector."""

    def test_record_job_lifecycle(self) -> None:
        """Record submitted, active, and terminal job values."""
        collector = TelemetryCollector(CollectorRegistry())

        collector.record_job_submitted("audio")
        collector.set_active_jobs(2)
        collector.record_job_finished("COMPLETED")

        assert _sample_value(
            collector.jobs_submitted,
            "feedback_jobs_submitted_total",
            {"source_kind": "audio"},
        ) == pytest.approx(1.0)
        assert _sample_value(
            collector.jobs_finished,
            "feedback_jobs_finished_total",
            {"status": "completed"},
        ) == pytest.approx(1.0)
        assert _sample_value(
            collector.active_jobs,
            "feedback_active_jobs",
        ) == pytest.approx(2.0)

    def test_measure_stage_duration_and_error(self) -> None:
        """Measure stage latency and label an escaping exception."""
        collector = TelemetryCollector(CollectorRegistry())

        with patch(
            "src.pipeline.telemetry.perf_counter",
            side_effect=(10.0, 10.25, 20.0, 20.5),
        ):
            with collector.measure_stage("crnn_transcription"):
                pass
            with pytest.raises(RuntimeError, match="failed"):
                with collector.measure_stage("demucs_separation"):
                    raise RuntimeError("failed")

        assert _sample_value(
            collector.stage_duration,
            "feedback_stage_duration_seconds_count",
            {"stage_name": "crnn_transcription"},
        ) == pytest.approx(1.0)
        assert _sample_value(
            collector.stage_duration,
            "feedback_stage_duration_seconds_sum",
            {"stage_name": "crnn_transcription"},
        ) == pytest.approx(0.25)
        assert _sample_value(
            collector.job_errors,
            "feedback_job_errors_total",
            {"stage_name": "demucs_separation", "error_type": "RuntimeError"},
        ) == pytest.approx(1.0)

    def test_artifact_and_gpu_metrics_are_cpu_safe(self) -> None:
        """Record artifacts and a zero CUDA value when PyTorch is unavailable."""
        registry = CollectorRegistry()
        collector = TelemetryCollector(registry)

        collector.record_artifact()
        with patch.dict(sys.modules, {"torch": None}):
            collector.record_gpu_vram()

        output = generate_latest(registry).decode("utf-8")
        assert 'feedback_artifacts_generated_total{format_version="2.0"} 1.0' in output
        assert 'feedback_gpu_vram_peak_bytes{device_id="cuda:0"} 0.0' in output


class TestStructuredLogging:
    """Test JSON formatting and correlation fields."""

    def test_json_formatter_structure(self) -> None:
        """Produce valid single-line JSON with all required keys."""
        record = logging.LogRecord(
            name="feedback.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="artifact ready",
            args=(),
            exc_info=None,
        )
        record.job_id = "test123"
        record.artifact_id = "artifact.feedpak"
        record.stage = "feedpak_assembly"

        rendered = JSONFormatter().format(record)
        payload = json.loads(rendered)

        assert "\n" not in rendered
        assert set(payload) == {
            "timestamp",
            "level",
            "logger",
            "message",
            "job_id",
            "artifact_id",
            "stage",
            "traceback",
        }
        assert payload["job_id"] == "test123"
        assert payload["artifact_id"] == "artifact.feedpak"
        assert payload["stage"] == "feedpak_assembly"

    def test_get_job_logger_injects_context(self) -> None:
        """Bind job and stage values through the public adapter helper."""
        adapter = get_job_logger(
            "job-123",
            "crnn_transcription",
            "chart.feedpak",
            logger_name="feedback.test.correlation",
        )

        assert adapter.extra == {
            "job_id": "job-123",
            "artifact_id": "chart.feedpak",
            "stage": "crnn_transcription",
        }

    @pytest.mark.asyncio
    async def test_metrics_endpoint_exposes_stage_durations(self) -> None:
        """Expose recorded stage histograms through the API endpoint."""
        response = await server.metrics()

        assert response.media_type.startswith("text/plain; version=")
        assert response.media_type.endswith("; charset=utf-8")
        assert b"feedback_stage_duration_seconds" in response.body
