from __future__ import annotations

from collections.abc import Iterator
import contextlib
from time import perf_counter

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, REGISTRY


class TelemetryCollector:
    """Collect Prometheus metrics for pipeline and API activity."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        """Create an isolated collector or attach it to a supplied registry."""
        target_registry = registry or CollectorRegistry()
        self.jobs_submitted = Counter(
            "feedback_jobs_submitted_total",
            "Total jobs submitted",
            ["source_kind"],
            registry=target_registry,
        )
        self.jobs_finished = Counter(
            "feedback_jobs_finished_total",
            "Total jobs finished",
            ["status"],
            registry=target_registry,
        )
        self.active_jobs = Gauge(
            "feedback_active_jobs",
            "Current number of active processing jobs",
            registry=target_registry,
        )
        self.stage_duration = Histogram(
            "feedback_stage_duration_seconds",
            "Duration of processing stages in seconds",
            ["stage_name"],
            buckets=(0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0),
            registry=target_registry,
        )
        self.gpu_vram_peak_bytes = Gauge(
            "feedback_gpu_vram_peak_bytes",
            "Peak allocated CUDA VRAM in bytes",
            ["device_id"],
            registry=target_registry,
        )
        self.job_errors = Counter(
            "feedback_job_errors_total",
            "Total errors encountered",
            ["stage_name", "error_type"],
            registry=target_registry,
        )
        self.artifacts_generated = Counter(
            "feedback_artifacts_generated_total",
            "Total artifacts successfully created",
            ["format_version"],
            registry=target_registry,
        )

    def record_job_submitted(self, source_kind: str) -> None:
        """Record a newly accepted job by source kind."""
        self.jobs_submitted.labels(source_kind=source_kind).inc()

    def record_job_finished(self, status: str) -> None:
        """Record a terminal job outcome."""
        self.jobs_finished.labels(status=status.lower()).inc()

    def set_active_jobs(self, count: int) -> None:
        """Set the current number of active processing jobs."""
        self.active_jobs.set(max(count, 0))

    def record_error(self, stage_name: str, error_type: str) -> None:
        """Record an error attributed to a pipeline stage."""
        self.job_errors.labels(
            stage_name=stage_name,
            error_type=error_type,
        ).inc()

    def record_artifact(self, format_version: str = "2.0") -> None:
        """Record successful generation of a FeedPak artifact."""
        self.artifacts_generated.labels(format_version=format_version).inc()

    def record_gpu_vram(
        self,
        device_id: str = "cuda:0",
        bytes_allocated: int | None = None,
    ) -> None:
        """Record peak CUDA memory without requiring CUDA or PyTorch."""
        allocated = bytes_allocated
        if allocated is None:
            try:
                import torch

                allocated = (
                    int(torch.cuda.max_memory_allocated(device_id))
                    if torch.cuda.is_available()
                    else 0
                )
            except (ImportError, RuntimeError, TypeError, ValueError):
                allocated = 0
        self.gpu_vram_peak_bytes.labels(device_id=device_id).set(max(allocated, 0))

    @contextlib.contextmanager
    def measure_stage(self, stage_name: str) -> Iterator[None]:
        """Measure one stage and attribute escaping errors to that stage."""
        started_at = perf_counter()
        try:
            yield
        except BaseException as exc:
            self.record_error(stage_name, type(exc).__name__)
            raise
        finally:
            self.stage_duration.labels(stage_name=stage_name).observe(
                perf_counter() - started_at
            )


telemetry = TelemetryCollector(REGISTRY)

JOBS_SUBMITTED = telemetry.jobs_submitted
JOBS_FINISHED = telemetry.jobs_finished
ACTIVE_JOBS = telemetry.active_jobs
STAGE_DURATION = telemetry.stage_duration
GPU_VRAM_PEAK_BYTES = telemetry.gpu_vram_peak_bytes
JOB_ERRORS = telemetry.job_errors
ARTIFACTS_GENERATED = telemetry.artifacts_generated
