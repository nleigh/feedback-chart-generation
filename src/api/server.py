from __future__ import annotations

import asyncio
import hashlib
import ntpath
from src.orchestration.native_work import await_completion
from src.pipeline.job_store import JobReceiptError
import json
import os
import shutil
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from importlib.util import find_spec
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    UploadFile,
    WebSocket,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sse_starlette.sse import EventSourceResponse
from starlette.responses import Response

from src.api.auth import (
    ServicePolicyMiddleware,
    get_principal,
    load_security_policy,
    websocket_principal,
)
from src.api.body_limit import RequestBodyLimit
from src.api.readiness import specialist_resources_ready, storage_ready
from src.bridge import WebSocketBridge, attach_websocket_bridge, bridge_server
from src.models.chart import normalize_note_coordinates
from src.models.checkpoints import (
    require_production_crnn_checkpoint as require_crnn_checkpoint,
)
from src.models.chord_events import flatten_chord_notes
from src.models.job import JobState, JobStatus
from src.orchestration.owned_directory import cleanup_is_uncertain
from src.orchestration.windows_command import (
    CommandCleanupIncomplete,
    require_native_admission,
)
from src.pipeline.chart_options import ChartPreset, split_exporters
from src.pipeline.job_runner import JobRunner
from src.pipeline.job_store import JobStore
from src.pipeline.preset_loader import describe_presets, load_preset
from src.pipeline.qa_status import (
    KEYBOARD_LISTENING_FILENAME,
    RHYTHM_LISTENING_FILENAME,
    VOCAL_OCTAVE_LISTENING_FILENAME,
)
from src.pipeline.registry import default_registry
from src.pipeline.specialist_service import (
    process_specialist_source,
    summarize_model_run,
)
from src.pipeline.staging_cleaner import StagingCleaner
from src.pipeline.telemetry import telemetry
from src.security.safepath import safe_join
from src.studio.chart_studio import (
    StudioEditRequest,
    StudioExportRequest,
    StudioQARequest,
    apply_studio_edit,
    build_studio_qa_plan,
    default_studio_roots,
    discover_studio_charts,
    export_studio_feedpak,
    load_studio_chart,
    read_studio_stem_bytes,
    resolve_chart_path,
)
from src.utils.logger import get_job_logger, setup_logger

logger = setup_logger("feedback.server")


async def process_single_audio_file(*args: Any, **kwargs: Any) -> str:
    """Load the legacy processing runtime only when running a job."""
    from src.pipeline.orchestrator import process_single_audio_file as process

    return await process(*args, **kwargs)


async def replay_from_qa(*args: Any, **kwargs: Any) -> str:
    """Load the legacy processing runtime only when replaying a job."""
    from src.pipeline.orchestrator import replay_from_qa as replay

    return await replay(*args, **kwargs)


DATA_ROOT = Path(os.environ.get("PIPELINE_DATA_ROOT", "data")).resolve()
STAGING_ROOT = DATA_ROOT / "staging"
OUTPUT_ROOT = DATA_ROOT / "output"
JOB_ROOT = OUTPUT_ROOT / "jobs"
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "200")) * 1024 * 1024
MAX_REQUEST_BODY_BYTES = int(
    os.environ.get("MAX_REQUEST_BODY_BYTES", str(MAX_UPLOAD_BYTES + 1024 * 1024))
)
REQUEST_BODY_TIMEOUT_SEC = float(os.environ.get("REQUEST_BODY_TIMEOUT_SEC", "300"))
MAX_ACTIVE_JOBS = int(os.environ.get("MAX_ACTIVE_JOBS", "1"))
RATE_LIMIT_PER_MINUTE = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "10"))
MAX_JOB_EVENTS = int(os.environ.get("MAX_JOB_EVENTS", "100"))
CRNN_CHECKPOINT_PATH = os.environ.get("CRNN_CHECKPOINT_PATH")
STAGING_RETENTION_HOURS = float(os.environ.get("STAGING_RETENTION_HOURS", "24"))
HEARTBEAT_INTERVAL_SEC = float(os.environ.get("HEARTBEAT_INTERVAL_SEC", "10"))
QA_WINDOW_TIMEOUT_SEC = float(os.environ.get("QA_WINDOW_TIMEOUT_SEC", "120"))

STAGE_PROGRESS: dict[str, float] = {
    "queued": 0.0,
    "starting": 0.02,
    "upload": 0.03,
    "audio_start": 0.05,
    "extraction": 0.1,
    "separation": 0.15,
    "role_separation": 0.3,
    "transcription": 0.45,
    "refinement": 0.65,
    "demucs": 0.15,
    "crnn": 0.5,
    "whisperx": 0.62,
    "basic_pitch": 0.7,
    "qa_start": 0.75,
    "qa_window": 0.8,
    "packaging_start": 0.92,
    "replay_start": 0.75,
    "replay_complete": 1.0,
    "pipeline_complete": 1.0,
    "audio_complete": 1.0,
    "completed": 1.0,
}


def _resolve_crnn_checkpoint() -> str | None:
    """Resolve the default CRNN checkpoint from env or disk locations."""
    return require_crnn_checkpoint(CRNN_CHECKPOINT_PATH)


def _staging_protected(path: Path) -> bool:
    """Retain active and unresolved job inputs during age-based pruning."""
    try:
        state = job_store.get(path.name)
    except ValueError:
        return (job_store.root / f"{path.name}.json").exists()
    return path.name in pending_uploads or bool(
        state
        and (
            state.cleanup_required
            or state.status in {JobStatus.PENDING, JobStatus.PROCESSING}
        )
    )


job_store = JobStore(JOB_ROOT)
job_runner = JobRunner()
staging_cleaner = StagingCleaner(
    STAGING_ROOT,
    STAGING_RETENTION_HOURS,
    protected=_staging_protected,
)
cleaner_task: asyncio.Task[None] | None = None
subscribers: dict[str, set[asyncio.Queue[dict[str, object]]]] = defaultdict(set)
submission_times: dict[str, deque[float]] = defaultdict(deque)
job_events: dict[str, list[dict[str, Any]]] = defaultdict(list)
job_event_counters: dict[str, int] = defaultdict(int)
job_socket_hub = WebSocketBridge()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    """Create runtime directories and stop retained jobs on shutdown."""
    global cleaner_task
    load_security_policy()
    STAGING_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for state in job_store.list():
        if (
            state.workflow == "specialist"
            and state.status in {JobStatus.PENDING, JobStatus.PROCESSING}
            and not job_runner.active_count()
        ):
            state.status = JobStatus.FAILED
            state.stage = "interrupted"
            state.error = "Service restarted. Verify cleanup before retrying."
            state.cleanup_required = True
            job_store.save(state)
    staging_cleaner.prune()
    cleaner_task = asyncio.create_task(staging_cleaner.run(), name="staging-cleaner")
    try:
        yield
    finally:
        cleaner_task.cancel()
        await asyncio.gather(cleaner_task, return_exceptions=True)
        cleaner_task = None
        await job_runner.shutdown()
        await asyncio.gather(job_socket_hub.shutdown(), bridge_server.shutdown())


app = FastAPI(title="FeedBack Chart Generation GUI API", lifespan=lifespan)
app.add_middleware(
    RequestBodyLimit,
    max_bytes=MAX_REQUEST_BODY_BYTES,
    timeout_sec=REQUEST_BODY_TIMEOUT_SEC,
)
attach_websocket_bridge(app, lambda job_id, owner_id: _get_owned_job(job_id, owner_id))

allowed_origins = list(load_security_policy().origins)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)
app.add_middleware(ServicePolicyMiddleware)


def _get_owned_job(job_id: str, owner_id: str) -> JobState:
    try:
        state = job_store.get(job_id)
    except JobReceiptError:
        raise HTTPException(409, "Job receipt requires repair") from None
    except ValueError:
        raise HTTPException(422, "Invalid job ID") from None
    if state is None:
        raise HTTPException(status_code=404, detail="Unknown job ID")
    if state.owner_id != owner_id:
        raise HTTPException(status_code=403, detail="Job belongs to another owner")
    return state


pending_uploads: set[str] = set()


def _check_admission(owner_id: str) -> None:
    if _cleanup_hold():
        raise HTTPException(
            status_code=503, detail="Native cleanup requires operator review"
        )
    if job_runner.active_count() + len(pending_uploads) >= MAX_ACTIVE_JOBS:
        raise HTTPException(
            status_code=429, detail="Pipeline is at active-job capacity"
        )
    now = time.monotonic()
    recent = submission_times[owner_id]
    while recent and now - recent[0] >= 60.0:
        recent.popleft()
    if len(recent) >= RATE_LIMIT_PER_MINUTE:
        raise HTTPException(status_code=429, detail="Submission rate limit exceeded")
    recent.append(now)


def _cleanup_hold() -> bool:
    """Hold local admission across restart until persisted cleanup is reconciled."""
    try:
        require_native_admission()
    except CommandCleanupIncomplete:
        return True
    states = job_store.list()
    return bool(getattr(job_store, "unreadable", ())) or any(
        state.cleanup_required for state in states
    )


async def emit_progress(job_id: str, event_type: str, data: dict[str, object]) -> None:
    """Persist and broadcast one job-scoped progress event."""
    state = job_store.get(job_id)
    if state is not None:
        if state.cleanup_required:
            state.stage = "cleanup_required"
        elif event_type != "heartbeat":
            state.stage = event_type
        if "progress" in data:
            progress_value = data["progress"]
            if isinstance(progress_value, (int, float, str)):
                state.progress = max(0.0, min(1.0, float(progress_value)))
        elif event_type in STAGE_PROGRESS:
            state.progress = max(state.progress, STAGE_PROGRESS[event_type])
        job_store.save(state)

    job_event_counters[job_id] += 1
    event_id = str(job_event_counters[job_id])
    event_record: dict[str, Any] = {
        "id": event_id,
        "event": event_type,
        "data": json.dumps(data),
        "retry": 5000,
    }
    job_events[job_id].append(event_record)
    if len(job_events[job_id]) > MAX_JOB_EVENTS:
        job_events[job_id] = job_events[job_id][-MAX_JOB_EVENTS:]
    if len(job_events) > 1024:
        for old_id in list(job_events.keys()):
            if len(job_events) <= 1024:
                break
            if old_id != job_id and not job_runner.is_active(old_id):
                job_events.pop(old_id, None)
                job_event_counters.pop(old_id, None)

    payload: dict[str, object] = {
        "id": event_id,
        "type": event_type,
        "data": data,
        "retry": 5000,
    }
    if state is not None:
        await job_socket_hub.broadcast(payload, owner_id=state.owner_id, job_id=job_id)
        if state.status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}:
            await bridge_server.broadcast(
                payload, owner_id=state.owner_id, job_id=job_id
            )
    for queue in list(subscribers.get(job_id, ())):
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                continue
        try:
            queue.put_nowait(payload)
        except asyncio.QueueFull:
            continue


def _progress_callback(
    job_id: str,
) -> Callable[[str, dict[str, object]], Awaitable[None]]:
    async def callback(event_type: str, data: dict[str, object]) -> None:
        await emit_progress(job_id, event_type, data)

    return callback


async def _execute_job(
    job_id: str, source: str, source_kind: str, replay_from: str | None = None
) -> None:
    state = job_store.get(job_id)
    if state is None:
        return
    state.status = JobStatus.PROCESSING
    state.stage = "starting"
    job_store.save(state)
    tracker: dict[str, object] = {"stage": "starting", "progress": 0.0}
    original_callback = _progress_callback(job_id)

    async def callback(event_type: str, data: dict[str, object]) -> None:
        if event_type != "heartbeat":
            tracker["stage"] = event_type
        if "progress" in data:
            try:
                tracker["progress"] = max(0.0, min(1.0, float(data["progress"])))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                pass
        elif event_type in STAGE_PROGRESS:
            tracker["progress"] = max(
                float(tracker.get("progress", 0.0)), STAGE_PROGRESS[event_type]
            )
        await original_callback(event_type, data)

    job_logger = get_job_logger(job_id, "starting", logger_name="feedback.server")
    job_output = OUTPUT_ROOT / job_id
    job_output.mkdir(parents=True, exist_ok=True)
    job_logger.info("Job processing started")

    started_at = time.monotonic()

    async def _heartbeat_loop() -> None:
        while True:
            await asyncio.sleep(HEARTBEAT_INTERVAL_SEC)
            try:
                elapsed = time.monotonic() - started_at
                progress = float(tracker.get("progress", 0.0))
                eta: float | None = None
                if progress > 0.05:
                    eta = elapsed / progress - elapsed
                payload: dict[str, object] = {
                    "stage": str(tracker.get("stage", "starting")),
                    "progress": progress,
                    "elapsed_sec": round(elapsed, 1),
                    "eta_sec": round(eta, 1) if eta is not None else None,
                    "heartbeat_interval_sec": HEARTBEAT_INTERVAL_SEC,
                }
                get_job_logger(
                    job_id,
                    str(tracker.get("stage", "starting")),
                    logger_name="feedback.server",
                ).info(
                    "heartbeat stage=%s progress=%.2f elapsed=%.0fs eta=%s",
                    tracker.get("stage", "starting"),
                    progress,
                    elapsed,
                    f"{eta:.0f}s" if eta is not None else "unknown",
                )
                await original_callback("heartbeat", payload)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Heartbeat failed for job %s: %s", job_id, exc)

    heartbeat_task = asyncio.create_task(_heartbeat_loop(), name=f"heartbeat-{job_id}")
    cleanup_required = False
    try:
        if _cleanup_hold():
            raise CommandCleanupIncomplete("Native cleanup requires operator review")
        resolved_checkpoint = (
            _resolve_crnn_checkpoint() if state.workflow == "legacy" else None
        )
        if (
            state.workflow == "legacy"
            and resolved_checkpoint is None
            and replay_from is None
        ):
            raise ValueError(
                "A CRNN checkpoint is required; random production inference is disabled"
            )
        if state.workflow == "specialist":
            if replay_from is not None:
                raise ValueError(
                    "Specialist QA replay requires a specialist checkpoint"
                )
            result = await process_specialist_source(
                source,
                source_kind,
                job_output,
                qa_mode=state.qa_mode,
                melody_mode=state.melody_mode,
                compact_grips=state.compact_grips,
                preset=state.preset,
                separator=state.separator,
                stage1_backend=state.stage1_backend,
                corroborator=state.corroborator,
                exporters=state.exporters,
                progress_callback=callback,
            )
            artifact = result["feedpak"]
            state.qa_completion = result["qa_completion"]
            state.model_summary = summarize_model_run(result) or None
        elif replay_from is not None:
            artifact = await replay_from_qa(
                replay_from,
                str(job_output),
                crnn_checkpoint_path=resolved_checkpoint,
                progress_callback=callback,
                job_id=job_id,
            )
        elif source_kind == "audio":
            artifact = await process_single_audio_file(
                source,
                str(job_output),
                crnn_checkpoint_path=resolved_checkpoint,
                crnn_allow_random_init_for_testing=False,
                progress_callback=callback,
                job_id=job_id,
            )
        else:
            raise ValueError(f"Unsupported source kind: {source_kind}")

        state.status = JobStatus.COMPLETED
        state.stage = "completed"
        state.progress = 1.0
        state.artifact_path = artifact
        job_store.save(state)
        telemetry.record_job_finished("completed")
        get_job_logger(
            job_id,
            "completed",
            artifact,
            logger_name="feedback.server",
        ).info("Job processing completed")
        await emit_progress(
            job_id,
            "pipeline_complete",
            {
                "artifact": artifact,
                "workflow": state.workflow,
                "qa_completion": state.qa_completion,
            },
        )
    except asyncio.CancelledError:
        state.status = JobStatus.CANCELLED
        state.stage = "cancelled"
        job_store.save(state)
        telemetry.record_job_finished("cancelled")
        get_job_logger(
            job_id,
            "cancelled",
            logger_name="feedback.server",
        ).info("Job processing cancelled")
        await emit_progress(job_id, "pipeline_cancelled", {})
        raise
    except Exception as exc:
        if state.status == JobStatus.COMPLETED:
            logger.exception("Completed job notification failed")
            return
        cleanup_required = cleanup_is_uncertain(exc)
        state.cleanup_required = cleanup_required
        state.cleanup_notes = list(getattr(exc, "__notes__", []))
        telemetry.record_error(state.stage, type(exc).__name__)
        get_job_logger(
            job_id,
            state.stage,
            logger_name="feedback.server",
        ).exception("Job processing failed")
        if state.status != JobStatus.CANCELLED:
            state.status = JobStatus.FAILED
        state.stage = "cleanup_required" if cleanup_required else "failed"
        state.error = str(exc)
        job_store.save(state)
        telemetry.record_job_finished(
            "cancelled" if state.status == JobStatus.CANCELLED else "failed"
        )
        await emit_progress(job_id, "pipeline_error", {"error": str(exc)})
    finally:
        heartbeat_task.cancel()
        await asyncio.gather(heartbeat_task, return_exceptions=True)
        telemetry.set_active_jobs(max(job_runner.active_count() - 1, 0))
        staging_path = STAGING_ROOT / job_id
        if not cleanup_required and staging_path.exists():
            shutil.rmtree(staging_path)


async def _save_upload(file: UploadFile, destination: Path | None) -> str:
    digest = hashlib.sha256()
    written = 0
    handle = None
    try:
        try:
            if destination:
                destination.parent.mkdir(parents=True, exist_ok=True)
                handle = destination.open("wb")
            while chunk := await await_completion(
                asyncio.create_task(file.read(1024 * 1024))
            ):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413, detail="Upload exceeds size limit"
                    )
                digest.update(chunk)
                if handle:
                    handle.write(chunk)
        finally:
            try:
                if handle:
                    handle.close()
            finally:
                await await_completion(asyncio.create_task(file.close()))
    except (Exception, asyncio.CancelledError):
        if handle and destination:
            destination.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


@app.get("/api/pipeline/capabilities")
async def pipeline_capabilities(
    owner_id: str = Depends(get_principal),
) -> dict[str, object]:
    """Describe built-in chart presets, model choices and local readiness."""
    return {
        "presets": describe_presets(),
        "stages": default_registry().describe_capabilities(),
    }


def _identity(*values: object) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


@app.get("/api/submissions/{submission_id}")
async def reconnect_submission(
    submission_id: str, owner_id: str = Depends(get_principal)
) -> dict[str, str]:
    """Recover a previously accepted upload without submitting media again."""
    state = _get_owned_job(_identity(owner_id, submission_id)[:32], owner_id)
    return {"job_id": state.job_id, "status": state.status.value}


@app.post("/api/process", status_code=202)
async def process_file(
    file: UploadFile = File(...),
    owner_id: str = Depends(get_principal),
    qa_mode: Annotated[Literal["none", "local", "frontier", "both"], Form()] = "none",
    melody_mode: Annotated[
        Literal["adaptive", "instrument", "vocal", "spotlight"], Form()
    ] = "adaptive",
    compact_grips: Annotated[bool, Form()] = False,
    preset: Annotated[ChartPreset, Form()] = "default",
    separator: Annotated[str | None, Form()] = None,
    stage1_backend: Annotated[str | None, Form()] = None,
    corroborator: Annotated[str | None, Form()] = None,
    exporters: Annotated[str | None, Form()] = None,
    submission_id: Annotated[str | None, Form(pattern=r"^[0-9a-f]{32}$")] = None,
) -> dict[str, str]:
    """Create an isolated job for one audio upload."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")
    safe_name = ntpath.basename(file.filename).strip()
    if not safe_name or safe_name in {".", ".."}:
        raise HTTPException(400, "Invalid filename")
    suffix = Path(safe_name).suffix.lower()
    allowed = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}
    if suffix not in allowed:
        raise HTTPException(status_code=400, detail="Unsupported file type")
    formats = split_exporters(exporters) if exporters is not None else None
    try:
        recipe = load_preset(
            preset,
            separator=separator,
            stage1_backend=stage1_backend,
            corroborator=corroborator,
            exporters=formats,
            qa_mode=qa_mode,
        )
        if "feedpak" not in recipe.pipeline_config().exporters:
            raise ValueError("Upload jobs require the feedpak exporter")
        if recipe.stage1_backend == "muscriptor_lora" and corroborator not in {
            None,
            "off",
        }:
            raise ValueError("MuScriptor pitch supports preset corroboration or Off")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if find_spec("torch") is None:
        raise HTTPException(
            status_code=503,
            detail="Charting uploads needs the ML environment. Use Chart Studio to edit existing FeedPaks.",
        )
    job_id = (
        _identity(owner_id, submission_id)[:32] if submission_id else uuid.uuid4().hex
    )
    if job_id in pending_uploads:
        raise HTTPException(409, "Upload already in progress")
    try:
        previous = job_store.get(job_id) if submission_id else None
    except JobReceiptError:
        raise HTTPException(409, "Job receipt requires repair") from None
    if not previous:
        _check_admission(owner_id)
    destination = STAGING_ROOT / job_id / safe_name
    pending_uploads.add(job_id)
    try:
        content = await _save_upload(file, None if previous else destination)
    finally:
        pending_uploads.discard(job_id)
    request_digest = _identity(
        content,
        safe_name,
        qa_mode,
        melody_mode,
        compact_grips,
        preset,
        separator,
        stage1_backend,
        corroborator,
        formats,
    )
    if previous:
        if previous.owner_id != owner_id or previous.request_sha256 != request_digest:
            raise HTTPException(409, "Submission ID already has a different request")
        return {
            "status": previous.status.value,
            "job_id": job_id,
            "filename": safe_name,
        }
    source_kind = "audio"
    state = JobState(
        request_sha256=request_digest,
        job_id=job_id,
        owner_id=owner_id,
        source_name=safe_name,
        source_kind=source_kind,
        staged_path=str(destination),
        workflow="specialist",
        qa_mode=qa_mode,
        melody_mode=melody_mode,
        compact_grips=compact_grips,
        preset=preset,
        separator=separator,
        stage1_backend=stage1_backend,
        corroborator=corroborator,
        exporters=formats,
    )
    job_store.save(state)
    job_runner.submit(
        job_id, lambda: _execute_job(job_id, str(destination), source_kind)
    )
    telemetry.record_job_submitted(source_kind)
    telemetry.set_active_jobs(job_runner.active_count())
    get_job_logger(job_id, "queued", logger_name="feedback.server").info(
        "Job submitted"
    )
    return {"status": "started", "job_id": job_id, "filename": safe_name}


@app.get("/api/jobs/{job_id}")
async def get_job(
    job_id: str, owner_id: str = Depends(get_principal)
) -> dict[str, object]:
    """Return one owned job's durable state."""
    return _get_owned_job(job_id, owner_id).model_dump(mode="json")


@app.get("/api/jobs")
async def list_jobs(
    owner_id: str = Depends(get_principal), offset: int = 0, limit: int = 100
) -> list[dict[str, object]]:
    """Return durable jobs belonging to the current owner."""
    if offset < 0 or not 1 <= limit <= 500:
        raise HTTPException(status_code=422, detail="Invalid history page")
    return [
        state.model_dump(mode="json")
        for state in job_store.list()
        if state.owner_id == owner_id
    ][offset : offset + limit]


def _read_job_log_lines(
    log_file: Path, job_id: str, *, max_bytes: int = 4 * 1024 * 1024
) -> list[dict[str, Any]]:
    """Read bounded tail of structured log file for one job without blocking the loop."""
    matched: list[dict[str, Any]] = []
    if not log_file.is_file():
        return matched
    try:
        size = log_file.stat().st_size
        with log_file.open("rb") as fb:
            if size > max_bytes:
                fb.seek(size - max_bytes)
                fb.readline()
            raw = fb.read().decode("utf-8", errors="replace")
        for line in raw.splitlines():
            line_str = line.strip()
            if not line_str or job_id not in line_str:
                continue
            try:
                record = json.loads(line_str)
                if isinstance(record, dict) and record.get("job_id") == job_id:
                    matched.append(record)
                else:
                    matched.append(
                        {
                            "timestamp": datetime.now(UTC).isoformat(),
                            "level": "INFO",
                            "message": line_str,
                            "job_id": job_id,
                        }
                    )
            except json.JSONDecodeError:
                matched.append(
                    {
                        "timestamp": datetime.now(UTC).isoformat(),
                        "level": "INFO",
                        "message": line_str,
                        "job_id": job_id,
                    }
                )
    except Exception as err:
        logger.warning("Failed to read log file for job %s: %s", job_id, err)
    return matched


@app.get("/api/jobs/{job_id}/logs")
async def get_job_logs(
    job_id: str, owner_id: str = Depends(get_principal)
) -> dict[str, Any]:
    """Return structured logs and events recorded for one owned job."""
    _get_owned_job(job_id, owner_id)
    from src.utils.logger import LOG_FILE

    log_file = LOG_FILE
    matched_logs = await asyncio.to_thread(_read_job_log_lines, log_file, job_id)

    return {
        "job_id": job_id,
        "events": job_events.get(job_id, []),
        "logs": matched_logs,
    }


@app.get("/api/jobs/{job_id}/progress")
async def progress_stream(
    job_id: str,
    owner_id: str = Depends(get_principal),
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
) -> EventSourceResponse:
    """Stream progress events scoped to one owned job."""
    initial = _get_owned_job(job_id, owner_id)
    last_id = (
        int(last_event_id)
        if isinstance(last_event_id, str) and last_event_id.isdigit()
        else None
    )

    client_queue: asyncio.Queue[dict[str, object]] = asyncio.Queue(maxsize=100)
    subscribers[job_id].add(client_queue)

    async def event_generator() -> AsyncGenerator[dict[str, Any], None]:
        try:
            if last_id is not None:
                # Replay missed events from history buffer
                for ev in job_events[job_id]:
                    if int(ev["id"]) > last_id:
                        yield ev
            else:
                # Send initial snapshot
                yield {
                    "id": "0",
                    "event": "snapshot",
                    "data": initial.model_dump_json(),
                    "retry": 5000,
                }
            while True:
                event = await client_queue.get()
                yield {
                    "id": str(event.get("id", "0")),
                    "event": str(event["type"]),
                    "data": json.dumps(event["data"]),
                    "retry": 5000,
                }
        except asyncio.CancelledError:
            return
        finally:
            subscribers[job_id].discard(client_queue)
            if not subscribers[job_id]:
                subscribers.pop(job_id, None)

    return EventSourceResponse(event_generator(), ping=15)


@app.websocket("/ws/jobs/{job_id}")
async def job_progress_websocket(websocket: WebSocket, job_id: str) -> None:
    """Stream owner-scoped progress snapshots through WebSocket clients."""
    try:
        owner_id, protocol = websocket_principal(websocket)
        initial = _get_owned_job(job_id, owner_id)
    except (HTTPException, RuntimeError) as error:
        await websocket.close(
            code=4000 + (error.status_code if isinstance(error, HTTPException) else 503)
        )
        return
    await job_socket_hub.serve(
        websocket,
        owner_id=owner_id,
        job_id=job_id,
        protocol=protocol,
        initial={"type": "snapshot", "data": initial.model_dump(mode="json")},
        terminal=initial.status
        in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED},
    )


def _job_formats(job_id: str, artifact: Path) -> dict[str, Path]:
    root = (OUTPUT_ROOT / job_id).resolve()
    if artifact.parent != root:
        return {}
    candidates = {
        "gp5": artifact.with_suffix(".gp5"),
        "musicxml": root / "specialist" / "lead_tab.musicxml",
    }
    return {
        key: path
        for key, path in candidates.items()
        if path.is_file() and path.resolve() == path
    }


@app.get("/api/jobs/{job_id}/artifact")
async def download_artifact(
    job_id: str,
    owner_id: str = Depends(get_principal),
    file_format: Literal["feedpak", "gp5", "musicxml"] = "feedpak",
) -> FileResponse:
    """Download an available export belonging to this completed job."""
    state = _get_owned_job(job_id, owner_id)
    if state.status != JobStatus.COMPLETED or not state.artifact_path:
        raise HTTPException(status_code=409, detail="Job has no completed artifact")
    artifact = Path(state.artifact_path).resolve()
    try:
        artifact = Path(
            safe_join(str(OUTPUT_ROOT), str(artifact.relative_to(OUTPUT_ROOT)))
        )
    except ValueError:
        raise HTTPException(status_code=403, detail="Invalid artifact path") from None
    if artifact.suffix != ".feedpak":
        raise HTTPException(status_code=403, detail="Invalid artifact path")
    if not artifact.is_file():
        raise HTTPException(status_code=404, detail="Artifact file is missing")
    if file_format != "feedpak":
        extra = _job_formats(job_id, artifact).get(file_format)
        if extra is None:
            raise HTTPException(status_code=404, detail="Export unavailable")
        return FileResponse(
            extra,
            media_type="application/octet-stream",
            filename=f"{job_id}.{file_format}",
        )
    return FileResponse(
        artifact,
        media_type="application/zip",
        filename=f"{job_id}.feedpak",
    )


@app.get("/api/jobs/{job_id}/report")
async def job_report(
    job_id: str, owner_id: str = Depends(get_principal)
) -> dict[str, object]:
    """Return note counts and stats parsed from a completed FeedPak."""
    import zipfile

    state = _get_owned_job(job_id, owner_id)
    if state.status != JobStatus.COMPLETED or not state.artifact_path:
        raise HTTPException(status_code=409, detail="Job has no completed artifact")
    artifact = Path(state.artifact_path).resolve()
    try:
        artifact = Path(
            safe_join(str(OUTPUT_ROOT), str(artifact.relative_to(OUTPUT_ROOT)))
        )
    except ValueError:
        raise HTTPException(status_code=403, detail="Invalid artifact path") from None
    if not artifact.is_file():
        raise HTTPException(status_code=404, detail="Artifact file is missing")
    try:
        with zipfile.ZipFile(artifact) as zf:
            names = zf.namelist()
            guitar_notes: list[dict[str, object]] = []
            for entry in names:
                if entry in {"arrangements/lead.json", "arrangements/guitar.json"}:
                    guitar_notes = [
                        normalize_note_coordinates(note)
                        for note in flatten_chord_notes(json.loads(zf.read(entry)))
                    ]
                    break
            manifest = ""
            for entry in names:
                if entry.endswith("manifest.yaml"):
                    manifest = zf.read(entry).decode("utf-8", errors="replace")
                    break
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Report failed: {exc}") from exc
    times = [float(n.get("time", n.get("t", 0.0))) for n in guitar_notes]  # type: ignore[arg-type]
    durations = [float(n.get("sus", n.get("d", 0.0))) for n in guitar_notes]  # type: ignore[arg-type]
    strings: dict[int, int] = {}
    for note in guitar_notes:
        try:
            strings[int(note["string"])] += 1  # type: ignore[index]
        except KeyError:
            strings[int(note["string"])] = 1  # type: ignore[index]
        except (TypeError, ValueError, KeyError):
            continue
    duration = max((t + d for t, d in zip(times, durations)), default=0.0)
    from src.pipeline.stage_checkpoint import completed_stages

    return {
        "job_id": job_id,
        "workflow": state.workflow,
        "qa_mode": state.qa_mode,
        "melody_mode": state.melody_mode,
        "compact_grips": state.compact_grips,
        "qa_completion": state.qa_completion,
        "model_summary": state.model_summary,
        "rhythm_listening_available": _listening_file(state, RHYTHM_LISTENING_FILENAME)
        is not None,
        "keyboard_listening_available": _listening_file(
            state, KEYBOARD_LISTENING_FILENAME
        )
        is not None,
        "vocal_octave_listening_available": _vocal_octave_listening_file(state)
        is not None,
        "note_count": len(guitar_notes),
        "duration_sec": round(duration, 2),
        "notes_per_second": round(len(guitar_notes) / duration, 2) if duration else 0.0,
        "strings": {str(k): v for k, v in sorted(strings.items())},
        "artifact_bytes": artifact.stat().st_size,
        "additional_formats": list(_job_formats(job_id, artifact)),
        "entries": names,
        "manifest": manifest[:4000],
        "checkpoints": completed_stages(OUTPUT_ROOT / job_id),
    }


def _qa_directory(state: JobState) -> Path:
    relative = "specialist/visual_sheets" if state.workflow == "specialist" else "qa"
    return (OUTPUT_ROOT / state.job_id / relative).resolve()


def _listening_file(state: JobState, filename: str) -> Path | None:
    if (
        state.status != JobStatus.COMPLETED
        or state.workflow != "specialist"
        or state.qa_mode not in {"local", "frontier", "both"}
    ):
        return None
    try:
        root = Path(safe_join(str(OUTPUT_ROOT), state.job_id))
        path = Path(safe_join(str(root), f"specialist/{filename}"))
    except ValueError:
        return None
    return path if path.is_file() else None


@app.get("/api/jobs/{job_id}/rhythm-listening")
async def download_rhythm_listening(
    job_id: str, owner_id: str = Depends(get_principal)
) -> FileResponse:
    """Download the optional blind listening archive for an owned chart."""
    state = _get_owned_job(job_id, owner_id)
    path = _listening_file(state, RHYTHM_LISTENING_FILENAME)
    if path is None:
        raise HTTPException(
            status_code=404, detail="Rhythm listening packet is missing"
        )
    return FileResponse(
        path, media_type="application/zip", filename=RHYTHM_LISTENING_FILENAME
    )


@app.get("/api/jobs/{job_id}/keyboard-listening")
async def download_keyboard_listening(
    job_id: str, owner_id: str = Depends(get_principal)
) -> FileResponse:
    """Download the optional keyboard listening archive for an owned chart."""
    state = _get_owned_job(job_id, owner_id)
    path = _listening_file(state, KEYBOARD_LISTENING_FILENAME)
    if path is None:
        raise HTTPException(
            status_code=404, detail="Keyboard listening packet is missing"
        )
    return FileResponse(
        path, media_type="application/zip", filename=KEYBOARD_LISTENING_FILENAME
    )


def _vocal_octave_listening_file(state: JobState) -> Path | None:
    if (state.qa_completion or {}).get(
        "vocal_octave_listening_status"
    ) != "pending_review":
        return None
    return _listening_file(state, VOCAL_OCTAVE_LISTENING_FILENAME)


@app.get("/api/jobs/{job_id}/vocal-octave-listening")
async def download_vocal_octave_listening(
    job_id: str, owner_id: str = Depends(get_principal)
) -> FileResponse:
    """Download source-octave listening clips for an owned chart."""
    state = _get_owned_job(job_id, owner_id)
    path = _vocal_octave_listening_file(state)
    if path is None:
        raise HTTPException(
            status_code=404, detail="Vocal octave listening packet is missing"
        )
    return FileResponse(
        path, media_type="application/zip", filename=VOCAL_OCTAVE_LISTENING_FILENAME
    )


@app.get("/api/jobs/{job_id}/frontier-packet")
async def download_frontier_packet(
    job_id: str, owner_id: str = Depends(get_principal)
) -> FileResponse:
    """Return prepared review materials without marking frontier QA complete."""
    state = _get_owned_job(job_id, owner_id)
    if state.status != JobStatus.COMPLETED or state.qa_mode not in {"frontier", "both"}:
        raise HTTPException(status_code=409, detail="Job has no frontier review packet")
    path = Path(
        safe_join(str(OUTPUT_ROOT), f"{job_id}/specialist/frontier_qa_packet.json")
    )
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Frontier review packet is missing")
    return FileResponse(
        path, media_type="application/json", filename="frontier_qa_packet.json"
    )


@app.get("/api/jobs/{job_id}/qa-images")
async def list_qa_images(
    job_id: str, owner_id: str = Depends(get_principal)
) -> dict[str, object]:
    """List Gemma QA spectrogram previews saved for one owned job."""
    state = _get_owned_job(job_id, owner_id)
    qa_dir = _qa_directory(state)
    try:
        qa_dir = Path(safe_join(str(OUTPUT_ROOT), str(qa_dir.relative_to(OUTPUT_ROOT))))
    except ValueError:
        raise HTTPException(status_code=403, detail="Invalid QA path") from None
    images: list[str] = []
    if qa_dir.is_dir():
        images = sorted(p.name for p in qa_dir.glob("*.png"))
    return {"job_id": job_id, "images": images}


@app.get("/api/jobs/{job_id}/qa-images/{name}")
async def get_qa_image(
    job_id: str, name: str, owner_id: str = Depends(get_principal)
) -> FileResponse:
    """Return one Gemma QA spectrogram preview PNG."""
    state = _get_owned_job(job_id, owner_id)
    if "/" in name or "\\" in name or ".." in name or not name.endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid image name")
    qa_dir = _qa_directory(state)
    try:
        path = Path(
            safe_join(str(OUTPUT_ROOT), str((qa_dir / name).relative_to(OUTPUT_ROOT)))
        )
    except ValueError:
        raise HTTPException(status_code=403, detail="Invalid QA path") from None
    if not path.is_file():
        raise HTTPException(status_code=404, detail="QA image is missing")
    return FileResponse(path, media_type="image/png")


@app.get("/api/jobs/{job_id}/checkpoints")
async def job_checkpoints(
    job_id: str, owner_id: str = Depends(get_principal)
) -> dict[str, object]:
    """Return the completed pipeline stages recorded for one owned job."""
    from src.pipeline.stage_checkpoint import completed_stages, read_stages

    _get_owned_job(job_id, owner_id)
    job_output = OUTPUT_ROOT / job_id
    return {
        "job_id": job_id,
        "completed": completed_stages(job_output),
        "stages": read_stages(job_output),
        "replayable_from_qa": _replay_ready(job_output),
    }


def _replay_ready(job_output: Path) -> bool:
    """Check whether a job directory holds enough state to replay from QA."""
    from src.pipeline.stage_checkpoint import completed_stages

    if "demucs" not in completed_stages(job_output):
        return False
    if not (job_output / "guitar_notes_pre_qa.json").is_file():
        return False
    return (job_output / "replay_context.json").is_file()


@app.post("/api/jobs/{job_id}/replay", status_code=202)
async def replay_job(
    job_id: str, owner_id: str = Depends(get_principal)
) -> dict[str, str]:
    """Create a new job that replays a prior job from the QA stage."""
    from src.pipeline.stage_checkpoint import read_stages

    prior = _get_owned_job(job_id, owner_id)
    prior_output = OUTPUT_ROOT / job_id
    if prior.workflow == "specialist":
        raise HTTPException(
            status_code=409, detail="Specialist QA replay is not yet supported"
        )
    if not _replay_ready(prior_output):
        stages = read_stages(prior_output)
        raise HTTPException(
            status_code=409,
            detail=f"Job has no replayable QA checkpoint (stages: {sorted(stages)})",
        )
    _check_admission(owner_id)
    new_job_id = uuid.uuid4().hex
    state = JobState(
        job_id=new_job_id,
        owner_id=owner_id,
        source_name=f"{prior.source_name} (replay from QA)",
        source_kind=prior.source_kind,
    )
    job_store.save(state)
    job_runner.submit(
        new_job_id,
        lambda: _execute_job(
            new_job_id,
            str(prior_output),
            prior.source_kind,
            replay_from=str(prior_output),
        ),
    )
    telemetry.record_job_submitted(f"{prior.source_kind}_replay")
    telemetry.set_active_jobs(job_runner.active_count())
    get_job_logger(new_job_id, "queued", logger_name="feedback.server").info(
        "Replay job submitted from %s", job_id
    )
    return {"status": "started", "job_id": new_job_id, "replay_from": job_id}


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(
    job_id: str, owner_id: str = Depends(get_principal)
) -> dict[str, str]:
    """Cancel a queued or active owned job idempotently."""
    state = _get_owned_job(job_id, owner_id)
    if state.status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}:
        return {"job_id": job_id, "status": state.status.value}
    job_runner.cancel(job_id)
    telemetry.set_active_jobs(job_runner.active_count())
    state.status = JobStatus.CANCELLED
    state.stage = "cancelled"
    job_store.save(state)
    await emit_progress(job_id, "cancelled", {})
    return {"job_id": job_id, "status": JobStatus.CANCELLED.value}


@app.get("/health")
@app.get("/healthz")
async def healthz() -> dict[str, str]:
    """Return process liveness."""
    return {"status": "ok"}


@app.get("/readyz")
async def readyz(response: Response) -> dict[str, object]:
    """Report local admission readiness separately from process liveness."""
    policy = load_security_policy()
    try:
        checkpoint_ready = bool(
            await asyncio.to_thread(
                require_crnn_checkpoint, CRNN_CHECKPOINT_PATH, require_qualified=True
            )
        )
    except (ValueError, OSError):
        checkpoint_ready = False
    specialist_ready = await asyncio.to_thread(specialist_resources_ready)
    storage_roots = {
        "staging": STAGING_ROOT,
        "output": OUTPUT_ROOT,
        "jobs": job_store.root,
    }
    storage_results = await asyncio.gather(
        *(asyncio.to_thread(storage_ready, root) for root in storage_roots.values())
    )
    storage = dict(zip(storage_roots, storage_results, strict=True))
    active_jobs = job_runner.active_count() + len(pending_uploads)
    runtime_ready = (
        cleaner_task is not None
        and not cleaner_task.done()
        and cleaner_task.cancelling() == 0
    )
    cleanup_hold = _cleanup_hold()
    capacity_ready = not cleanup_hold and 0 <= active_jobs < MAX_ACTIVE_JOBS
    ready = (
        specialist_ready and runtime_ready and capacity_ready and all(storage.values())
    )
    response.status_code = 200 if ready else 503
    return {
        "status": "ready" if ready else "degraded",
        "checkpoint_ready": checkpoint_ready,
        "editor_ready": runtime_ready and storage["output"],
        "execution_mode": "local_single_process",
        "workflow": "specialist",
        "specialist_resources_ready": specialist_ready,
        "runtime_ready": runtime_ready,
        "capacity_ready": capacity_ready,
        "cleanup_required": cleanup_hold,
        "storage_ready": storage,
        "readiness_scope": "local specialist assets and admission; not end-to-end execution or QA completion; checkpoint_ready describes legacy CRNN only",
        "service_mode": policy.mode,
        "authentication_required": policy.required or bool(policy.tokens),
        "active_jobs": active_jobs,
        "max_active_jobs": MAX_ACTIVE_JOBS,
    }


@app.get("/metrics", include_in_schema=False)
async def metrics(owner_id: str = Depends(get_principal)) -> Response:
    """Expose Prometheus metrics for operational monitoring."""
    telemetry.set_active_jobs(job_runner.active_count())
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def _studio_roots() -> list[Path]:
    return default_studio_roots(OUTPUT_ROOT)


def _is_multi_tenant_studio() -> bool:
    policy = load_security_policy()
    return policy.mode == "remote" or len(policy.tokens) > 1


def _studio_roots_for_owner(owner_id: str) -> list[Path]:
    if not _is_multi_tenant_studio():
        return _studio_roots()
    roots: list[Path] = []
    seen: set[Path] = set()
    for state in job_store.list():
        if state.owner_id != owner_id or not state.artifact_path:
            continue
        parent = Path(state.artifact_path).resolve().parent
        if parent.is_dir() and parent not in seen:
            seen.add(parent)
            roots.append(parent)
    return roots


@app.get("/api/studio/charts")
async def studio_list_charts(
    owner_id: str = Depends(get_principal),
) -> dict[str, object]:
    """List editable .feedpak charts discovered in output and FeedBack library folders."""
    charts = await asyncio.to_thread(
        discover_studio_charts, _studio_roots_for_owner(owner_id)
    )
    return {"charts": charts}


@app.get("/api/studio/charts/{chart_id}")
async def studio_get_chart(
    chart_id: str,
    arrangement_id: str | None = None,
    owner_id: str = Depends(get_principal),
) -> dict[str, object]:
    """Load one .feedpak chart with notes, beats, anchors, tuning, and available stems."""
    try:
        return await asyncio.to_thread(
            load_studio_chart,
            chart_id,
            _studio_roots_for_owner(owner_id),
            arrangement_id=arrangement_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None


@app.get("/api/studio/charts/{chart_id}/stems/{stem_id}")
async def studio_get_stem(
    chart_id: str,
    stem_id: str,
    owner_id: str = Depends(get_principal),
) -> Response:
    """Stream an embedded OGG/WAV stem from a loaded .feedpak for in-browser playback."""
    try:
        blob, media_type = await asyncio.to_thread(
            read_studio_stem_bytes,
            chart_id,
            stem_id,
            _studio_roots_for_owner(owner_id),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    return Response(content=blob, media_type=media_type)


@app.post("/api/studio/charts/{chart_id}/edit")
async def studio_edit_chart(
    chart_id: str,
    payload: StudioEditRequest,
    owner_id: str = Depends(get_principal),
) -> dict[str, object]:
    """Apply a collaborative musician edit (remove, octave, pitch-locked fret, propagate)."""
    try:
        await asyncio.to_thread(
            resolve_chart_path, chart_id, _studio_roots_for_owner(owner_id)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    return await asyncio.to_thread(apply_studio_edit, payload)


@app.post("/api/studio/charts/{chart_id}/qa-plan")
async def studio_qa_plan(
    chart_id: str,
    payload: StudioQARequest,
    owner_id: str = Depends(get_principal),
) -> dict[str, object]:
    """Audit loaded studio notes and return a Stage 8-9 Local/Frontier/Both QA plan."""
    try:
        await asyncio.to_thread(
            resolve_chart_path, chart_id, _studio_roots_for_owner(owner_id)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    return await asyncio.to_thread(build_studio_qa_plan, payload)


@app.post("/api/studio/charts/{chart_id}/export")
async def studio_export_chart(
    chart_id: str,
    payload: StudioExportRequest,
    owner_id: str = Depends(get_principal),
) -> dict[str, object]:
    """Validate and export an edited studio chart as a .feedpak with optional FeedBack sync."""
    export_kwargs: dict[str, Any] = {}
    roots = _studio_roots_for_owner(owner_id)
    try:
        if _is_multi_tenant_studio():
            source = await asyncio.to_thread(resolve_chart_path, chart_id, roots)
            export_kwargs["feedback_library_dir"] = None
            export_kwargs["export_dir"] = (
                source.parent / "studio"
                if source.parent.name != "studio"
                else source.parent
            )
        return await asyncio.to_thread(
            export_studio_feedpak,
            chart_id,
            payload,
            roots,
            **export_kwargs,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None


@app.get("/api/studio/charts/{chart_id}/download")
async def studio_download_chart(
    chart_id: str,
    owner_id: str = Depends(get_principal),
) -> FileResponse:
    """Download an exported .feedpak archive directly from the Collaborative Chart Studio."""
    try:
        pak = await asyncio.to_thread(
            resolve_chart_path, chart_id, _studio_roots_for_owner(owner_id)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    return FileResponse(
        pak,
        media_type="application/octet-stream",
        filename=pak.name,
    )


_PROJECT_GUI_DIST = Path(__file__).resolve().parents[2] / "gui" / "dist"
gui_dist_path = _PROJECT_GUI_DIST if _PROJECT_GUI_DIST.is_dir() else Path("gui/dist")
if (gui_dist_path / "index.html").is_file():
    app.mount("/", StaticFiles(directory=str(gui_dist_path), html=True), name="gui")
