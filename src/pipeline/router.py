from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from src.ml.crnn_transcriber import transcribe_guitar_logits
from src.models.checkpoints import (
    require_production_crnn_checkpoint as require_crnn_checkpoint,
)
from src.orchestration.gpu_queue import GPUWorker
from src.orchestration.native_work import await_completion, run_native_work
from src.pipeline.telemetry import telemetry
from src.pipeline.stem_cache import (
    capture_stems,
    file_digest,
    separator_identity,
    verified_stems,
)
from src.utils.logger import get_job_logger, setup_logger

logger = setup_logger("feedback.router")


async def route_audio(
    working_dir: str,
    audio_path: str | None = None,
    crnn_checkpoint_path: str | None = None,
    gpu_worker: GPUWorker | None = None,
    crnn_allow_random_init_for_testing: bool = False,
    progress_callback: Any = None,
    job_id: str | None = None,
    checkpoint_dir: str | None = None,
    resume_stems: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Route a local audio file through the entire ML pipeline.

    This function prepares or locates the audio within `working_dir`, runs the
    source separation worker, and passes the resulting stems to the CRNN transcriber
    and WhisperX lyric aligner.

    When `checkpoint_dir` is given, stems and small stage payloads are persisted
    there and each completed stage is recorded, so a later job can resume
    without redoing GPU work. Demucs resumes only when saved evidence matches
    the current input, separator identity and complete stem contents.
    """
    if not audio_path:
        raise ValueError("Must provide audio_path")

    resolved_crnn = require_crnn_checkpoint(
        crnn_checkpoint_path,
        allow_random_init_for_testing=crnn_allow_random_init_for_testing,
    )

    os.makedirs(working_dir, exist_ok=True)
    metadata = None

    with telemetry.measure_stage("prepare_audio"):
        output_wav_path = os.path.abspath(audio_path)

    from src.pipeline.stage_checkpoint import clear_from, read_stages

    cache_requested = checkpoint_dir is not None or resume_stems is not None
    cache_supported = gpu_worker is None or (
        type(gpu_worker) is GPUWorker and gpu_worker.uses_default_separator
    )
    identity = (
        await run_native_work(separator_identity)
        if cache_requested and cache_supported
        else None
    )
    input_digest = (
        await run_native_work(file_digest, output_wav_path) if cache_requested else ""
    )
    recorded = read_stages(checkpoint_dir) if checkpoint_dir else {}
    entry = recorded.get("demucs", {})
    meta = entry.get("meta", {}) if isinstance(entry, dict) else {}
    evidence = (
        meta.get("cache")
        if isinstance(meta, dict)
        and isinstance(entry, dict)
        and entry.get("status") == "done"
        else None
    )
    can_resume = resume_stems is not None and await run_native_work(
        verified_stems, resume_stems, evidence, input_digest, identity
    )
    if can_resume:
        after_identity = await run_native_work(separator_identity)
        after_input = await run_native_work(file_digest, output_wav_path)
        can_resume = identity == after_identity and input_digest == after_input
        identity, input_digest = after_identity, after_input
    if checkpoint_dir and not can_resume:
        clear_from(checkpoint_dir, "demucs")
    if can_resume and resume_stems is not None:
        stems = dict(resume_stems)
        if progress_callback:
            await progress_callback("demucs_skipped", {"stems": sorted(stems)})
    else:
        worker = gpu_worker or GPUWorker()
        worker_task: asyncio.Task[None] | None = None
        if gpu_worker is None:
            worker_task = asyncio.create_task(worker.process())

        try:
            if progress_callback:
                await progress_callback("demucs", {"file": output_wav_path})
            with telemetry.measure_stage("demucs_separation"):
                stems_future = await worker.enqueue(output_wav_path)
                stems = await await_completion(stems_future)
        finally:
            if worker_task is not None:
                worker.stop()
                await worker_task

    # Ensure stems were produced
    if "guitar" not in stems or "vocals" not in stems:
        raise RuntimeError("Demucs worker did not return required stems.")

    if checkpoint_dir:
        from src.pipeline.stage_checkpoint import persist_file, record_stage

        persisted = {}
        for name, path in stems.items():
            try:
                persisted[name] = persist_file(checkpoint_dir, path)
            except (OSError, FileNotFoundError):
                persisted[name] = path
        stems = persisted
        if can_resume and not await run_native_work(
            verified_stems, stems, evidence, input_digest, identity
        ):
            clear_from(checkpoint_dir, "demucs")
            raise RuntimeError("Cached stem contents changed while being persisted.")
        cache_meta: dict[str, Any] = {}
        if identity is not None:
            try:
                after_identity = await run_native_work(separator_identity)
                after_input = await run_native_work(file_digest, output_wav_path)
                if identity == after_identity and input_digest == after_input:
                    cache_meta["cache"] = await run_native_work(
                        capture_stems, stems, input_digest, identity
                    )
            except (OSError, ValueError, RuntimeError):
                logger.warning("Stem cache evidence could not be recorded.")
        if can_resume and cache_meta.get("cache") != evidence:
            clear_from(checkpoint_dir, "demucs")
            raise RuntimeError("Cached separation identity changed during resume.")
        record_stage(checkpoint_dir, "demucs", files=dict(stems), meta=cache_meta)

    from src.orchestration.vram_manager import get_vram_manager

    vram_manager = get_vram_manager()

    if Path(stems["guitar"]).is_file() and any(
        Path(stems.get(k, "")).is_file() for k in ("vocals", "other", "piano")
    ):
        from src.audio.multimodal_stem_fusion import (
            fuse_misrouted_guitar_stem_files,
        )

        fused_target = str(Path(working_dir) / "guitar_fused.wav")
        try:
            effective_guitar, fusion_audit = await run_native_work(
                fuse_misrouted_guitar_stem_files,
                stems,
                fused_target,
                False,
            )
            if fusion_audit.fusion_applied:
                stems["guitar"] = effective_guitar
        except (OSError, RuntimeError, ValueError):
            logger.warning("Non-vocal guitar stem fusion check skipped.")

    # 5. Transcribe Guitar Logits
    if progress_callback:
        await progress_callback("crnn", {"file": stems["guitar"]})
    with telemetry.measure_stage("crnn_transcription"):
        async with vram_manager.semaphore:
            guitar_logits = await run_native_work(
                transcribe_guitar_logits,
                stems["guitar"],
                None,
                resolved_crnn,
                crnn_allow_random_init_for_testing,
            )

    # 6. Transcribe Lyrics
    lyrics = []
    lyrics_error: str | None = None
    try:
        if progress_callback:
            await progress_callback("whisperx", {"file": stems.get("vocals", "")})
        with telemetry.measure_stage("whisperx_alignment"):
            async with vram_manager.semaphore:
                from src.ml.whisperx_runner import transcribe_lyrics

                lyrics = await run_native_work(transcribe_lyrics, stems["vocals"])
    except Exception as e:
        lyrics_error = f"{type(e).__name__}: {e}"
        get_job_logger(
            job_id or "unscoped",
            "whisperx_alignment",
            logger_name="feedback.router",
        ).error("Lyrics transcription failed: %s", e)
    if checkpoint_dir:
        import json as _json

        from src.pipeline.stage_checkpoint import record_stage as _record

        lyrics_path = Path(checkpoint_dir) / "lyrics.json"
        lyrics_path.parent.mkdir(parents=True, exist_ok=True)
        lyrics_path.write_text(_json.dumps({"lyrics": lyrics}), encoding="utf-8")
        lyrics_meta: dict[str, object] = {"count": len(lyrics)}
        if lyrics_error is not None:
            lyrics_meta["error"] = lyrics_error
        _record(
            checkpoint_dir,
            "whisperx",
            files={"lyrics": str(lyrics_path)},
            meta=lyrics_meta,
        )

    # 7. Transcribe Piano (if available)
    piano_notes: dict[str, Any] = {"version": 1, "notes": []}
    if "piano" in stems and Path(stems["piano"]).exists():
        try:
            if progress_callback:
                await progress_callback("basic_pitch", {"file": stems["piano"]})
            async with vram_manager.semaphore:
                from src.ml.basic_pitch_runner import extract_pitch

                piano_notes = await run_native_work(extract_pitch, stems["piano"])
            if checkpoint_dir:
                import json as _json

                from src.pipeline.stage_checkpoint import record_stage as _record_bp

                piano_path = Path(checkpoint_dir) / "piano_notes.json"
                piano_path.parent.mkdir(parents=True, exist_ok=True)
                piano_path.write_text(_json.dumps(piano_notes), encoding="utf-8")
                notes = (
                    piano_notes.get("notes", [])
                    if isinstance(piano_notes, dict)
                    else []
                )
                _record_bp(
                    checkpoint_dir,
                    "basic_pitch",
                    files={"piano_notes": str(piano_path)},
                    meta={"count": len(notes)},
                )
        except Exception as e:
            telemetry.record_error("basic_pitch", type(e).__name__)
            get_job_logger(
                job_id or "unscoped",
                "basic_pitch",
                logger_name="feedback.router",
            ).error("Piano transcription failed: %s", e)

    return {
        "guitar_logits": guitar_logits,
        "lyrics": lyrics,
        "piano_notes": piano_notes,
        "stems": stems,
        "metadata": metadata,
    }
