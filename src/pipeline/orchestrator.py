from __future__ import annotations

import asyncio
import hashlib
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Callable, Awaitable, Any


from src.agents.multimodal_qa import perform_qa_pass
from src.formatting.chart_serializer import (
    serialize_arrangement,
    serialize_lyrics,
    serialize_notation,
)
from src.formatting.manifest_builder import build_manifest
from src.ml.crnn_postprocessor import extract_notes_from_logits
from src.orchestration.gpu_queue import GPUWorker
from src.orchestration.owned_directory import owned_directory
from src.packaging.zipper import create_feedpak
from src.pipeline.checkpoint import (
    append_processed_hash,
    read_processed_hashes,
)
from src.pipeline.crawler import find_audio_files
from src.pipeline.router import route_audio
from src.pipeline.replay_lineage import (
    AUXILIARY_SNAPSHOTS,
    capture_lineage,
    validate_lineage,
    load_auxiliary_notes,
)
from src.pipeline.telemetry import telemetry
from src.utils.logger import get_job_logger, setup_logger

logger = setup_logger("feedback.orchestrator")


def _decoder_policy() -> dict[str, Any]:
    """Use the exact decoder parameters bound by artifact admission."""
    from src.models.crnn_contract import runtime_contract

    return {
        key: value
        for key, value in runtime_contract()["decoder"].items()
        if key != "version"
    }


def _filter_audible_stems(
    stems: dict[str, str],
) -> tuple[dict[str, str], list[str]]:
    """Drop near-silent stems from packaging while keeping unjudgeable ones.

    Files that are missing or unreadable are kept so mocked fixtures and
    partially-failed separations still package. Returns the kept stems and
    the sorted names that were skipped. Never returns an empty mapping.
    """
    from src.audio.probe import is_silent_stem

    kept = {name: path for name, path in stems.items() if not is_silent_stem(path)}
    if not kept:
        return dict(stems), []
    skipped = sorted(name for name in stems if name not in kept)
    return kept, skipped


def _qa_timeout_sec() -> float:
    try:
        return float(os.environ.get("QA_WINDOW_TIMEOUT_SEC", "120"))
    except ValueError:
        return 120.0


def _snapshot_json(
    checkpoint_dir: str | None, name: str, payload: object
) -> str | None:
    """Persist one small JSON payload for later resume; return its path."""
    if not checkpoint_dir:
        return None
    try:
        import json as _json

        path = Path(checkpoint_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_json.dumps(payload), encoding="utf-8")
        return str(path.resolve())
    except OSError:
        return None


def _record_stage(
    checkpoint_dir: str | None,
    stage: str,
    files: dict[str, str] | None = None,
    meta: dict[str, object] | None = None,
) -> None:
    if not checkpoint_dir:
        return
    try:
        from src.pipeline.stage_checkpoint import record_stage

        record_stage(checkpoint_dir, stage, files=files, meta=meta)
    except (OSError, ValueError):
        pass


def compute_md5(file_path: str) -> str:
    """Compute the MD5 hash of a file."""
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def compute_sha256(file_path: str) -> str:
    """Compute the SHA256 hash of a file."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_provenance(checkpoint_path: str | None) -> list[dict[str, str]]:
    if checkpoint_path is None and os.environ.get("CRNN_MODEL_CONTRACT"):
        from src.models.checkpoints import require_production_crnn_checkpoint

        checkpoint_path = require_production_crnn_checkpoint()
    if not checkpoint_path:
        return []
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        return []
    try:
        torch_version = version("torch")
    except PackageNotFoundError:
        torch_version = "unknown"
    admission: dict[str, str] = {"checkpoint_qualification": "unverified"}
    contract_path = os.environ.get("CRNN_MODEL_CONTRACT")
    if contract_path:
        from src.models.crnn_contract import admit_crnn_contract

        artifact = admit_crnn_contract(contract_path, require_qualified=False)
        if checkpoint.resolve() != artifact.checkpoint_path:
            raise ValueError("Published checkpoint differs from artifact contract")
        admission = {
            "artifact_sha256": artifact.artifact_sha256,
            "checkpoint_qualification": (
                "qualified" if artifact.qualified else "unqualified"
            ),
        }
    return [
        {
            "model_name": "GuitarTabCRNN",
            "model_version": "transformer-v1",
            "checkpoint_sha256": compute_sha256(str(checkpoint)),
            "runtime": f"torch-{torch_version}",
            "schema_version": "feedpak-2.0",
            **admission,
        }
    ]


async def run_pipeline(
    input_dir: str,
    output_dir: str,
    checkpoint_log: str,
    batch_size: int = 4,
    crnn_checkpoint_path: str | None = None,
    crnn_allow_random_init_for_testing: bool = False,
    progress_callback: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
    gemma_enabled: bool = True,
    gemma_base_url: str | None = None,
    gemma_model: str | None = None,
) -> None:
    """Master event loop for the FeedBack Chart Generation pipeline.

    Crawls for audio files, filters by checkpoint, processes them concurrently
    in batches through the ML router, and packages them into .feedpak files.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    processed_hashes = read_processed_hashes(checkpoint_log)

    all_files = list(find_audio_files(input_dir))

    logger.info(f"Found {len(all_files)} total files.")

    checkpoint_lock = asyncio.Lock()

    gpu_worker = GPUWorker()
    gpu_worker_task = asyncio.create_task(gpu_worker.process())
    try:
        semaphore = asyncio.Semaphore(batch_size)

        async def _bounded_process(f: str) -> None:
            async with semaphore:
                h = await asyncio.to_thread(compute_md5, f)
                if h in processed_hashes:
                    return

                try:
                    await process_single_audio_file(
                        f,
                        output_dir,
                        crnn_checkpoint_path=crnn_checkpoint_path,
                        crnn_allow_random_init_for_testing=crnn_allow_random_init_for_testing,
                        progress_callback=progress_callback,
                        gpu_worker=gpu_worker,
                        gemma_enabled=gemma_enabled,
                        gemma_base_url=gemma_base_url,
                        gemma_model=gemma_model,
                    )
                    async with checkpoint_lock:
                        append_processed_hash(checkpoint_log, h)
                except Exception:
                    return

        tasks = [asyncio.create_task(_bounded_process(f)) for f in all_files]
        if tasks:
            await asyncio.gather(*tasks)
    finally:
        gpu_worker.stop()
        await gpu_worker_task


async def process_single_audio_file(
    audio_path: str,
    output_dir: str,
    crnn_checkpoint_path: str | None = None,
    crnn_allow_random_init_for_testing: bool = False,
    progress_callback: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
    gpu_worker: GPUWorker | None = None,
    job_id: str | None = None,
    export_named_packages: bool = False,
    gemma_enabled: bool = True,
    gemma_base_url: str | None = None,
    gemma_model: str | None = None,
) -> str:
    """Process a single local audio file through the pipeline and return the FeedPak path."""
    from src.audio.long_audio_splitter import MAX_SONG_SECONDS, probe_audio_media
    from src.orchestration.windows_command import run_cancellable_native

    media = await run_cancellable_native(probe_audio_media, Path(audio_path))
    if not 0 < media.duration_sec <= MAX_SONG_SECONDS:
        raise ValueError(
            "Upload one song up to 10 minutes. Use chart-long to split longer recordings."
        )
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    file_hash = compute_md5(audio_path)
    correlation_id = job_id or file_hash

    if progress_callback:
        await progress_callback("audio_start", {"file": audio_path, "hash": file_hash})

    worker_spawned = False
    if gpu_worker is None:
        gpu_worker = GPUWorker()
        gpu_worker_task = asyncio.create_task(gpu_worker.process())
        worker_spawned = True
    else:
        gpu_worker_task = None

    try:
        with owned_directory() as td:
            results = await route_audio(
                working_dir=td,
                audio_path=audio_path,
                crnn_checkpoint_path=crnn_checkpoint_path,
                gpu_worker=gpu_worker,
                crnn_allow_random_init_for_testing=crnn_allow_random_init_for_testing,
                progress_callback=progress_callback,
                job_id=correlation_id,
                checkpoint_dir=output_dir,
            )

            guitar_logits = results["guitar_logits"]
            stems = results.get("stems", {})
            metadata = results.get("metadata")
            _record_stage(output_dir, "ingest", meta={"file": audio_path})

            decoder_policy = _decoder_policy()
            guitar_notes = extract_notes_from_logits(guitar_logits, **decoder_policy)
            _snapshot_json(output_dir, "guitar_notes_pre_qa.json", guitar_notes)
            _record_stage(output_dir, "crnn", meta={"note_count": len(guitar_notes)})

            if progress_callback:
                await progress_callback("qa_start", {"file": audio_path})

            with telemetry.measure_stage("qa_pass"):
                if (
                    gemma_enabled
                    and "guitar" in stems
                    and Path(stems["guitar"]).exists()
                ):
                    try:
                        guitar_notes = await perform_qa_pass(
                            stems["guitar"],
                            guitar_notes,
                            base_url=gemma_base_url,
                            model=gemma_model or "google/gemma-4-12b-it",
                            progress_callback=progress_callback,
                            qa_timeout_sec=_qa_timeout_sec(),
                            output_dir=output_dir,
                        )
                    except Exception as e:
                        telemetry.record_error("qa_pass", type(e).__name__)
                        get_job_logger(
                            correlation_id,
                            "qa_pass",
                            logger_name="feedback.orchestrator",
                        ).warning("QA pass failed or was skipped: %s", e)
            _record_stage(
                output_dir,
                "qa",
                meta={"corrected_note_count": len(guitar_notes)},
            )

            guitar_json = serialize_arrangement(guitar_notes)
            piano_data = results.get("piano_notes")
            if isinstance(piano_data, dict):
                piano_note_list = piano_data.get("notes", [])
            elif isinstance(piano_data, list):
                piano_note_list = piano_data
            else:
                piano_note_list = []
            piano_json = (
                serialize_notation(piano_note_list) if piano_note_list else None
            )

            lyrics_data = results.get("lyrics", [])
            vocals_json = serialize_lyrics(lyrics_data) if lyrics_data else None

            if not metadata:
                from src.audio.metadata_extractor import extract_audio_metadata

                metadata = extract_audio_metadata(audio_path)

            from src.audio.probe import probe_audio_duration

            duration = 0.0
            for candidate in (stems.get("guitar", ""), audio_path):
                if candidate and Path(candidate).exists():
                    duration = probe_audio_duration(candidate)
                    if duration > 0.0:
                        break

            title = metadata.title
            artist = metadata.artist
            arrangements = [{"file": "arrangements/guitar.json", "name": "Guitar"}]
            if piano_json:
                arrangements.append(
                    {
                        "file": "arrangements/piano.json",
                        "name": "Piano",
                        "type": "piano",
                    }
                )
            if vocals_json:
                arrangements.append(
                    {
                        "file": "arrangements/vocals.json",
                        "name": "Vocals",
                        "type": "vocals",
                    }
                )
            audible_stems, skipped_stems = _filter_audible_stems(stems)
            with telemetry.measure_stage("manifest_building"):
                manifest_str = build_manifest(
                    {
                        "title": title,
                        "artist": artist,
                        "album": metadata.album,
                        "year": metadata.year,
                        "duration": duration,
                        "arrangements": arrangements,
                        "stems": [
                            f"stems/{Path(path).name}"
                            for path in audible_stems.values()
                        ],
                        "model_provenance": _checkpoint_provenance(
                            crnn_checkpoint_path
                        ),
                    }
                )

            if progress_callback:
                await progress_callback("packaging_start", {"file": audio_path})

            output_feedpak = str(Path(output_dir) / f"{file_hash}.feedpak")
            json_files = {"arrangements/guitar.json": guitar_json}
            if piano_json:
                json_files["arrangements/piano.json"] = piano_json
            if vocals_json:
                json_files["arrangements/vocals.json"] = vocals_json
            stem_files = {
                f"stems/{Path(path).name}": path for path in audible_stems.values()
            }

            with telemetry.measure_stage("feedpak_assembly"):
                create_feedpak(output_feedpak, manifest_str, json_files, stem_files)
            telemetry.record_artifact("2.0")
            telemetry.record_gpu_vram()
            _snapshot_json(
                output_dir,
                "metadata.json",
                metadata.model_dump(mode="json"),
            )
            _snapshot_json(
                output_dir,
                "replay_context.json",
                {
                    "title": title,
                    "artist": artist,
                    "album": metadata.album,
                    "year": metadata.year,
                    "duration": duration,
                    "source_kind": "audio",
                    "prediction_lineage": capture_lineage(
                        output_dir, stems, manifest_str, decoder_policy
                    ),
                },
            )
            _record_stage(
                output_dir,
                "packaging",
                files={"feedpak": output_feedpak},
                meta={"skipped_silent_stems": skipped_stems},
            )

            sanitized_artist = ""
            sanitized_title = ""
            named_base = file_hash
            if export_named_packages:
                import re

                sanitized_artist = re.sub(r'[\\/*?:"<>|]', "", artist)
                sanitized_title = re.sub(r'[\\/*?:"<>|]', "", title)
                named_base = (
                    f"{sanitized_artist} - {sanitized_title}".strip(" -") or file_hash
                )

            if export_named_packages:
                from src.packaging.sloppak_compat import build_compatible_sloppak

                named_feedpak = str(Path(output_dir) / f"{named_base}.feedpak")
                named_sloppak = str(Path(output_dir) / f"{named_base}.sloppak")
                create_feedpak(named_feedpak, manifest_str, json_files, stem_files)
                with telemetry.measure_stage("sloppak_compat"):
                    try:
                        build_compatible_sloppak(
                            named_sloppak,
                            title=title,
                            artist=artist,
                            duration=duration,
                            arrangement_notes=guitar_notes,
                            stems=stems,
                            source_audio=audio_path,
                            album=metadata.album,
                            year=metadata.year,
                        )
                    except Exception as e:
                        raise RuntimeError(
                            f"Requested compatible Sloppak export failed: {named_sloppak}"
                        ) from e

        if progress_callback:
            await progress_callback(
                "audio_complete", {"file": audio_path, "output": output_feedpak}
            )

        get_job_logger(
            correlation_id,
            "completed",
            output_feedpak,
            logger_name="feedback.orchestrator",
        ).info("Successfully processed audio file")
        return output_feedpak

    except Exception as e:
        get_job_logger(
            correlation_id,
            "pipeline",
            logger_name="feedback.orchestrator",
        ).exception("Failed to process audio %s: %s", audio_path, e)
        if progress_callback:
            await progress_callback(
                "audio_error", {"file": audio_path, "error": str(e)}
            )
        raise
    finally:
        if worker_spawned and gpu_worker is not None and gpu_worker_task is not None:
            gpu_worker.stop()
            await gpu_worker_task


async def replay_from_qa(
    prior_output_dir: str,
    output_dir: str,
    crnn_checkpoint_path: str | None = None,
    progress_callback: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
    job_id: str | None = None,
    gemma_enabled: bool = True,
    gemma_base_url: str | None = None,
    gemma_model: str | None = None,
) -> str:
    """Replay a prior job from the Gemma QA stage, skipping download/GPU work.

    Reuses the prior job's persisted Demucs stems and pre-QA guitar notes,
    then re-runs QA refinement and FeedPak packaging into a fresh output
    directory. Raises ValueError when the prior job has no usable
    Demucs/CRNN checkpoints. The checkpoint argument is retained for caller
    compatibility; reused predictions retain their original recorded attribution.
    """
    import json as _json

    from src.pipeline.stage_checkpoint import (
        completed_stages,
        persist_file,
        read_stages,
    )

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    correlation_id = job_id or Path(output_dir).name

    if progress_callback:
        await progress_callback("replay_start", {"prior": str(prior_output_dir)})

    stages = read_stages(prior_output_dir)
    done = completed_stages(prior_output_dir)
    demucs_entry = stages.get("demucs")
    if (
        "demucs" not in done
        or not isinstance(demucs_entry, dict)
        or not isinstance(demucs_entry.get("files"), dict)
    ):
        raise ValueError("Prior job has no Demucs checkpoint to replay from")

    prior_files = demucs_entry["files"]
    if "guitar" not in prior_files or not Path(prior_files["guitar"]).is_file():
        raise ValueError("Prior job is missing the persisted guitar stem")

    pre_qa_path = Path(prior_output_dir) / "guitar_notes_pre_qa.json"
    if not pre_qa_path.is_file():
        raise ValueError("Prior job has no pre-QA notes checkpoint")
    pre_qa_bytes = pre_qa_path.read_bytes()
    guitar_notes: list[dict[str, Any]] = _json.loads(pre_qa_bytes)

    context_path = Path(prior_output_dir) / "replay_context.json"
    if not context_path.is_file():
        raise ValueError("Prior job has no replay context (re-run to record it)")
    context: dict[str, Any] = _json.loads(context_path.read_text(encoding="utf-8"))

    lineage = validate_lineage(prior_output_dir, prior_files, context)

    stems: dict[str, str] = {}
    for name, path in prior_files.items():
        stems[name] = persist_file(output_dir, str(path))
    _record_stage(output_dir, "demucs", files=dict(stems), meta={"reused": True})
    (Path(output_dir) / "guitar_notes_pre_qa.json").write_bytes(pre_qa_bytes)
    for name in AUXILIARY_SNAPSHOTS:
        snapshot = Path(prior_output_dir) / name
        if snapshot.is_file():
            persist_file(output_dir, snapshot, subdir="")
    validate_lineage(output_dir, stems, context)
    included = lineage.get("auxiliary_included", {})
    piano_notes = (
        load_auxiliary_notes(output_dir, "piano_notes.json", "notes")
        if included.get("piano_notes.json", False)
        else None
    )
    lyrics = (
        load_auxiliary_notes(output_dir, "lyrics.json", "lyrics")
        if included.get("lyrics.json", False)
        else None
    )
    piano_json = serialize_notation(piano_notes) if piano_notes else None
    vocals_json = serialize_lyrics(lyrics) if lyrics else None
    for name, stage, key in (
        ("piano_notes.json", "basic_pitch", "piano_notes"),
        ("lyrics.json", "whisperx", "lyrics"),
    ):
        snapshot = Path(output_dir) / name
        if snapshot.is_file():
            prior_stage = stages.get(stage, {})
            prior_meta = (
                prior_stage.get("meta", {}) if isinstance(prior_stage, dict) else {}
            )
            _record_stage(
                output_dir,
                stage,
                files={key: str(snapshot.resolve())},
                meta={
                    **(prior_meta if isinstance(prior_meta, dict) else {}),
                    "reused": True,
                    "included_in_package": included.get(name, False),
                },
            )
    _record_stage(
        output_dir,
        "crnn",
        meta={
            "note_count": len(guitar_notes),
            "reused": True,
            "prediction_lineage": lineage,
        },
    )

    if progress_callback:
        await progress_callback("qa_start", {"replay": True})

    qa_status = "skipped"
    with telemetry.measure_stage("qa_pass"):
        if gemma_enabled and Path(stems["guitar"]).exists():
            try:
                guitar_notes = await perform_qa_pass(
                    stems["guitar"],
                    guitar_notes,
                    base_url=gemma_base_url,
                    model=gemma_model or "google/gemma-4-12b-it",
                    progress_callback=progress_callback,
                    qa_timeout_sec=_qa_timeout_sec(),
                    output_dir=output_dir,
                )
                qa_status = "returned"
            except Exception as e:
                qa_status = "failed"
                telemetry.record_error("qa_pass", type(e).__name__)
                get_job_logger(
                    correlation_id,
                    "qa_pass",
                    logger_name="feedback.orchestrator",
                ).warning("QA pass failed or was skipped: %s", e)
    post_qa_path = _snapshot_json(output_dir, "guitar_notes_post_qa.json", guitar_notes)
    _record_stage(
        output_dir,
        "qa",
        meta={
            "corrected_note_count": len(guitar_notes),
            "replay": True,
            "status": qa_status,
            "requested_model": gemma_model or "google/gemma-4-12b-it",
            "pre_qa_sha256": lineage["pre_qa_sha256"],
            "post_qa_sha256": compute_sha256(post_qa_path) if post_qa_path else None,
        },
    )

    guitar_json = serialize_arrangement(guitar_notes)

    arrangements = [{"file": "arrangements/guitar.json", "name": "Guitar"}]
    if piano_json:
        arrangements.append(
            {"file": "arrangements/piano.json", "name": "Piano", "type": "piano"}
        )
    if vocals_json:
        arrangements.append(
            {"file": "arrangements/vocals.json", "name": "Vocals", "type": "vocals"}
        )
    audible_stems, skipped_stems = _filter_audible_stems(stems)
    with telemetry.measure_stage("manifest_building"):
        manifest_str = build_manifest(
            {
                "title": context.get("title", "Unknown Title"),
                "artist": context.get("artist", "Unknown Artist"),
                "album": context.get("album", "Unknown Album"),
                "year": context.get("year", 2026),
                "duration": context.get("duration", 0.0),
                "arrangements": arrangements,
                "stems": [
                    f"stems/{Path(path).name}" for path in audible_stems.values()
                ],
                "model_provenance": lineage["model_provenance"],
            }
        )

    if progress_callback:
        await progress_callback("packaging_start", {"replay": True})

    output_feedpak = str(Path(output_dir) / f"{Path(output_dir).name}.feedpak")
    json_files = {"arrangements/guitar.json": guitar_json}
    if piano_json:
        json_files["arrangements/piano.json"] = piano_json
    if vocals_json:
        json_files["arrangements/vocals.json"] = vocals_json
    stem_files = {f"stems/{Path(path).name}": path for path in audible_stems.values()}

    with telemetry.measure_stage("feedpak_assembly"):
        create_feedpak(output_feedpak, manifest_str, json_files, stem_files)
    telemetry.record_artifact("2.0")
    telemetry.record_gpu_vram()
    _snapshot_json(output_dir, "replay_context.json", context)
    _record_stage(
        output_dir,
        "packaging",
        files={"feedpak": output_feedpak},
        meta={"skipped_silent_stems": skipped_stems},
    )

    get_job_logger(
        correlation_id,
        "completed",
        output_feedpak,
        logger_name="feedback.orchestrator",
    ).info("Replay from QA completed")
    if progress_callback:
        await progress_callback(
            "replay_complete",
            {"prior": str(prior_output_dir), "output": output_feedpak},
        )
    return output_feedpak
