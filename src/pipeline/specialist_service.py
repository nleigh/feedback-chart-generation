"""Adapt application sources to the same specialist workflow used by the CLI."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from src.audio.long_audio_splitter import (
    MAX_SONG_SECONDS,
    find_ffmpeg,
    probe_audio_media,
)
from src.orchestration.native_work import run_native_work
from src.orchestration.owned_call import cancel_and_drain
from src.orchestration.owned_directory import owned_directory
from src.orchestration.windows_command import run_owned_command_async
from src.pipeline.chart_options import ChartPreset
from src.pipeline.preset_loader import load_preset

ProgressCallback = Callable[[str, dict[str, object]], Awaitable[None]]


def summarize_model_run(report: dict[str, Any]) -> dict[str, str]:
    """Expose a completed model route without local paths or inference logs."""
    result: dict[str, str] = {}
    sep_raw = report.get("separator")
    separator = {
        "bs_roformer": "BS-Roformer",
        "stem_fission": "Stem Fission Large (highest) + BS-Roformer",
        "htdemucs_6s": "Demucs (6 stems)",
        "none": "Off",
    }.get(sep_raw if isinstance(sep_raw, str) else "")
    if separator is not None:
        result["separation"] = separator
    run = report.get("tart_run") or {}
    identity = run.get("identity") or {}
    if identity.get("stage1_checkpoint"):
        result["pitch_detection"] = (
            "TART (fine-tuned Stage 1)"
            if identity.get("finetuned_stage1")
            else "TART (pretrained Stage 1)"
        )
    elif (
        identity.get("external_midi")
        and report.get("stage1_backend") == "muscriptor_lora"
    ):
        result["pitch_detection"] = "MuScriptor LoRA"
    if identity.get("audiofret_checkpoint"):
        result["fretboard_voicing"] = "AudioFret"
        if run.get("cache_hit"):
            result["transcription_reuse"] = "Verified cached tab"
    corroborator = report.get("corroborator") or {}
    backend = corroborator.get("backend")
    if backend == "muscriptor_lora":
        programs = corroborator.get("role_programs")
        result["corroboration"] = {
            (29,): "MuScriptor LoRA (program 29)",
            (26, 29): "MuScriptor LoRA (programs 26 and 29)",
        }.get(tuple(programs or ()), "MuScriptor LoRA")
    elif backend in {"muscriptor_small", "muscriptor_medium", "muscriptor_large"}:
        result["corroboration"] = "MuScriptor (zero-shot)"
    elif backend == "yourmt3_yptf_moe_nops":
        result["corroboration"] = "YourMT3+"
    elif backend in {"off", "unavailable"}:
        result["corroboration"] = "Off" if backend == "off" else "Unavailable"
    if (
        identity.get("external_midi")
        and result.get("pitch_detection") == "MuScriptor LoRA"
    ):
        result.pop("corroboration", None)
    return result


async def run_song_worker(
    config: dict[str, Any], progress_callback: ProgressCallback
) -> dict[str, Any]:
    """Own the worker tree through completion and surface its current stage."""
    work_dir = Path(config["work_dir"])
    config_path = work_dir / "worker.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    command = asyncio.create_task(
        run_owned_command_async(
            [
                sys.executable,
                str(Path(__file__).with_name("song_worker.py")),
                str(config_path),
            ],
            timeout_seconds=4 * 60 * 60,
            stdout_path=work_dir / "worker.log",
            max_stdout_bytes=16 * 1024**2,
            memory_limit_bytes=48 * 1024**3,
            active_process_limit=128,
        )
    )
    previous = ""
    path = work_dir / "progress.json"
    try:
        while True:
            await asyncio.wait({command}, timeout=0.5)
            finished = command.done()
            if finished:
                result = command.result()
                if result.returncode:
                    raise RuntimeError(
                        f"Specialist chart worker failed: {result.stderr[-4000:]}"
                    )
            try:
                stage = json.loads(path.read_text(encoding="utf-8"))["stage"]
            except (OSError, ValueError, KeyError, TypeError):
                stage = previous
            if isinstance(stage, str) and stage and stage != previous:
                await progress_callback(stage, {"workflow": "specialist"})
                previous = stage
            if finished:
                break
    except BaseException:
        await cancel_and_drain(command)
        raise
    return json.loads((work_dir / "chart_report.json").read_text(encoding="utf-8"))


async def process_specialist_source(
    source: str,
    source_kind: str,
    output_dir: Path,
    *,
    qa_mode: str,
    progress_callback: ProgressCallback,
    melody_mode: str = "adaptive",
    compact_grips: bool = False,
    preset: ChartPreset = "default",
    separator: str | None = None,
    stage1_backend: str | None = None,
    corroborator: str | None = None,
    exporters: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Prepare one audio source without using reference chart notes for prediction."""
    if qa_mode not in {"none", "local", "frontier", "both"}:
        raise ValueError(f"Unknown QA mode: {qa_mode}")
    if melody_mode not in {"adaptive", "instrument", "vocal", "spotlight"}:
        raise ValueError(f"Unknown melody mode: {melody_mode}")
    recipe = load_preset(
        preset,
        separator=separator,
        stage1_backend=stage1_backend,
        corroborator=corroborator,
        exporters=exporters,
        qa_mode=qa_mode,
    )
    if "feedpak" not in recipe.pipeline_config().exporters:
        raise ValueError("Upload jobs require the feedpak exporter")
    output_dir = output_dir.resolve()
    work_dir = output_dir / "specialist"
    work_dir.mkdir(parents=True, exist_ok=True)
    await progress_callback("extraction", {"workflow": "specialist"})
    with owned_directory() as temporary:
        root = Path(temporary)
        title, artist = Path(source).stem, "Unknown Artist"
        if source_kind == "audio":
            audio_path = Path(source).resolve()
        else:
            raise ValueError(f"Unsupported source kind: {source_kind}")
        media = await run_native_work(probe_audio_media, audio_path)
        if not 0 < media.duration_sec <= MAX_SONG_SECONDS:
            raise ValueError(
                "Upload one song up to 10 minutes. Use chart_long_audio.py to split longer recordings."
            )
        normalized = root / "normalized.wav"
        conversion = await run_owned_command_async(
            [
                find_ffmpeg(),
                "-nostdin",
                "-y",
                "-i",
                str(audio_path),
                "-vn",
                "-ac",
                "2",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                str(normalized),
            ],
            timeout_seconds=180,
        )
        if conversion.returncode or not normalized.is_file():
            raise RuntimeError(
                f"Audio normalization failed: {conversion.stderr[-2000:]}"
            )
        decoded = await run_native_work(probe_audio_media, normalized)
        if not 0 < decoded.duration_sec <= MAX_SONG_SECONDS:
            raise ValueError(
                "Upload one song up to 10 minutes. Use chart-long to split longer recordings."
            )
        summary = await run_song_worker(
            {
                "audio_path": str(normalized),
                "work_dir": str(work_dir),
                "output_dir": str(output_dir),
                "title": title,
                "artist": artist,
                "qa_mode": qa_mode,
                "melody_mode": melody_mode,
                "compact_grips": compact_grips,
                "pipeline_config": recipe.model_dump(mode="json"),
            },
            progress_callback,
        )
    artifact = Path(summary["feedpak"]).resolve()
    if not artifact.is_relative_to(output_dir) or artifact.suffix != ".feedpak":
        raise ValueError("Worker returned an invalid artifact path")
    from src.packaging.validation import validate_package

    def validate() -> None:
        with ZipFile(artifact) as archive:
            validate_package(archive)

    await run_native_work(validate)
    return summary
