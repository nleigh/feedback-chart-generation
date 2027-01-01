"""Split and batch-chart long audio files (>10 min) into per-segment .feedpak charts."""

from __future__ import annotations

import argparse
import hashlib
import math
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from src.audio.long_audio_splitter import (
    DEFAULT_MAX_SEGMENT_SEC,
    DEFAULT_MIN_SEGMENT_SEC,
    DEFAULT_SPLIT_THRESHOLD_SEC,
    DEFAULT_TARGET_SEGMENT_SEC,
    AudioSegmentPlan,
    ChapterMarker,
    SplitMode,
    detect_silences,
    export_audio_segments,
    format_timestamp,
    parse_part_selection,
    parse_timestamps_file,
    plan_long_audio_segments,
    probe_audio_media,
    sanitize_filename_component,
)
from src.config import PROJECT_ROOT, get_env
from src.orchestration.process_lock import ProcessLock
from src.pipeline.chart_options import (
    FRONTIER_PROVIDERS,
    SEPARATOR_CHOICES,
    add_pipeline_arguments,
)
from src.pipeline.health_check import verify_feedpak_archive
from src.utils.atomic_io import write_json_atomic
from src.utils.hashing import file_sha256 as _sha256_file


def _recipe_identity(inputs: tuple[Path, ...]) -> dict[str, Any]:
    """Bind part reuse to code, backend versions, local assets and extra files."""
    import os
    from importlib import metadata

    from src.pipeline.recipe_assets import chart_assets

    declared = sorted({f.resolve(strict=True) for f in inputs})

    root = Path(__file__).resolve().parents[1]
    code = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        code.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        code.update(bytes.fromhex(_sha256_file(path)))
    versions = {}
    for name in (
        "torch",
        "numpy",
        "scipy",
        "transformers",
        "soundfile",
        "audio-separator",
        "librosa",
        "demucs",
        "torchaudio",
        "PyGuitarPro",
    ):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "absent"
    return {
        "source_tree_sha256": code.hexdigest(),
        "python": sys.version,
        "versions": versions,
        "muscriptor_uvx_version": get_env("MUSCRIPTOR_UVX_VERSION"),
        "tart_backend": os.getenv("RS_TART_BACKEND", "").strip().lower(),
        "bass_reattacks": os.getenv("RS_BASS_REATTACK_REFINEMENT") == "1",
        "assets": {name: _sha256_file(p) for name, p in chart_assets().items()},
        "files": {str(p): _sha256_file(p) for p in declared},
    }


def _chart_identity(inputs: tuple[Path, ...], separator: str | None) -> dict[str, Any]:
    identity = _recipe_identity(inputs)
    if separator == "stem_fission":
        from src.audio.stem_fission_runner import verified_identity

        identity["stem_fission"] = verified_identity()
    return identity


def _plan_digest(parts: list[dict[str, Any]]) -> str:
    keys = (
        "index",
        "total_parts",
        "start_sec",
        "end_sec",
        "duration_sec",
        "title",
        "split_reason",
    )
    rows = [[row.get(k) for k in keys] for row in parts]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def _check_timeline(parts: list[dict[str, Any]], duration: float) -> None:
    end = 0.0
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid source duration")
    for number, row in enumerate(parts, 1):
        start, stop, length = (
            float(row[k]) for k in ("start_sec", "end_sec", "duration_sec")
        )
        if (
            row["index"] != number
            or row["total_parts"] != len(parts)
            or not all(math.isfinite(x) for x in (start, stop, length))
            or start < 0
            or start > end + 0.001
            or stop <= end
            or stop <= start
            or abs(stop - start - length) > 0.002
            or length > 600
        ):
            raise ValueError(f"Part {number} has an invalid duration, order or seam")
        end = stop
    if abs(end - duration) > 0.002:
        raise ValueError("Segment plan does not cover the recording")


def verify_manifest_complete(
    manifest_path: Path, *, source_path: Path | None = None
) -> tuple[bool, list[str]]:
    """Verify every part in a long-audio manifest has an existing hash-verified .feedpak."""
    if not manifest_path.is_file():
        return False, [f"Manifest not found: {manifest_path}"]
    data = _read_object(manifest_path)
    if data is None:
        return False, ["Invalid manifest JSON"]
    errors: list[str] = []
    source = data.get("source")
    source_file = (
        str(source_path)
        if source_path is not None
        else source.get("path")
        if isinstance(source, dict)
        else None
    )
    if not _matches_digest(source_file, data.get("source_sha256")):
        errors.append("Source is missing or its SHA-256 changed")
    parts = data.get("parts")
    if not isinstance(parts, list) or not parts:
        return False, ["Manifest contains no parts"]
    if not all(isinstance(row, dict) for row in parts) or not isinstance(source, dict):
        errors.append("Invalid recording plan")
    else:
        try:
            _check_timeline(parts, float(source["duration_sec"]))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            errors.append(f"Invalid recording plan: {exc}")
        if _plan_digest(parts) != data.get("plan_sha256"):
            errors.append("Changed recording plan")
    identity = data.get("recipe_identity")
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if not isinstance(identity, dict):
        errors.append("Missing chart recipe identity")
    for part in parts:
        if not isinstance(part, dict):
            errors.append("Invalid part entry")
            continue
        idx = part.get("index")
        if part.get("recipe_sha256") != digest:
            errors.append(f"Part {idx}: chart recipe SHA-256 mismatch")
        if not _matches_digest(part.get("segment_wav"), part.get("segment_sha256")):
            errors.append(f"Part {idx}: missing segment WAV or SHA-256 mismatch")
        status = part.get("status")
        if status not in {"completed", "resumed"}:
            errors.append(f"Part {idx}: incomplete status={status!r}")
            continue
        errors.extend(
            f"Part {idx}: {problem}"
            for problem in _artifact_errors(part, data.get("exporters"))
        )
    return len(errors) == 0, errors


def _format_plan_table(plans: list[AudioSegmentPlan], selected: set[int]) -> str:
    header = (
        f"{'Part':<7} {'Start':<9} {'End':<9} {'Dur':<8} "
        f"{'Reason':<22} {'Sel':<4} Title"
    )
    lines = [header, "-" * len(header)]
    for plan in plans:
        mark = "yes" if plan.index in selected else "no"
        lines.append(
            f"{plan.index:02d}/{plan.total_parts:02d}  "
            f"{format_timestamp(plan.start_sec):<9} "
            f"{format_timestamp(plan.end_sec):<9} "
            f"{format_timestamp(plan.duration_sec):<8} "
            f"{plan.split_reason:<22} {mark:<4} {plan.title}"
        )
    return "\n".join(lines)


def build_chart_song_command(
    segment_wav: Path,
    *,
    part_work_dir: Path,
    title: str,
    artist: str,
    output_dir: Path | None = None,
    looper_mode: str = "auto",
    use_demucs: bool = True,
    separator: str | None = None,
    lead_rhythm_sep: str = "auto",
    use_yourmt3: bool = True,
    corroborator: str | None = None,
    stage1_backend: str | None = None,
    melody_mode: str = "adaptive",
    force_tuning: str | None = None,
    compact_grips: bool = False,
    natural_chords: bool = False,
    simplify_impossible_clusters: bool = False,
    qa_mode: str | None = None,
    frontier_provider: str = "session",
    muscriptor_model: str | None = None,
    vision_review: bool = False,
    deep_local_polish: bool = False,
    adjudicate_techniques: bool = False,
    vlm_base_url: str = "http://127.0.0.1:8080/v1",
    jury_base_url: str | None = None,
    sync_feedback: bool = False,
    preset: str | None = None,
    pipeline_config: Path | None = None,
    exporters: tuple[str, ...] | None = None,
    python_executable: str | None = None,
) -> list[str]:
    """Build the isolated subprocess command line to chart one audio segment."""
    cmd = [
        python_executable or sys.executable,
        "-m",
        "src.pipeline.chart_song_cli",
        str(segment_wav),
        "--title",
        title,
        "--artist",
        artist,
        "--work-dir",
        str(part_work_dir),
        "--looper",
        looper_mode,
        "--lead-rhythm-sep",
        lead_rhythm_sep,
        "--vlm-url",
        vlm_base_url,
    ]
    configured = preset is not None or pipeline_config is not None
    if separator is not None or not configured:
        cmd[cmd.index("--lead-rhythm-sep") : cmd.index("--lead-rhythm-sep")] = [
            "--separator",
            separator or "auto",
        ]
    if preset is not None:
        cmd.extend(["--preset", preset])
    if pipeline_config is not None:
        cmd.extend(["--pipeline-config", str(pipeline_config.resolve())])
    if exporters is not None:
        cmd.extend(["--exporters", ",".join(exporters)])
    if output_dir is not None:
        cmd.extend(["--output-dir", str(output_dir)])
    if not use_demucs:
        cmd.append("--no-demucs")
    if not use_yourmt3:
        cmd.append("--no-yourmt3")
    if corroborator:
        cmd.extend(["--corroborator", corroborator])
    if stage1_backend is not None or not configured:
        cmd.extend(["--stage1-backend", stage1_backend or "tart"])
    cmd.extend(["--melody-mode", melody_mode])
    if force_tuning:
        cmd.extend(["--force-tuning", force_tuning])
    if compact_grips:
        cmd.append("--compact-grips")
    if natural_chords:
        cmd.append("--natural-chords")
    if simplify_impossible_clusters:
        cmd.append("--simplify-impossible-clusters")
    if qa_mode:
        cmd.extend(["--qa-mode", qa_mode])
        if qa_mode in ("frontier", "both"):
            cmd.extend(["--frontier-provider", frontier_provider])
    if muscriptor_model:
        cmd.extend(["--muscriptor-model", muscriptor_model])
    if vision_review:
        cmd.append("--vision-review")
    if deep_local_polish:
        cmd.append("--deep-local-polish")
    if adjudicate_techniques:
        cmd.append("--adjudicate-techniques")
    if jury_base_url:
        cmd.extend(["--jury-url", jury_base_url])
    if sync_feedback:
        cmd.append("--sync-feedback")
    return cmd


def _read_object(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, ValueError):
        return None


def _matches_digest(path: Any, digest: Any) -> bool:
    if not isinstance(path, str) or not isinstance(digest, str):
        return False
    try:
        return _sha256_file(Path(path)) == digest
    except OSError:
        return False


def _report_digest(report: dict[str, Any]) -> str:
    stable = report.copy()
    status = report.get("qa_completion")
    if isinstance(status, dict):
        mutable = {
            "completed",
            "status",
            "frontier",
            "review_receipt",
            "review_receipt_sha256",
            "verdict",
        }
        stable["qa_completion"] = {k: v for k, v in status.items() if k not in mutable}
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()


def _review_errors(report: dict[str, Any], part: dict[str, Any]) -> list[str]:
    status = report.get("qa_completion")
    requested = report.get("qa_mode")
    if requested in ("local", "frontier", "both") and (
        not isinstance(status, dict) or status.get("mode") != requested
    ):
        return ["Missing or inconsistent QA status"]
    if not isinstance(status, dict) or status.get("mode") in {None, "none"}:
        return []
    mode = status.get("mode")
    digest = part.get("feedpak_sha256")
    if not digest or digest != status.get("feedpak_sha256"):
        return ["Review targets a different package"]
    if mode in ("local", "both") and (
        status.get("completed") is not True or status.get("status") != "reviewed"
    ):
        return ["Local review pending"]
    if mode == "local":
        local_path = status.get("review_receipt")
        if local_path is None and not status.get("review_receipt_sha256"):
            return []
        if not isinstance(local_path, str) or not _matches_digest(
            local_path, status.get("review_receipt_sha256")
        ):
            return ["Missing or changed local receipt"]
        local_receipt = _read_object(Path(local_path))
        if not local_receipt or local_receipt.get("feedpak_sha256") != digest:
            return ["Mismatched local receipt"]
        return []
    if (
        mode not in ("frontier", "both")
        or status.get("completed") is not True
        or status.get("status") != "reviewed"
        or status.get("frontier") != "reviewed"
    ):
        return ["Frontier review pending"]
    path = status.get("review_receipt")
    if not isinstance(path, str) or not _matches_digest(
        path, status.get("review_receipt_sha256")
    ):
        return ["Missing or changed Frontier receipt"]
    receipt = _read_object(Path(path))
    if not receipt or receipt.get("feedpak_sha256") != digest:
        return ["Mismatched Frontier receipt"]
    review = receipt.get("review")
    if (
        not isinstance(review, dict)
        or review.get("verdict") != status.get("verdict")
        or not review.get("findings")
    ):
        return ["Invalid Frontier verdict or findings"]
    return []


def _artifact_errors(
    part: dict[str, Any], expected_formats: list[str] | tuple[str, ...] | None = None
) -> list[str]:
    path = part.get("report_path")
    report = _read_object(Path(path)) if isinstance(path, str) else None
    if report is None or _report_digest(report) != part.get("report_sha256"):
        return ["Missing or changed chart report"]
    artifacts = part.get("artifacts")
    issues = _review_errors(report, part)
    if expected_formats is not None and (
        not isinstance(artifacts, dict) or set(artifacts) != set(expected_formats)
    ):
        return ["Incomplete artifact receipts for the requested exporters"]
    if artifacts is not None:
        if not isinstance(artifacts, dict) or not artifacts:
            return ["Missing artifact receipts"]
        for name, receipt in artifacts.items():
            if not isinstance(receipt, dict) or not _matches_digest(
                receipt.get("path"), receipt.get("sha256")
            ):
                issues.append(f"Missing {name} or SHA-256 mismatch")
    if part.get("feedpak") or artifacts is None:
        path = part.get("feedpak")
        if not _matches_digest(path, part.get("feedpak_sha256")):
            issues.append("missing FeedPak or SHA-256 mismatch")
        elif isinstance(path, str):
            issues.extend(verify_feedpak_archive(Path(path)))
    return issues


def _report_artifacts(
    report: dict[str, Any], selected: tuple[str, ...]
) -> dict[str, dict[str, str]] | None:
    extra = report.get("exports") or {}
    result: dict[str, dict[str, str]] = {}
    for name in selected:
        raw_path = (
            report.get(name) if name in {"feedpak", "musicxml"} else extra.get(name)
        )
        if not isinstance(raw_path, str):
            return None
        artifact = Path(raw_path)
        if not artifact.is_file() or (
            name == "feedpak"
            and (
                artifact.suffix.lower() != ".feedpak"
                or verify_feedpak_archive(artifact)
            )
        ):
            return None
        result[name] = {"path": str(artifact), "sha256": _sha256_file(artifact)}
    return result


def _write_manifest(manifest_path: Path, payload: dict[str, Any]) -> None:
    write_json_atomic(manifest_path, payload, trailing_newline=True)


def chart_long_audio(
    audio_path: Path,
    *,
    work_dir: Path,
    title: str,
    artist: str = "Unknown Artist",
    output_dir: Path | None = None,
    split_threshold_sec: float = DEFAULT_SPLIT_THRESHOLD_SEC,
    target_segment_sec: float = DEFAULT_TARGET_SEGMENT_SEC,
    min_segment_sec: float = DEFAULT_MIN_SEGMENT_SEC,
    max_segment_sec: float = DEFAULT_MAX_SEGMENT_SEC,
    overlap_sec: float = 0.0,
    fade_sec: float = 0.05,
    split_mode: SplitMode = "auto",
    force_split: bool = False,
    subdivide_long_chapters: bool = True,
    timestamps_path: Path | None = None,
    silence_db: float = -35.0,
    min_silence_sec: float = 1.2,
    parts_spec: str | None = None,
    plan_only: bool = False,
    split_only: bool = False,
    recipe_inputs: tuple[Path, ...] = (),
    resume: bool = True,
    overwrite_segments: bool = False,
    stop_on_error: bool = False,
    looper_mode: str = "auto",
    use_demucs: bool = True,
    separator: str | None = None,
    lead_rhythm_sep: str = "auto",
    use_yourmt3: bool = True,
    corroborator: str | None = None,
    stage1_backend: str | None = None,
    melody_mode: str = "adaptive",
    force_tuning: str | None = None,
    compact_grips: bool = False,
    natural_chords: bool = False,
    simplify_impossible_clusters: bool = False,
    qa_mode: str | None = None,
    frontier_provider: str = "session",
    muscriptor_model: str | None = None,
    vision_review: bool = False,
    deep_local_polish: bool = False,
    adjudicate_techniques: bool = False,
    vlm_base_url: str = "http://127.0.0.1:8080/v1",
    jury_base_url: str | None = None,
    sync_feedback: bool = False,
    preset: str | None = None,
    pipeline_config: Path | None = None,
    exporters: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Split a long audio file into playable segments and chart each into its own .feedpak."""
    selected_exporters: tuple[str, ...] = ("feedpak",)
    resolved_separator = separator
    recipe_digest = ""
    expected_formats: tuple[str, ...] | None = None
    if preset is not None or pipeline_config is not None or exporters is not None:
        from src.pipeline.preset_loader import load_preset

        recipe = load_preset(
            preset or "default",
            pipeline_config,
            separator=separator,
            stage1_backend=stage1_backend,
            corroborator=corroborator,
            qa_mode=qa_mode,
            exporters=exporters,
        )
        pipeline = recipe.pipeline_config()
        selected_exporters = pipeline.exporters
        resolved_separator = pipeline.separator
        expected_formats = selected_exporters
        if sync_feedback and "feedpak" not in selected_exporters:
            raise ValueError("--sync-feedback requires the feedpak exporter")
        recipe_digest = recipe.model_dump_json()
    source_path = Path(audio_path).resolve(strict=True)
    media = probe_audio_media(source_path)

    chapters: list[ChapterMarker] = []
    chapter_source = "none"
    if timestamps_path is not None:
        chapters = parse_timestamps_file(timestamps_path, media.duration_sec)
        chapter_source = f"timestamps_file:{timestamps_path}"
    elif media.chapters:
        chapters = list(media.chapters)
        chapter_source = "embedded_chapters"

    needs_split = force_split or media.duration_sec > split_threshold_sec
    has_long_chapters = subdivide_long_chapters and any(
        (c.end_sec - c.start_sec) > max_segment_sec + 1e-6 for c in chapters
    )
    use_chapters = split_mode == "chapters" or (
        split_mode == "auto" and len(chapters) >= 2
    )
    need_silence_scan = needs_split and (
        (not use_chapters and split_mode in ("auto", "silence"))
        or (use_chapters and has_long_chapters)
    )

    silences = (
        detect_silences(
            source_path,
            noise_db=silence_db,
            min_silence_sec=min_silence_sec,
            total_duration_sec=media.duration_sec,
        )
        if need_silence_scan
        else []
    )

    plans = plan_long_audio_segments(
        media.duration_sec,
        base_title=title,
        split_threshold_sec=split_threshold_sec,
        target_segment_sec=target_segment_sec,
        min_segment_sec=min_segment_sec,
        max_segment_sec=max_segment_sec,
        overlap_sec=overlap_sec,
        split_mode=split_mode,
        force_split=force_split,
        subdivide_long_chapters=subdivide_long_chapters,
        chapters=chapters,
        silences=silences,
    )
    _check_timeline([p.to_dict() for p in plans], media.duration_sec)
    selected_parts = parse_part_selection(parts_spec, len(plans))

    print(
        f"[Long Audio] {source_path.name} | duration={format_timestamp(media.duration_sec)} "
        f"({media.duration_sec:.1f}s) | {media.sample_rate} Hz {media.channels}ch | "
        f"{len(plans)} part(s) planned ({len(selected_parts)} selected)"
    )
    print(_format_plan_table(plans, selected_parts))

    identity_record = (
        None
        if plan_only
        else _chart_identity(recipe_inputs, None if split_only else resolved_separator)
    )
    recipe_sha = hashlib.sha256(
        json.dumps(identity_record, sort_keys=True).encode()
    ).hexdigest()
    source_sha256 = None if plan_only else _sha256_file(source_path)
    manifest: dict[str, Any] = {
        "source": media.to_dict(),
        "recipe_identity": identity_record,
        "source_sha256": source_sha256,
        "title": title,
        "artist": artist,
        "chapter_source": chapter_source,
        "silences_detected": len(silences),
        "settings": {
            "split_threshold_sec": split_threshold_sec,
            "target_segment_sec": target_segment_sec,
            "min_segment_sec": min_segment_sec,
            "max_segment_sec": max_segment_sec,
            "overlap_sec": overlap_sec,
            "fade_sec": fade_sec,
            "split_mode": split_mode,
            "force_split": force_split,
            "compact_grips": compact_grips,
            "selected_parts": sorted(selected_parts),
        },
        "parts": [
            {
                **plan.to_dict(),
                "selected": plan.index in selected_parts,
                "status": "planned",
                "segment_wav": None,
                "segment_sha256": None,
                "chart_work_dir": None,
                "feedpak": None,
                "feedpak_sha256": None,
                "notes": None,
                "elapsed_sec": None,
                "error": None,
            }
            for plan in plans
        ],
    }
    manifest["plan_sha256"] = _plan_digest(manifest["parts"])
    if expected_formats is not None:
        manifest["exporters"] = list(expected_formats)

    if plan_only:
        return manifest

    work_root = Path(work_dir).resolve()
    if output_dir is not None:
        output_dir = output_dir.resolve()
    segments_dir = work_root / "segments"
    parts_root = work_root / "parts"
    manifest_path = work_root / "long_audio_manifest.json"
    work_root.mkdir(parents=True, exist_ok=True)

    lock = ProcessLock(work_root / ".long_audio.lock")
    lock.acquire_blocking(timeout_seconds=0)
    try:
        recipe_path = pipeline_config
        if recipe_digest and pipeline_config is not None and not split_only:
            identity = hashlib.sha256(recipe_digest.encode("utf-8")).hexdigest()
            recipe_path = work_root / f"pipeline-{identity}.json"
            _write_manifest(recipe_path, json.loads(recipe_digest))
        previous = _read_object(manifest_path) or {}
        previous_parts = {}
        previous_settings = previous.get("settings")
        previous_rows = previous.get("parts")
        if (
            previous.get("source_sha256") == source_sha256
            and isinstance(previous_settings, dict)
            and previous_settings.get("fade_sec") == fade_sec
            and isinstance(previous_rows, list)
            and all(isinstance(row, dict) for row in previous_rows)
            and previous.get("plan_sha256")
            == manifest["plan_sha256"]
            == _plan_digest(previous_rows)
        ):
            previous_parts = {
                row["index"]: row
                for row in previous_rows
                if isinstance(row, dict) and isinstance(row.get("index"), int)
            }

        total_t0 = time.perf_counter()
        width = max(2, len(str(len(plans))))
        completed_count = 0
        failed_count = 0

        entries = manifest["parts"]
        manifest["parts"] = [previous_parts.get(row["index"], row) for row in entries]
        for entry in entries:
            idx = entry["index"]
            manifest["parts"][idx - 1] = entry
            prior = previous_parts.get(idx, {})
            plan_keys = ("start_sec", "end_sec", "title", "total_parts", "split_reason")
            same_plan = all(prior.get(key) == entry[key] for key in plan_keys)
            if idx > 1:
                earlier = previous_parts.get(idx - 1, {})
                same_plan &= earlier.get("split_reason") == plans[idx - 2].split_reason
            segment_ok = same_plan and _matches_digest(
                prior.get("segment_wav"), prior.get("segment_sha256")
            )
            if entry["selected"] and (overwrite_segments or not segment_ok):
                [segment] = export_audio_segments(
                    source_path,
                    plans,
                    segments_dir,
                    fade_sec=fade_sec,
                    overwrite=True,
                    selected_parts={idx},
                )
                segment_path = segment.audio_path
                entry["segment_sha256"] = _sha256_file(segment_path)
            elif segment_ok:
                segment_path = Path(prior["segment_wav"])
                entry["segment_sha256"] = prior["segment_sha256"]
            else:
                entry["status"] = "skipped"
                continue
            entry["segment_wav"] = str(segment_path)
            entry["status"] = "exported"
            part_work_dir = parts_root / f"part_{idx:0{width}d}"
            cmd = build_chart_song_command(
                segment_path,
                part_work_dir=part_work_dir,
                title=entry["title"],
                artist=artist,
                output_dir=output_dir,
                looper_mode=looper_mode,
                use_demucs=use_demucs,
                separator=separator,
                lead_rhythm_sep=lead_rhythm_sep,
                use_yourmt3=use_yourmt3,
                corroborator=corroborator,
                stage1_backend=stage1_backend,
                melody_mode=melody_mode,
                force_tuning=force_tuning,
                compact_grips=compact_grips,
                natural_chords=natural_chords,
                simplify_impossible_clusters=simplify_impossible_clusters,
                qa_mode=qa_mode,
                frontier_provider=frontier_provider,
                muscriptor_model=muscriptor_model,
                vision_review=vision_review,
                deep_local_polish=deep_local_polish,
                adjudicate_techniques=adjudicate_techniques,
                vlm_base_url=vlm_base_url,
                jury_base_url=jury_base_url,
                sync_feedback=sync_feedback,
                preset=preset,
                pipeline_config=recipe_path,
                exporters=exporters,
            )

            command_digest = hashlib.sha256(
                (json.dumps(cmd, ensure_ascii=False) + recipe_digest).encode("utf-8")
            ).hexdigest()
            entry["recipe_sha256"] = recipe_sha
            entry["chart_command_sha256"] = command_digest
            if (
                (resume or not entry["selected"] or split_only)
                and (not overwrite_segments or not entry["selected"])
                and segment_ok
                and prior.get("segment_sha256") == entry["segment_sha256"]
                and prior.get("recipe_sha256") == recipe_sha
                and prior.get("chart_command_sha256") == command_digest
                and qa_mode in {None, "none", "local", "frontier", "both"}
                and not (
                    vision_review
                    or deep_local_polish
                    or adjudicate_techniques
                    or sync_feedback
                )
                and prior.get("status") in {"completed", "resumed"}
                and not _artifact_errors(prior, expected_formats)
            ):
                for field in (
                    "chart_work_dir",
                    "report_path",
                    "report_sha256",
                    "feedpak",
                    "feedpak_sha256",
                    "notes",
                    "elapsed_sec",
                ):
                    entry[field] = prior.get(field)
                if "artifacts" in prior:
                    entry["artifacts"] = prior["artifacts"]
                entry["status"] = (
                    "resumed"
                    if entry["selected"] and not split_only
                    else prior["status"]
                )
                completed_count += int(entry["selected"])
                continue

            if split_only or not entry["selected"]:
                continue

            entry["chart_work_dir"] = str(part_work_dir)
            part_work_dir.mkdir(parents=True, exist_ok=True)
            report_path = part_work_dir / "chart_report.json"
            report_path.unlink(missing_ok=True)
            print(
                f"[Part {idx:0{width}d}/{len(plans):0{width}d}] Charting "
                f"{format_timestamp(entry['start_sec'])}-{format_timestamp(entry['end_sec'])} "
                f"({entry['title']})..."
            )
            t0 = time.perf_counter()
            log_path = part_work_dir / "chart_song.log"
            proc = subprocess.run(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            elapsed = round(time.perf_counter() - t0, 2)
            log_path.write_text(proc.stdout or "", encoding="utf-8")
            entry["elapsed_sec"] = elapsed

            report = _read_object(report_path) if proc.returncode == 0 else None
            if report is not None:
                try:
                    unchanged = _chart_identity(
                        recipe_inputs, resolved_separator
                    ) == identity_record and _matches_digest(
                        str(segment_path), entry["segment_sha256"]
                    )
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                    unchanged = False
                if not unchanged:
                    entry["status"] = "failed"
                    entry["error"] = "Chart inputs changed during processing"
                    _write_manifest(manifest_path, manifest)
                    raise RuntimeError(f"Part {idx}: {entry['error']}")
            artifacts = (
                _report_artifacts(report, selected_exporters)
                if report is not None
                else None
            )
            if report is not None and artifacts is not None:
                entry["report_path"] = str(report_path)
                entry["report_sha256"] = _report_digest(report)
                entry["status"] = "completed"
                entry["feedpak"] = report.get("feedpak")
                entry["feedpak_sha256"] = artifacts.get("feedpak", {}).get("sha256")
                if recipe_digest:
                    entry["artifacts"] = artifacts
                entry["notes"] = report.get("notes")
                entry["error"] = None
                completed_count += 1
                print(
                    f"[Part {idx:0{width}d}/{len(plans):0{width}d}] Done in {elapsed:.1f}s "
                    f"({entry['notes']} notes) -> {', '.join(receipt['path'] for receipt in artifacts.values())}"
                )
            else:
                tail = "\n".join((proc.stdout or "").splitlines()[-10:])
                entry["status"] = "failed"
                entry["error"] = (
                    f"chart_song exited with {proc.returncode}: {tail}"
                    if proc.returncode
                    else "chart_song did not publish the requested chart artifacts"
                )
                failed_count += 1
                print(
                    f"[Part {idx:0{width}d}/{len(plans):0{width}d}] FAILED "
                    f"(code={proc.returncode}, {elapsed:.1f}s) — see {log_path}"
                )
                _write_manifest(manifest_path, manifest)
                if stop_on_error:
                    raise RuntimeError(
                        f"Part {idx} failed: {entry['error']}; see {log_path}"
                    )
                continue

            _write_manifest(manifest_path, manifest)

        if split_only:
            _write_manifest(manifest_path, manifest)
            return manifest

        manifest["summary"] = {
            "total_parts": len(plans),
            "selected_parts": len(selected_parts),
            "completed_parts": completed_count,
            "failed_parts": failed_count,
            "total_elapsed_sec": round(time.perf_counter() - total_t0, 2),
            "manifest_path": str(manifest_path),
        }
        _write_manifest(manifest_path, manifest)
        return manifest
    finally:
        lock.release()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Automatically split audio files longer than 10 minutes into playable "
            "4-8 minute segments (silence-, chapter-, or tracklist-guided) and "
            "chart each segment into its own .feedpak archive."
        )
    )
    parser.add_argument("audio", type=Path, help="Input audio/media file path.")
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--artist", type=str, default="Unknown Artist")
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--min-split-minutes",
        type=float,
        default=10.0,
        help="Split audio automatically when longer than this duration (default: 10).",
    )
    parser.add_argument(
        "--target-minutes",
        type=float,
        default=6.0,
        help="Preferred segment duration in minutes (default: 6).",
    )
    parser.add_argument(
        "--min-minutes",
        type=float,
        default=4.0,
        help="Minimum segment duration when seeking silence cuts (default: 4).",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=8.0,
        help="Maximum segment duration before forcing a cut (default: 8).",
    )
    parser.add_argument(
        "--overlap-sec",
        type=float,
        default=0.0,
        help="Optional overlap in seconds on non-silence cuts (default: 0).",
    )
    parser.add_argument(
        "--fade-sec",
        type=float,
        default=0.05,
        help="Short edge fade in seconds applied only to hard fixed cuts (default: 0.05).",
    )
    parser.add_argument(
        "--split-mode",
        choices=("auto", "silence", "fixed", "chapters"),
        default="auto",
        help="Splitting strategy (default: auto).",
    )
    parser.add_argument(
        "--force-split",
        action="store_true",
        help="Split even when audio duration is at or below --min-split-minutes.",
    )
    parser.add_argument(
        "--no-subdivide-chapters",
        action="store_true",
        help="Keep chapters intact even if an individual track exceeds --max-minutes.",
    )
    parser.add_argument(
        "--timestamps",
        type=Path,
        default=None,
        help="Optional timestamp tracklist (.txt) or .cue sheet.",
    )
    parser.add_argument(
        "--silence-db",
        type=float,
        default=-35.0,
        help="Noise floor in dB for ffmpeg silencedetect (default: -35).",
    )
    parser.add_argument(
        "--min-silence-sec",
        type=float,
        default=1.2,
        help="Minimum silence duration in seconds for gap cuts (default: 1.2).",
    )
    parser.add_argument(
        "--parts",
        type=str,
        default=None,
        help="Subset of 1-indexed parts to export/chart (e.g. '1-3,7,10-12').",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Print the planned split table and JSON summary without writing files.",
    )
    parser.add_argument(
        "--split-only",
        action="store_true",
        help="Export segment WAV files and manifest without running transcription.",
    )
    parser.add_argument(
        "--recipe-input",
        type=Path,
        action="append",
        default=[],
        help="Hash a checkpoint, tokenizer or configuration file for resume. Repeat for each file.",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        default=True,
        help="Re-chart parts even if an earlier chart_report.json and .feedpak exist.",
    )
    parser.add_argument(
        "--overwrite-segments",
        action="store_true",
        help="Re-slice segment WAV files even if they already exist.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Abort immediately if any segment fails instead of continuing remaining parts.",
    )
    add_pipeline_arguments(parser)
    parser.add_argument("--looper", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--demucs", action="store_true", default=True)
    parser.add_argument("--no-demucs", dest="demucs", action="store_false")
    parser.add_argument("--separator", choices=SEPARATOR_CHOICES)
    parser.add_argument(
        "--lead-rhythm-sep", choices=("auto", "on", "off"), default="auto"
    )
    parser.add_argument("--no-yourmt3", action="store_true")
    parser.add_argument(
        "--corroborator",
        choices=("auto", "muscriptor", "yourmt3", "off"),
        default=None,
    )
    parser.add_argument(
        "--muscriptor-model",
        choices=("auto", "muscriptor_lora", "large", "medium", "small"),
        default=None,
    )
    parser.add_argument(
        "--stage1-backend", choices=("tart", "muscriptor_lora", "guitar_tab_crnn")
    )
    parser.add_argument("--vision-review", action="store_true")
    parser.add_argument("--compact-grips", action="store_true")
    parser.add_argument("--natural-chords", action="store_true")
    parser.add_argument("--simplify-impossible-clusters", action="store_true")
    parser.add_argument(
        "--melody-mode",
        choices=("adaptive", "instrument", "vocal", "spotlight"),
        default="adaptive",
    )
    parser.add_argument(
        "--force-tuning",
        type=str,
        default=None,
        help="Optional tuning lock forwarded to chart_song.py (e.g. e_standard).",
    )
    parser.add_argument(
        "--frontier-provider",
        choices=("session", *FRONTIER_PROVIDERS),
        default="session",
        help="Session keeps Frontier review pending. Explicit API selection sends numeric chart evidence.",
    )
    parser.add_argument(
        "--qa-mode",
        choices=("local", "frontier", "both", "none"),
        default=None,
        help="Stage 8-9 QA backend forwarded to chart_song.py (default: none unless local flags set).",
    )
    parser.add_argument("--deep-local-polish", action="store_true")
    parser.add_argument("--adjudicate-techniques", action="store_true")
    parser.add_argument("--vlm-url", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--jury-url", type=str, default=None)
    parser.add_argument("--sync-feedback", action="store_true")
    parser.add_argument(
        "--verify-complete",
        action="store_true",
        help="Verify all planned parts in long_audio_manifest.json have hash-verified chart artifacts.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for splitting and batch-charting long audio recordings."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    if args.frontier_provider != "session" and args.qa_mode not in ("frontier", "both"):
        parser.error("API review requires explicit --qa-mode frontier or both")
    title = args.title or args.audio.stem
    safe_dir = sanitize_filename_component(args.audio.stem, max_len=36)
    work_root = PROJECT_ROOT if (PROJECT_ROOT / "scripts").is_dir() else Path.cwd()
    work_dir = args.work_dir or (work_root / "scratch" / f"long-chart-{safe_dir}")
    if args.verify_complete:
        ok, errs = verify_manifest_complete(
            Path(work_dir) / "long_audio_manifest.json", source_path=args.audio
        )
        if ok:
            print(f"[VERIFIED] All parts complete in {work_dir}")
            return 0
        for err in errs:
            print(f"[INCOMPLETE] {err}", file=sys.stderr)
        return 1

    result = chart_long_audio(
        args.audio,
        work_dir=work_dir,
        title=title,
        artist=args.artist,
        output_dir=args.output_dir,
        split_threshold_sec=args.min_split_minutes * 60.0,
        target_segment_sec=args.target_minutes * 60.0,
        min_segment_sec=args.min_minutes * 60.0,
        max_segment_sec=args.max_minutes * 60.0,
        overlap_sec=args.overlap_sec,
        fade_sec=args.fade_sec,
        split_mode=args.split_mode,
        force_split=args.force_split,
        subdivide_long_chapters=not args.no_subdivide_chapters,
        timestamps_path=args.timestamps,
        silence_db=args.silence_db,
        min_silence_sec=args.min_silence_sec,
        parts_spec=args.parts,
        plan_only=args.plan_only,
        split_only=args.split_only,
        recipe_inputs=tuple(args.recipe_input),
        resume=args.resume,
        overwrite_segments=args.overwrite_segments,
        stop_on_error=args.stop_on_error,
        looper_mode=args.looper,
        use_demucs=args.demucs,
        separator=args.separator,
        lead_rhythm_sep=args.lead_rhythm_sep,
        use_yourmt3=not args.no_yourmt3,
        corroborator=args.corroborator,
        stage1_backend=args.stage1_backend,
        melody_mode=args.melody_mode,
        force_tuning=args.force_tuning,
        compact_grips=args.compact_grips,
        natural_chords=args.natural_chords,
        simplify_impossible_clusters=args.simplify_impossible_clusters,
        qa_mode=args.qa_mode,
        frontier_provider=args.frontier_provider,
        muscriptor_model=args.muscriptor_model,
        vision_review=args.vision_review,
        deep_local_polish=args.deep_local_polish,
        adjudicate_techniques=args.adjudicate_techniques,
        vlm_base_url=args.vlm_url,
        jury_base_url=args.jury_url,
        sync_feedback=args.sync_feedback,
        preset=args.preset,
        pipeline_config=args.pipeline_config,
        exporters=args.exporters,
    )
    print(json.dumps(result.get("summary") or result, indent=2))
    summary = result.get("summary") or {}
    return 1 if int(summary.get("failed_parts", 0)) > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
