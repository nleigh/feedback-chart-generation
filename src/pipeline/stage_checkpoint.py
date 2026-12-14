from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
import shutil
import tempfile

STAGES: list[str] = [
    "ingest",
    "demucs",
    "crnn",
    "whisperx",
    "basic_pitch",
    "qa",
    "packaging",
]

MANIFEST_NAME = "stages.json"


def _manifest_path(job_output_dir: str | Path) -> Path:
    return Path(job_output_dir) / MANIFEST_NAME


def read_stages(job_output_dir: str | Path) -> dict[str, dict[str, object]]:
    """Return the recorded stage entries for one job output directory."""
    path = _manifest_path(job_output_dir)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}
    stages = payload.get("stages", {})
    return stages if isinstance(stages, dict) else {}


def completed_stages(job_output_dir: str | Path) -> list[str]:
    """Return recorded stages in canonical pipeline order."""
    recorded = read_stages(job_output_dir)
    return [
        stage
        for stage in STAGES
        if isinstance(recorded.get(stage), dict)
        and recorded[stage].get("status") == "done"
    ]


def record_stage(
    job_output_dir: str | Path,
    stage: str,
    files: dict[str, str] | None = None,
    meta: dict[str, object] | None = None,
) -> dict[str, object]:
    """Mark one stage done and persist the manifest atomically."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage: {stage}")
    directory = Path(job_output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {"stages": read_stages(directory)}
    entry: dict[str, object] = {
        "status": "done",
        "at": datetime.now(UTC).isoformat(),
        "files": dict(files or {}),
        "meta": dict(meta or {}),
    }
    manifest["stages"][stage] = entry
    path = _manifest_path(directory)
    fd, temporary_name = tempfile.mkstemp(
        prefix=".stages.", suffix=".tmp", dir=str(directory)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        temporary = Path(temporary_name)
        if temporary.exists():
            temporary.unlink()
    return entry


def clear_from(job_output_dir: str | Path, stage: str) -> list[str]:
    """Drop one stage and every later stage from the manifest."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage: {stage}")
    recorded = read_stages(job_output_dir)
    dropped = [name for name in STAGES[STAGES.index(stage) :] if name in recorded]
    for name in dropped:
        del recorded[name]
    path = _manifest_path(job_output_dir)
    if path.is_file():
        path.write_text(json.dumps({"stages": recorded}, indent=2), encoding="utf-8")
    return dropped


def persist_file(
    job_output_dir: str | Path, src_path: str | Path, subdir: str = "stems"
) -> str:
    """Copy one artifact into the job directory so it survives replay."""
    src = Path(src_path)
    if not src.is_file():
        raise FileNotFoundError(f"Checkpoint source is missing: {src}")
    destination = Path(job_output_dir) / subdir / src.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != destination.resolve():
        shutil.copy2(src, destination)
    return str(destination.resolve())
