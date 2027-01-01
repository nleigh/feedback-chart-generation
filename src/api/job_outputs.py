"""Verify Studio output checkpoints and their matching export diagnostics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.models.job import JobState, JobStatus
from src.utils.hashing import file_sha256


def _formats(artifact: Path) -> dict[str, Path]:
    return {
        "gp5": artifact.with_suffix(".gp5"),
        "musicxml": artifact.parent / "specialist" / "lead_tab.musicxml",
    }


def checkpoint_exports(output: Path, state: JobState, result: dict[str, Any]) -> None:
    """Record the validated worker output and pair each report with its score."""
    artifact = Path(result["feedpak"]).resolve(strict=True)
    if artifact.parent != output or artifact.suffix != ".feedpak":
        raise ValueError("Unexpected job artifact")
    diagnostics = result.get("export_diagnostics", {})
    exports = {
        "gp5": result.get("exports", {}).get("gp5"),
        "musicxml": result.get("musicxml"),
    }
    for kind, candidate in _formats(artifact).items():
        report = diagnostics.get(kind, {}).get("interchange")
        path = exports[kind]
        if path is None and report is None:
            continue
        if (
            not path
            or Path(path).resolve(strict=True) != candidate
            or candidate.resolve() != candidate
        ):
            raise ValueError(f"Invalid {kind} export path")
        digest = file_sha256(candidate)
        state.export_sha256[kind] = digest
        if report is None:
            continue
        if report.get(f"{kind}_sha256") != digest:
            raise ValueError(f"{kind} report does not match the export")
        data = json.dumps(report, allow_nan=False).encode()
        with (output / f"{kind}-interchange.json").open("xb") as handle:
            handle.write(data)
        state.interchange_sha256[kind] = hashlib.sha256(data).hexdigest()
    state.artifact_sha256 = file_sha256(artifact)
    state.artifact_path = str(artifact)


def verified_formats(root: Path, state: JobState, artifact: Path) -> dict[str, Path]:
    """List available exports, supporting older jobs without output digests."""
    if artifact.parent != root / state.job_id:
        return {}
    available = {}
    for kind, path in _formats(artifact).items():
        try:
            if (
                path.is_file()
                and path.resolve() == path
                and (
                    not state.artifact_sha256
                    or (
                        kind in state.export_sha256
                        and file_sha256(path) == state.export_sha256[kind]
                    )
                )
            ):
                available[kind] = path
        except (OSError, RuntimeError):
            continue
    return available


def conversion_report(
    root: Path, state: JobState, formats: dict[str, Path], kind: str
) -> dict[str, object] | None:
    """Return only the original conversion evidence for a verified score."""
    digest = state.interchange_sha256.get(kind)
    if not digest or kind not in formats:
        return None
    path = root / state.job_id / f"{kind}-interchange.json"
    try:
        if path.resolve() != path:
            return None
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            return None
        report = json.loads(data)
        if (
            isinstance(report, dict)
            and report.get(f"{kind}_sha256") == state.export_sha256[kind]
        ):
            return report
    except (OSError, ValueError, RuntimeError):
        return None
    return None


def recover_outputs(root: Path, state: JobState) -> bool:
    """Accept a completed worker checkpoint only when all outputs still match."""
    if (
        state.status != JobStatus.PROCESSING
        or state.stage != "exports_verified"
        or state.cleanup_required
        or state.cancellation_pending
        or not state.artifact_path
        or not state.artifact_sha256
    ):
        return False
    artifact = Path(state.artifact_path)
    try:
        if (
            artifact.parent != root / state.job_id
            or artifact.suffix != ".feedpak"
            or artifact.resolve() != artifact
            or file_sha256(artifact) != state.artifact_sha256
        ):
            return False
        formats = verified_formats(root, state, artifact)
        return formats.keys() == state.export_sha256.keys() and all(
            conversion_report(root, state, formats, kind) is not None
            for kind in state.interchange_sha256
        )
    except (OSError, ValueError, RuntimeError):
        return False
