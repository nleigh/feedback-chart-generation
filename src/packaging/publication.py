from __future__ import annotations
import hashlib
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile


def publish_new(staged: Path, target: Path) -> None:
    """Publish on the same filesystem without replacing an existing file."""
    if os.name == "nt":
        staged.rename(target)
    else:
        os.link(staged, target)


def _digest(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def publish_feedpak(
    source: Path, target: Path, *, expected_sha256: str | None = None
) -> Path:
    """Stage a verified copy, accepting an existing byte-identical revision."""
    digest = _digest(source)
    if expected_sha256 is not None and digest.hex() != expected_sha256:
        raise ValueError("FeedPak changed since review")
    if target.is_symlink():
        raise FileExistsError(f"Different FeedPak already exists: {target}")
    if target.is_file():
        if _digest(target) != digest:
            raise FileExistsError(f"Different FeedPak already exists: {target}")
        return target
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        stage = Path(temp.name)
    try:
        shutil.copyfile(source, stage)
        if _digest(stage) != digest:
            raise ValueError("FeedPak changed during publication")
        try:
            publish_new(stage, target)
        except FileExistsError:
            if target.is_symlink() or _digest(target) != digest:
                raise FileExistsError(
                    f"Different FeedPak already exists: {target}"
                ) from None
        if target.is_symlink() or _digest(target) != digest:
            raise ValueError("FeedPak changed after publication")
        return target
    finally:
        stage.unlink(missing_ok=True)


def deliver_chart(source: Path, status: dict, library: Path) -> Path:
    """Publish an explicit draft or the exact revision cleared for playtesting."""
    expected = None
    if status.get("mode") != "none":
        expected = status.get("feedpak_sha256")
        if (
            not expected
            or status.get("completed") is not True
            or status.get("verdict") != "playtest"
        ):
            raise ValueError(
                "Requested review has not cleared this FeedPak for playtesting"
            )
    if not library.is_dir():
        raise FileNotFoundError("FeedBack library unavailable")
    return publish_feedpak(source, library / source.name, expected_sha256=expected)


def deliver_reviewed_chart(package: Path, work_dir: Path) -> Path:
    """Verify the recorded review against the package before explicit publication."""
    import json
    from src.pipeline.chart_long_audio_cli import _review_errors

    report = json.loads((work_dir / "chart_report.json").read_bytes())
    status = report.get("qa_completion") or {}
    if status.get("mode") not in ("frontier", "both"):
        raise ValueError("Expected a Frontier review")
    errors = _review_errors(report, {"feedpak_sha256": _digest(package).hex()})
    if errors:
        raise ValueError("; ".join(errors))
    library = Path(
        os.environ.get("FEEDBACK_LIBRARY_DIR")
        or Path.home() / ".local/share/feedback/library"
    )
    return deliver_chart(package, status, library)
