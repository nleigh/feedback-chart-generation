from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import logging
from pathlib import Path

from src.security.safepath import safe_join

logger = logging.getLogger(__name__)


@dataclass
class BatchItemResult:
    """Outcome of crawling/processing an individual archive."""

    source_path: str
    sha256: str = ""
    status: str = "pending"  # "discovered", "duplicate", "error"
    error: str | None = None


@dataclass
class BatchCrawlResult:
    """Structured report of a batch crawler run."""

    total_scanned: int = 0
    unique_discovered: int = 0
    duplicates_skipped: int = 0
    errors_encountered: int = 0
    items: list[BatchItemResult] = field(default_factory=list)
    sha256_map: dict[str, str] = field(
        default_factory=dict
    )  # sha256 -> canonical source_path


def compute_file_sha256(path: str | Path, chunk_size: int = 65536) -> str:
    """Compute the SHA-256 hash of a file using buffered streaming."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus"}


def find_audio_files(directory: str) -> list[str]:
    """Recursively search a directory for supported audio files.

    Args:
        directory: The root directory string to search.

    Returns:
        A list of absolute string paths to the found audio files.
    """
    root_path = Path(directory)
    if not root_path.exists() or not root_path.is_dir():
        return []

    return [
        str(p.resolve())
        for p in root_path.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    ]


def crawl_and_deduplicate(directory: str) -> BatchCrawlResult:
    """Scan directory and deduplicate audio files by verified content SHA-256.

    Args:
        directory: Directory to crawl.

    Returns:
        BatchCrawlResult containing structured discovery and deduplication results.
    """
    result = BatchCrawlResult()
    audio_paths = find_audio_files(directory)
    result.total_scanned = len(audio_paths)

    for path_str in audio_paths:
        try:
            sha = compute_file_sha256(path_str)
            if sha in result.sha256_map:
                result.duplicates_skipped += 1
                result.items.append(
                    BatchItemResult(
                        source_path=path_str,
                        sha256=sha,
                        status="duplicate",
                    )
                )
            else:
                result.unique_discovered += 1
                result.sha256_map[sha] = path_str
                result.items.append(
                    BatchItemResult(
                        source_path=path_str,
                        sha256=sha,
                        status="discovered",
                    )
                )
        except Exception as exc:
            result.errors_encountered += 1
            result.items.append(
                BatchItemResult(
                    source_path=path_str,
                    status="error",
                    error=str(exc),
                )
            )

    return result


def allocate_atomic_output_path(
    output_dir: str | Path, source_name: str, content_sha256: str
) -> Path:
    """Generate collision-resistant atomic destination path for a processed artifact.

    Args:
        output_dir: Destination base directory.
        source_name: Original file base name.
        content_sha256: Verified content hash.

    Returns:
        Safely joined, verified destination Path.
    """
    safe_stem = Path(source_name).stem.replace(" ", "_")
    short_hash = content_sha256[:12]
    filename = f"{safe_stem}_{short_hash}.feedpak"
    resolved_str = safe_join(str(output_dir), filename)
    return Path(resolved_str)
