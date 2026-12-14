from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from src.security.safepath import safe_join

logger = logging.getLogger(__name__)

SAFE_STEM_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_\-]+$")
DEFAULT_MAX_STEM_BYTES = 500 * 1024 * 1024  # 500 MB


class DemucsServerError(Exception):
    """Raised when the remote Demucs service violates its protocol or security boundaries."""


def _validate_and_normalize_origin(server_url: str, remote_url: str) -> str:
    """Validate that remote_url matches the server origin or resolve relative URLs."""
    server_parsed = urlparse(server_url)
    remote_parsed = urlparse(remote_url)

    if not remote_parsed.netloc:
        # Relative URL: resolve against server root
        base = f"{server_parsed.scheme}://{server_parsed.netloc}".rstrip("/")
        path = remote_url if remote_url.startswith("/") else f"/{remote_url}"
        return f"{base}{path}"

    if (
        remote_parsed.scheme != server_parsed.scheme
        or remote_parsed.netloc != server_parsed.netloc
    ):
        raise DemucsServerError(
            f"Download origin violation: remote URL '{remote_url}' does not match server '{server_url}'"
        )
    return remote_url


def _download_stems(
    client: httpx.Client,
    payload: dict[str, Any],
    output_dir: Path,
    server_url: str,
    max_stem_bytes: int = DEFAULT_MAX_STEM_BYTES,
) -> dict[str, str]:
    """Download stems securely with origin policy, size limits, and SHA-256 verification."""
    stems = payload.get("stems")
    if not isinstance(stems, dict) or not stems:
        raise DemucsServerError("Completed response is missing a non-empty stems map")

    output_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}
    created_files: list[Path] = []
    hashes = payload.get("sha256", {})

    try:
        for name, raw_url in stems.items():
            if not isinstance(name, str) or not isinstance(raw_url, str):
                raise DemucsServerError("Stem names and URLs must be strings")

            if not SAFE_STEM_NAME_PATTERN.match(name):
                raise DemucsServerError(
                    f"Stem name '{name}' contains illegal characters or path traversal elements"
                )

            download_url = _validate_and_normalize_origin(server_url, raw_url)
            parsed_path = urlparse(download_url).path
            suffix = Path(parsed_path).suffix or ".wav"
            if not suffix.startswith("."):
                suffix = f".{suffix}"

            final_destination = Path(safe_join(str(output_dir), f"{name}{suffix}"))
            temp_destination = final_destination.with_suffix(
                f"{suffix}.tmp_{os.getpid()}"
            )

            # Stream download with size and timeout controls
            hasher = hashlib.sha256()
            bytes_received = 0

            with client.stream("GET", download_url, timeout=60.0) as response:
                response.raise_for_status()
                with temp_destination.open("wb") as tmp_file:
                    for chunk in response.iter_bytes(chunk_size=65536):
                        bytes_received += len(chunk)
                        if bytes_received > max_stem_bytes:
                            raise DemucsServerError(
                                f"Stem '{name}' exceeded maximum allowed size of {max_stem_bytes} bytes"
                            )
                        hasher.update(chunk)
                        tmp_file.write(chunk)

            actual_hash = hasher.hexdigest()
            expected_hash = hashes.get(name) if isinstance(hashes, dict) else None
            if expected_hash and expected_hash != actual_hash:
                temp_destination.unlink(missing_ok=True)
                raise DemucsServerError(
                    f"Checksum mismatch for stem '{name}': expected {expected_hash}, got {actual_hash}"
                )

            # Atomic commit
            temp_destination.replace(final_destination)
            created_files.append(final_destination)
            result[name] = str(final_destination.resolve())

        return result

    except Exception:
        # Clean up any partial or uncommitted artifacts
        for p in created_files:
            p.unlink(missing_ok=True)
        # Also clean up any lingering .tmp files in output_dir
        for tmp_p in output_dir.glob(f"*.tmp_{os.getpid()}"):
            tmp_p.unlink(missing_ok=True)
        raise


def separate_stems_remote(
    server_url: str,
    audio_path: str,
    output_dir: str,
    model: str = "htdemucs_6s",
    poll_interval: float = 2.0,
    poll_timeout: float = 300.0,
    fallback_local: bool = False,
    max_stem_bytes: int = DEFAULT_MAX_STEM_BYTES,
) -> dict[str, str]:
    """Upload audio and download verified stems from a remote Demucs service."""
    source = Path(audio_path)
    if not source.is_file():
        raise FileNotFoundError(f"Input audio file not found: {audio_path}")

    try:
        with httpx.Client(timeout=30.0, follow_redirects=False) as client:
            with source.open("rb") as handle:
                response = client.post(
                    f"{server_url.rstrip('/')}/separate",
                    data={"model": model},
                    files={"file": (source.name, handle, "application/octet-stream")},
                )
            if response.status_code not in {200, 202}:
                raise DemucsServerError(
                    f"Demucs server returned status {response.status_code}"
                )
            payload = response.json()
            if response.status_code == 202:
                job_id = payload.get("job_id") or payload.get("id")
                if not isinstance(job_id, str) or not job_id:
                    raise DemucsServerError("HTTP 202 response missing job_id")
                deadline = time.monotonic() + poll_timeout
                while time.monotonic() < deadline:
                    time.sleep(poll_interval)
                    poll = client.get(f"{server_url.rstrip('/')}/status/{job_id}")
                    poll.raise_for_status()
                    payload = poll.json()
                    status = payload.get("status")
                    if status in {"completed", "finished"}:
                        break
                    if status in {"failed", "error"}:
                        raise DemucsServerError(
                            f"Remote Demucs job failed: {payload.get('error', 'unknown')}"
                        )
                else:
                    raise DemucsServerError(
                        f"Polling job {job_id} timed out after {poll_timeout}s"
                    )
            return _download_stems(
                client,
                payload,
                Path(output_dir),
                server_url=server_url,
                max_stem_bytes=max_stem_bytes,
            )
    except Exception as exc:
        logger.warning("Remote Demucs request failed: %s", exc)
        if fallback_local:
            from src.ml.demucs_runner import separate_stems

            return separate_stems(audio_path)
        if isinstance(exc, DemucsServerError):
            raise
        raise DemucsServerError(f"Remote separation failed: {exc}") from exc
