from __future__ import annotations

import ntpath
import os
import posixpath
import tempfile
import warnings
import zipfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def _sanitize_arcname(arcname: str) -> str:
    """Validate and normalize a ZIP entry path.

    Parameters
    ----------
    arcname:
        Requested archive entry path.

    Returns
    -------
    str
        A normalized POSIX-style archive entry path relative to the archive
        root.

    Raises
    ------
    ValueError
        If the entry path is absolute or would traverse outside the archive
        root.
    """
    normalized = arcname.replace("\\", "/")
    drive, _ = ntpath.splitdrive(arcname)

    if drive or normalized.startswith("/") or "\x00" in normalized:
        raise ValueError("Archive entry paths must be relative to the archive root")

    normalized = posixpath.normpath(normalized)

    if normalized in {"", ".", ".."} or normalized.startswith("../"):
        raise ValueError("Archive entry paths must be relative to the archive root")

    return normalized


def _validate_member_names(names: Sequence[str]) -> list[str]:
    normalized = [_sanitize_arcname(name) for name in names]
    seen: set[str] = set()
    for name in normalized:
        key = name.casefold()
        if key in seen:
            raise ValueError(f"Duplicate normalized archive entry: {name}")
        seen.add(key)
    for name in seen:
        parent = posixpath.dirname(name)
        while parent:
            if parent in seen:
                raise ValueError(f"Archive entry is also a parent directory: {parent}")
            parent = posixpath.dirname(parent)
    return normalized


@contextmanager
def atomic_zip_archive(
    output_path: str, *, validator: Callable[[zipfile.ZipFile], None] | None = None
) -> Iterator[zipfile.ZipFile]:
    """Publish a closed, CRC-checked ZIP with one atomic sibling-file replacement.

    Failures preserve the previous destination and remove only this writer's
    temporary file. This does not provide distributed ownership fencing or
    semantic FeedPak qualification. Abrupt process death can leave a temporary
    file, but cannot expose it under the destination name before replacement.
    """
    destination = Path(output_path).absolute()
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w+b") as handle:
            with zipfile.ZipFile(
                handle, "w", compression=zipfile.ZIP_STORED
            ) as archive:
                yield archive
            handle.flush()
            os.fsync(handle.fileno())
            handle.seek(0)
            with zipfile.ZipFile(handle, "r") as archive:
                _validate_member_names(archive.namelist())
                if validator is not None:
                    validator(archive)
                invalid = archive.testzip()
                if invalid is not None:
                    raise ValueError(f"Corrupted archive entry: {invalid}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def create_feedpak(
    output_path: str,
    manifest_str: str,
    json_files: dict[str, str],
    stem_files: dict[str, str],
    manifest_json_str: str | None = None,
) -> None:
    """Create an unencrypted FeedPak (.feedpak) ZIP archive conforming to feedpak-spec.

    Parameters
    ----------
    output_path:
        File path where the ``.feedpak`` ZIP will be saved.
    manifest_str:
        YAML string content for ``manifest.yaml``.
    json_files:
        Mapping of archive entry paths (for example,
        ``"arrangements/lead.json"``) to JSON string contents.
    stem_files:
        Mapping of archive entry paths (for example, ``"stems/guitar.ogg"``)
        to local stem file paths.
    manifest_json_str:
        Optional JSON string content for ``manifest.json`` (dual manifest support).
    """
    normalized = _validate_member_names(
        ["manifest.yaml", "manifest.json", *json_files, *stem_files]
    )
    json_names = normalized[2 : 2 + len(json_files)]
    stem_names = normalized[2 + len(json_files) :]
    for local_path in stem_files.values():
        if not Path(local_path).is_file():
            raise FileNotFoundError(f"Stem source is not a file: {local_path}")

    from src.packaging.validation import validate_package

    with atomic_zip_archive(output_path, validator=validate_package) as zf:
        zf.writestr("manifest.yaml", manifest_str)
        if manifest_json_str is not None:
            zf.writestr("manifest.json", manifest_json_str)

        for arcname, json_content in zip(json_names, json_files.values(), strict=True):
            zf.writestr(arcname, json_content)

        for arcname, local_path in zip(stem_names, stem_files.values(), strict=True):
            zf.write(local_path, arcname=arcname)


def create_preview_clip(
    audio_data: Any,
    sample_rate: int,
    output_path: str,
    start_sec: float = 30.0,
    duration_sec: float = 15.0,
    fade_in_sec: float = 1.5,
    fade_out_sec: float = 2.0,
    fade_shape: str = "equal_power",
) -> str:
    """Trim a 15-second audio preview clip with fade-in and fade-out.

    Parameters
    ----------
    audio_data:
        Audio array of shape (samples,) or (samples, channels) or (channels, samples).
    sample_rate:
        Sampling rate in Hz.
    output_path:
        Destination file path for preview clip (e.g., stems/preview.ogg or .wav).
    start_sec:
        Start offset in seconds (default: 30.0s).
    duration_sec:
        Clip duration in seconds (default: 15.0s).
    fade_in_sec:
        Fade-in duration in seconds (default: 1.5s).
    fade_out_sec:
        Fade-out duration in seconds (default: 2.0s).
    fade_shape:
        Fade curve profile: ``"equal_power"`` (sinusoidal) or ``"linear"`` (default: ``"equal_power"``).

    Returns
    -------
    str
        Absolute path to created preview clip.
    """
    import os

    import numpy as np
    import soundfile as sf

    arr = np.asarray(audio_data, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] < arr.shape[1]:
        arr = arr.T

    total_samples = len(arr)
    start_sample = int(start_sec * sample_rate)
    if start_sample >= total_samples:
        start_sample = 0

    end_sample = min(start_sample + int(duration_sec * sample_rate), total_samples)
    clip = np.copy(arr[start_sample:end_sample])
    clip_length = len(clip)

    if clip_length == 0:
        raise ValueError("Audio clip length is zero.")

    # Calculate fade-in curve
    fade_in_samples = min(int(fade_in_sec * sample_rate), clip_length)
    if fade_in_samples > 0:
        if fade_shape == "equal_power":
            fade_in_curve = np.sin(
                np.linspace(0.0, np.pi / 2.0, fade_in_samples, dtype=np.float32)
            )
        else:
            fade_in_curve = np.linspace(0.0, 1.0, fade_in_samples, dtype=np.float32)

        if clip.ndim == 2:
            fade_in_curve = fade_in_curve[:, np.newaxis]
        clip[:fade_in_samples] *= fade_in_curve

    # Calculate fade-out curve
    fade_out_samples = min(int(fade_out_sec * sample_rate), clip_length)
    if fade_out_samples > 0:
        if fade_shape == "equal_power":
            fade_out_curve = np.cos(
                np.linspace(0.0, np.pi / 2.0, fade_out_samples, dtype=np.float32)
            )
        else:
            fade_out_curve = np.linspace(1.0, 0.0, fade_out_samples, dtype=np.float32)

        if clip.ndim == 2:
            fade_out_curve = fade_out_curve[:, np.newaxis]
        clip[-fade_out_samples:] *= fade_out_curve

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    sf.write(output_path, clip, sample_rate)
    return os.path.abspath(output_path)


def create_sloppak(
    output_path: str,
    manifest_str: str,
    json_files: dict[str, str],
    stem_files: dict[str, str],
    manifest_json_str: str | None = None,
) -> None:
    """Create a FeedPak through the deprecated Sloppak compatibility API."""
    warnings.warn(
        "create_sloppak() is deprecated; use create_feedpak() and a .feedpak path",
        DeprecationWarning,
        stacklevel=2,
    )
    create_feedpak(
        output_path,
        manifest_str,
        json_files,
        stem_files,
        manifest_json_str=manifest_json_str,
    )
