from __future__ import annotations

from src.models.chart import STANDARD_E_TUNING
from src.models.playability import validate_string_intervals
from src.formatting.chart_serializer import serialize_arrangement

import json
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

from src.packaging.zipper import atomic_zip_archive
from src.packaging.validation import validate_package
from src.audio.admission import DEFAULT_AUDIO_LIMITS
from src.orchestration.windows_command import (
    CommandCleanupIncomplete,
    run_windows_command,
)

COMPAT_FEEDPAK_VERSION = "1.2.0"
FULL_MIX_STEM_ID = "full"
OGG_QUALITY = "5"
PREVIEW_START_SEC = 30.0
PREVIEW_DURATION_SEC = 15.0
PREVIEW_FADE_SEC = 1.5


@contextmanager
def _package_directory():
    directory = tempfile.mkdtemp(prefix="owned-package-")
    clean = True
    try:
        yield directory
    except CommandCleanupIncomplete:
        clean = False
        raise
    finally:
        if clean:
            shutil.rmtree(directory)


def _publish_ogg(command: list[str], destination: str, label: str) -> str:
    import soundfile as sf

    target = Path(destination).absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    private = Path(tempfile.mkdtemp(prefix=".ogg-", dir=target.parent))
    staged = private / "output.ogg"
    clean = True
    try:
        if os.name == "nt":
            result = run_windows_command(
                [*command, "-f", "ogg", "pipe:1"],
                stdout_path=staged,
                timeout_seconds=120,
                max_stdout_bytes=512 * 1024 * 1024,
            )
        else:
            result = subprocess.run(
                [*command, str(staged)],
                capture_output=True,
                text=True,
                timeout=120,
            )
        if result.returncode != 0 or not staged.is_file():
            raise RuntimeError(f"ffmpeg {label} failed: {result.stderr}")
        with sf.SoundFile(staged) as audio:
            DEFAULT_AUDIO_LIMITS.validate(
                audio.frames, audio.samplerate, audio.channels
            )
            if audio.format != "OGG" or audio.frames == 0:
                raise RuntimeError("ffmpeg produced no nonempty OGG output")
        with staged.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(staged, target)
        return str(target)
    except CommandCleanupIncomplete:
        clean = False
        raise
    finally:
        if clean:
            shutil.rmtree(private)


def transcode_to_ogg(src_path: str, dst_path: str, quality: str = OGG_QUALITY) -> str:
    """Transcode an audio file to OGG Vorbis via ffmpeg.

    Raises
    ------
    FileNotFoundError
        If the source file does not exist.
    RuntimeError
        If ffmpeg is unavailable or the transcode fails.
    """
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"Audio source not found: {src_path}")
    if Path(src_path).resolve() == Path(dst_path).resolve():
        raise ValueError("Source and OGG destination must be different")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to transcode stems to OGG Vorbis")
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    return _publish_ogg(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            os.path.abspath(src_path),
            "-vn",
            "-c:a",
            "libvorbis",
            "-q:a",
            str(quality),
        ],
        dst_path,
        "OGG transcode",
    )


def build_preview_clip(
    src_path: str,
    dst_path: str,
    start_sec: float = PREVIEW_START_SEC,
    duration_sec: float = PREVIEW_DURATION_SEC,
    total_duration: float = 0.0,
) -> str:
    """Cut a faded OGG preview clip from a source audio file via ffmpeg."""
    if Path(src_path).resolve() == Path(dst_path).resolve():
        raise ValueError("Source and OGG destination must be different")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to build the preview clip")
    start = start_sec
    if total_duration > 0.0 and start + duration_sec > total_duration:
        start = 0.0
    fade_out_start = max(0.0, duration_sec - PREVIEW_FADE_SEC)
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    return _publish_ogg(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{duration_sec:.3f}",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            os.path.abspath(src_path),
            "-vn",
            "-af",
            (
                f"afade=t=in:st=0:d={PREVIEW_FADE_SEC},"
                f"afade=t=out:st={fade_out_start:.3f}:d={PREVIEW_FADE_SEC}"
            ),
            "-c:a",
            "libvorbis",
            "-q:a",
            OGG_QUALITY,
        ],
        dst_path,
        "preview clip",
    )


def wire_note(
    note: dict[str, Any], *, open_string_midi: list[int] | None = None
) -> dict[str, Any] | None:
    """Preserve canonical metadata and techniques using the shared wire serializer.

    Returns None when the note cannot be represented by the canonical contract.
    Times retain their precision; bend curves use seconds from note onset.
    """
    if not isinstance(note, dict):
        return None
    try:
        return json.loads(
            serialize_arrangement([note], open_string_midi=open_string_midi)
        )["notes"][0]
    except (TypeError, ValueError):
        return None


def build_compatible_sloppak(
    output_path: str,
    title: str,
    artist: str,
    duration: float,
    arrangement_notes: list[dict[str, Any]],
    stems: dict[str, str],
    source_audio: str,
    album: str = "Unknown Album",
    year: int = 2026,
    arrangement_id: str = "lead",
    arrangement_name: str = "Lead",
    *,
    tuning: list[int] | None = None,
    capo: int = 0,
) -> str:
    """Build a player-compatible ``.sloppak`` container.

    Emits OGG Vorbis stems with ``{id, file}`` manifest mappings, the
    reserved ``full`` mixdown stem, a preview clip, a real duration, and a
    wire-shaped lead arrangement, matching the layout fee[dB]jack loads.

    Parameters
    ----------
    output_path:
        Destination ``.sloppak`` file path.
    title:
        Song title.
    artist:
        Song artist.
    duration:
        Song length in seconds.
    arrangement_notes:
        Pipeline note dicts with ``time``/``sus``/``string``/``fret`` keys.
    stems:
        Mapping of stem id to local audio file path. The derived ``backing``
        mix is excluded from the mixer layers.
    source_audio:
        Original source audio file used for the ``full`` mixdown and preview.
    album:
        Album name.
    year:
        Release year.
    arrangement_id:
        Manifest arrangement id.
    arrangement_name:
        Arrangement display name.
    tuning:
        Six semitone offsets from standard E. Defaults to standard E.
    capo:
        Capo fret. Note and slide frets are relative to the effective open strings.

    Returns
    -------
    str
        Absolute path to the created ``.sloppak`` archive.
    """
    if not os.path.isfile(source_audio):
        raise FileNotFoundError(f"Source audio not found: {source_audio}")

    offsets = [0] * 6 if tuning is None else tuning
    if (
        not isinstance(offsets, list)
        or len(offsets) != 6
        or any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or not -24 <= value <= 24
            for value in offsets
        )
        or isinstance(capo, bool)
        or not isinstance(capo, int)
        or not 0 <= capo <= 24
    ):
        raise ValueError("Expected six integer tuning offsets and an integer capo")
    offsets = list(offsets)
    pitches = [
        base + offset + capo
        for base, offset in zip(STANDARD_E_TUNING, offsets, strict=True)
    ]
    if any(not 0 <= pitch <= 127 for pitch in pitches):
        raise ValueError("Effective open-string pitches exceed the MIDI range")
    wire_notes = []
    for index, note in enumerate(arrangement_notes):
        wired = wire_note(note, open_string_midi=pitches)
        if wired is None:
            raise ValueError(f"Invalid compatibility arrangement note at index {index}")
        wire_notes.append(wired)
    validate_string_intervals(wire_notes)

    with _package_directory() as td:
        ogg_dir = os.path.join(td, "ogg")
        os.makedirs(ogg_dir, exist_ok=True)

        ordered_ids = [FULL_MIX_STEM_ID] + [
            stem_id
            for stem_id in stems
            if stem_id != FULL_MIX_STEM_ID and stem_id != "backing"
        ]
        ogg_paths: dict[str, str] = {}
        ogg_paths[FULL_MIX_STEM_ID] = transcode_to_ogg(
            source_audio, os.path.join(ogg_dir, f"{FULL_MIX_STEM_ID}.ogg")
        )
        for stem_id in ordered_ids[1:]:
            ogg_paths[stem_id] = transcode_to_ogg(
                stems[stem_id], os.path.join(ogg_dir, f"{stem_id}.ogg")
            )

        preview_path = build_preview_clip(
            source_audio,
            os.path.join(ogg_dir, "preview.ogg"),
            total_duration=duration,
        )

        arrangement = {
            "name": arrangement_name,
            "tuning": list(offsets),
            "capo": capo,
            "notes": wire_notes,
        }

        stem_entries = []
        for stem_id in ordered_ids:
            entry: dict[str, Any] = {
                "id": stem_id,
                "file": f"stems/{stem_id}.ogg",
            }
            if stem_id == "guitar":
                entry["default"] = True
            stem_entries.append(entry)

        manifest = {
            "title": title,
            "artist": artist,
            "album": album,
            "duration": round(max(0.0, float(duration)), 3),
            "stems": stem_entries,
            "arrangements": [
                {
                    "id": arrangement_id,
                    "name": arrangement_name,
                    "file": "arrangements/lead.json",
                    "tuning": list(offsets),
                    "capo": capo,
                }
            ],
            "year": int(year),
            "feedpak_version": COMPAT_FEEDPAK_VERSION,
            "preview": "stems/preview.ogg",
        }

        output_path = os.path.abspath(output_path)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with atomic_zip_archive(output_path, validator=validate_package) as zf:
            zf.writestr("manifest.yaml", yaml.safe_dump(manifest, sort_keys=False))
            zf.writestr("arrangements/lead.json", json.dumps(arrangement))
            for stem_id in ordered_ids:
                zf.write(ogg_paths[stem_id], arcname=f"stems/{stem_id}.ogg")
            zf.write(preview_path, arcname="stems/preview.ogg")

        return output_path
