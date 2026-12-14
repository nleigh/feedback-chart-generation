"""Specialist playback stage helpers."""

from __future__ import annotations

import subprocess
from pathlib import Path

import soundfile as sf

from src.audio.long_audio_splitter import FFMPEG_FALLBACK


def _encode_ogg(wav_path: Path, ogg_path: Path, *, quality: int = 5) -> None:
    ffmpeg = str(FFMPEG_FALLBACK) if FFMPEG_FALLBACK.is_file() else "ffmpeg"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(wav_path),
            "-c:a",
            "libvorbis",
            "-q:a",
            str(quality),
            str(ogg_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _make_preview(wav_path: Path, ogg_path: Path, duration: float) -> None:
    from src.audio.loudness_lufs import select_preview_window

    ffmpeg = str(FFMPEG_FALLBACK) if FFMPEG_FALLBACK.is_file() else "ffmpeg"
    clip_len = min(25.0, max(5.0, duration))
    try:
        audio_data, audio_sr = sf.read(str(wav_path), dtype="float32")
        start = select_preview_window(audio_data, int(audio_sr), clip_len=clip_len)
    except Exception:
        start = min(max(0.0, duration * 0.25), max(0.0, duration - 25.0))
    clip_len = min(25.0, max(5.0, duration - start))
    fade_out = max(0.5, clip_len - 1.5)
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-ss",
            f"{start:.2f}",
            "-t",
            f"{clip_len:.2f}",
            "-i",
            str(wav_path),
            "-af",
            f"afade=t=in:st=0:d=1.0,afade=t=out:st={fade_out:.2f}:d=1.5",
            "-c:a",
            "libvorbis",
            "-q:a",
            "4",
            str(ogg_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
