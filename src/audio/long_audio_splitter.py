"""Streaming long-audio inspection, silence/chapter planning, and ffmpeg segmentation."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Literal

from src.orchestration.owned_directory import owned_directory
from src.orchestration.windows_command import run_owned_command

_FEEDBACK_BIN = (
    Path(os.environ.get("ProgramFiles", ""))
    / "feedback"
    / "current"
    / "resources"
    / "bin"
)
FFMPEG_FALLBACK = _FEEDBACK_BIN / "ffmpeg.exe"
FFPROBE_FALLBACK = _FEEDBACK_BIN / "ffprobe.exe"

MAX_SONG_SECONDS = 600
DEFAULT_SPLIT_THRESHOLD_SEC = float(MAX_SONG_SECONDS)
DEFAULT_TARGET_SEGMENT_SEC = 360.0
DEFAULT_MIN_SEGMENT_SEC = 240.0
DEFAULT_MAX_SEGMENT_SEC = 480.0

SplitMode = Literal["auto", "silence", "fixed", "chapters"]

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)")
_SILENCE_END_RE = re.compile(
    r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)\s*\|\s*silence_duration:\s*([0-9]+(?:\.[0-9]+)?)"
)
_TIMESTAMP_TOKEN_RE = re.compile(
    r"(?<!\d)(?:\[|\()?(\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?)(?:\]|\))?(?!\d)"
)
_CUE_TRACK_RE = re.compile(r"^\s*TRACK\s+(\d+)\s+AUDIO\b", re.IGNORECASE)
_CUE_TITLE_RE = re.compile(r'^\s*TITLE\s+"?([^"\r\n]+?)"?\s*$', re.IGNORECASE)
_CUE_INDEX_RE = re.compile(
    r"^\s*INDEX\s+01\s+(\d{1,3}):(\d{2}):(\d{2})\s*$", re.IGNORECASE
)


@dataclass(frozen=True)
class ChapterMarker:
    """One named track or chapter interval inside a long audio file."""

    start_sec: float
    end_sec: float
    title: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize chapter marker to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class SilenceSpan:
    """One detected low-energy silence interval from streaming ffmpeg analysis."""

    start_sec: float
    end_sec: float
    duration_sec: float

    @property
    def midpoint_sec(self) -> float:
        """Return the temporal midpoint of this silence interval."""
        return 0.5 * (self.start_sec + self.end_sec)

    def to_dict(self) -> dict[str, Any]:
        """Serialize silence span to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class AudioMediaInfo:
    """Container and stream metadata probed without decoding the full waveform."""

    path: Path
    duration_sec: float
    sample_rate: int
    channels: int
    format_name: str
    chapters: tuple[ChapterMarker, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize probed media metadata to a JSON-compatible dictionary."""
        return {
            "path": str(self.path),
            "duration_sec": round(self.duration_sec, 3),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "format_name": self.format_name,
            "chapters": [chapter.to_dict() for chapter in self.chapters],
        }


@dataclass(frozen=True)
class AudioSegmentPlan:
    """Planned time slice of a long audio file destined for independent charting."""

    index: int
    total_parts: int
    start_sec: float
    end_sec: float
    duration_sec: float
    title: str
    split_reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize segment plan to a JSON-compatible dictionary."""
        return {
            "index": self.index,
            "total_parts": self.total_parts,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "duration_sec": round(self.duration_sec, 3),
            "title": self.title,
            "split_reason": self.split_reason,
        }


@dataclass(frozen=True)
class ExportedSegment:
    """One materialized segment WAV ready to feed into chart_song.py."""

    plan: AudioSegmentPlan
    audio_path: Path
    sample_rate: int
    channels: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize exported segment record to a JSON-compatible dictionary."""
        return {
            **self.plan.to_dict(),
            "audio_path": str(self.audio_path),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
        }


def sanitize_filename_component(name: str, *, max_len: int = 120) -> str:
    """Return a cross-platform Windows-safe filename stem component."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(name))
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" .")
    return cleaned or "untitled"


def format_timestamp(seconds: float) -> str:
    """Format a non-negative second offset as ``MM:SS`` or ``H:MM:SS``."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_compact_timestamp(seconds: float) -> str:
    """Format a second offset for filenames such as ``01h12m05s`` or ``06m00s``."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}h{minutes:02d}m{secs:02d}s"
    return f"{minutes:02d}m{secs:02d}s"


def find_ffmpeg() -> str:
    """Locate the ``ffmpeg`` executable on PATH or inside the FeedBack install."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    if os.environ.get("ProgramFiles") and FFMPEG_FALLBACK.is_file():
        return str(FFMPEG_FALLBACK)
    raise FileNotFoundError(
        "ffmpeg executable not found on PATH or in FeedBack resources."
    )


def find_ffprobe() -> str | None:
    """Locate the ``ffprobe`` executable if installed, or return ``None``."""
    found = shutil.which("ffprobe")
    if found:
        return found
    if os.environ.get("ProgramFiles") and FFPROBE_FALLBACK.is_file():
        return str(FFPROBE_FALLBACK)
    return None


def _decoder_command() -> list[str]:
    return [
        find_ffmpeg(),
        "-nostdin",
        "-nostats",
        "-progress",
        "pipe:1",
        "-hide_banner",
    ]


def _media_command(
    command: list[str],
    *,
    timeout: float,
    cancelled: threading.Event | None,
    stall_seconds: float | None = None,
) -> str:
    """Capture a bounded probe or FFmpeg log and supervise its media clock."""
    with owned_directory(prefix="audio-command-") as folder:
        log = Path(folder) / "output"
        last_advance = time.monotonic()
        last_poll = last_advance
        position = -1

        def check_progress() -> None:
            nonlocal last_advance, last_poll, position
            now = time.monotonic()
            if stall_seconds is None or now - last_poll < 0.1:
                return
            last_poll = now
            if log.is_file():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 8192))
                    for match in re.finditer(
                        rb"(?m)^out_time_us=(\d+)\r?\n", stream.read(8192)
                    ):
                        if (clock := int(match[1])) > position:
                            position = clock
                            last_advance = now
            if now - last_advance >= stall_seconds:
                raise subprocess.TimeoutExpired(
                    command, stall_seconds, stderr="FFmpeg media clock stalled"
                )

        decode = stall_seconds is not None
        result = run_owned_command(
            command,
            timeout_seconds=timeout,
            stdout_path=log,
            max_stdout_bytes=16 * 1024 * 1024,
            cancelled=cancelled,
            merge_stderr=decode,
            check_progress=check_progress if decode else None,
        )
        output = log.read_text(encoding="utf-8", errors="replace")
        if result.returncode:
            raise subprocess.CalledProcessError(
                result.returncode, command, stderr=result.stderr or output[-65536:]
            )
        return output


def probe_audio_media(
    audio_path: Path, *, cancelled: threading.Event | None = None
) -> AudioMediaInfo:
    """Probe duration, stream parameters, and embedded chapters without decoding audio."""
    resolved = Path(audio_path).resolve(strict=True)
    ffprobe = find_ffprobe()
    if ffprobe is not None:
        try:
            output = _media_command(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-print_format",
                    "json",
                    "-show_format",
                    "-show_streams",
                    "-show_chapters",
                    str(resolved),
                ],
                timeout=30,
                cancelled=cancelled,
            )
        except subprocess.CalledProcessError as exc:
            raise ValueError(
                "Cannot probe audio. Export a seekable WAV and retry chart-long."
            ) from exc
        payload = json.loads(output or "{}")
        streams = payload.get("streams") or []
        audio_stream = next(
            (s for s in streams if s.get("codec_type") == "audio"),
            streams[0] if streams else {},
        )
        fmt = payload.get("format") or {}
        duration = 0.0
        for raw in (fmt.get("duration"), audio_stream.get("duration")):
            if raw is None:
                continue
            try:
                duration = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(duration) and duration > 0:
                break
        sample_rate = int(audio_stream.get("sample_rate") or 44100)
        channels = int(audio_stream.get("channels") or 2)
        format_name = str(fmt.get("format_name") or resolved.suffix.lstrip("."))

        chapters: list[ChapterMarker] = []
        for idx, raw_ch in enumerate(payload.get("chapters") or [], start=1):
            try:
                c_start = max(0.0, float(raw_ch.get("start_time", 0.0)))
                c_end = min(duration, float(raw_ch.get("end_time", duration)))
            except (TypeError, ValueError):
                continue
            if c_end - c_start <= 0.5:
                continue
            tags = raw_ch.get("tags") or {}
            c_title = str(tags.get("title") or f"Chapter {idx}").strip()
            chapters.append(
                ChapterMarker(start_sec=c_start, end_sec=c_end, title=c_title)
            )
        chapters.sort(key=lambda c: c.start_sec)
        if duration > 0.0 and math.isfinite(duration):
            return AudioMediaInfo(
                path=resolved,
                duration_sec=duration,
                sample_rate=sample_rate,
                channels=channels,
                format_name=format_name,
                chapters=tuple(chapters),
            )

    import soundfile as sf

    recovery = "Unknown audio duration. Export a seekable WAV and retry chart-long."
    try:
        info = sf.info(str(resolved))
    except (sf.SoundFileError, TypeError, ValueError) as exc:
        raise ValueError(recovery) from exc
    if info.duration <= 0.0 or not math.isfinite(info.duration):
        raise ValueError(recovery)
    return AudioMediaInfo(
        path=resolved,
        duration_sec=float(info.duration),
        sample_rate=int(info.samplerate),
        channels=int(info.channels),
        format_name=str(info.format),
        chapters=(),
    )


def _parse_timestamp_token(token: str) -> float:
    parts = token.split(":")
    if len(parts) == 2:
        minutes, secs = int(parts[0]), float(parts[1])
        return minutes * 60.0 + secs
    if len(parts) == 3:
        hours, minutes, secs = int(parts[0]), int(parts[1]), float(parts[2])
        return hours * 3600.0 + minutes * 60.0 + secs
    raise ValueError(f"Unsupported timestamp format: {token!r}")


def _finalize_chapters(
    raw_starts: list[tuple[float, str]], total_duration_sec: float
) -> list[ChapterMarker]:
    if not raw_starts:
        return []
    ordered = sorted(raw_starts, key=lambda item: item[0])
    deduped: list[tuple[float, str]] = []
    for start_sec, title in ordered:
        if start_sec < 0.0 or start_sec >= total_duration_sec - 1.0:
            continue
        if deduped and abs(start_sec - deduped[-1][0]) < 0.5:
            continue
        deduped.append((start_sec, title))
    markers: list[ChapterMarker] = []
    for idx, (start_sec, title) in enumerate(deduped):
        end_sec = (
            deduped[idx + 1][0] if idx + 1 < len(deduped) else float(total_duration_sec)
        )
        if end_sec - start_sec >= 1.0:
            markers.append(
                ChapterMarker(
                    start_sec=round(start_sec, 3),
                    end_sec=round(end_sec, 3),
                    title=title or f"Track {idx + 1}",
                )
            )
    return markers


def parse_timestamps_text(text: str, total_duration_sec: float) -> list[ChapterMarker]:
    """Parse a plain text timestamp tracklist or CUE sheet into chapter markers."""
    lines = text.splitlines()
    is_cue = any(_CUE_TRACK_RE.match(line) for line in lines) and any(
        _CUE_INDEX_RE.match(line) for line in lines
    )
    if is_cue:
        cue_entries: list[tuple[float, str]] = []
        in_track = False
        cur_num = 0
        cur_title = ""
        for line in lines:
            track_m = _CUE_TRACK_RE.match(line)
            if track_m:
                in_track = True
                cur_num = int(track_m.group(1))
                cur_title = ""
                continue
            if not in_track:
                continue
            title_m = _CUE_TITLE_RE.match(line)
            if title_m:
                cur_title = title_m.group(1).strip()
                continue
            idx_m = _CUE_INDEX_RE.match(line)
            if idx_m:
                mins = int(idx_m.group(1))
                secs = int(idx_m.group(2))
                frames = int(idx_m.group(3))
                start_sec = mins * 60.0 + secs + (frames / 75.0)
                cue_entries.append((start_sec, cur_title or f"Track {cur_num:02d}"))
                in_track = False
        return _finalize_chapters(cue_entries, total_duration_sec)

    entries: list[tuple[float, str]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _TIMESTAMP_TOKEN_RE.search(stripped)
        if match is None:
            continue
        start_sec = _parse_timestamp_token(match.group(1))
        before = stripped[: match.start()].strip(" -–—|:\t")
        after = stripped[match.end() :].strip(" -–—|:\t")
        title = after or before or f"Track {len(entries) + 1}"
        entries.append((start_sec, title))
    return _finalize_chapters(entries, total_duration_sec)


def parse_timestamps_file(path: Path, total_duration_sec: float) -> list[ChapterMarker]:
    """Read and parse a plain-text timestamp tracklist or CUE sheet file."""
    content = Path(path).read_text(encoding="utf-8-sig")
    return parse_timestamps_text(content, total_duration_sec)


def parse_silencedetect_output(
    stderr_text: str, total_duration_sec: float | None = None
) -> list[SilenceSpan]:
    """Extract ordered silence spans from ``ffmpeg -af silencedetect`` stderr logs."""
    spans: list[SilenceSpan] = []
    pending_start: float | None = None
    for line in stderr_text.splitlines():
        end_m = _SILENCE_END_RE.search(line)
        if end_m:
            end_sec = float(end_m.group(1))
            dur_sec = float(end_m.group(2))
            start_sec = (
                pending_start
                if pending_start is not None
                else max(0.0, end_sec - dur_sec)
            )
            pending_start = None
            if end_sec > start_sec:
                spans.append(
                    SilenceSpan(
                        start_sec=round(start_sec, 4),
                        end_sec=round(end_sec, 4),
                        duration_sec=round(end_sec - start_sec, 4),
                    )
                )
            continue
        start_m = _SILENCE_START_RE.search(line)
        if start_m:
            pending_start = float(start_m.group(1))

    if (
        pending_start is not None
        and total_duration_sec is not None
        and total_duration_sec > pending_start
    ):
        spans.append(
            SilenceSpan(
                start_sec=round(pending_start, 4),
                end_sec=round(total_duration_sec, 4),
                duration_sec=round(total_duration_sec - pending_start, 4),
            )
        )
    spans.sort(key=lambda s: s.start_sec)
    return spans


def detect_silences(
    audio_path: Path,
    *,
    noise_db: float = -35.0,
    min_silence_sec: float = 1.2,
    total_duration_sec: float | None = None,
    cancelled: threading.Event | None = None,
) -> list[SilenceSpan]:
    """Detect quiet gaps in an audio file via streaming ffmpeg ``silencedetect``."""
    filter_expr = f"silencedetect=noise={noise_db:.1f}dB:d={min_silence_sec:.3f}"
    output = _media_command(
        [
            *_decoder_command(),
            "-i",
            str(Path(audio_path).resolve(strict=True)),
            "-vn",
            "-af",
            filter_expr,
            "-f",
            "null",
            "-",
        ],
        timeout=3600,
        stall_seconds=60,
        cancelled=cancelled,
    )
    return parse_silencedetect_output(output, total_duration_sec=total_duration_sec)


def _plan_interval_bounds(
    interval_start: float,
    interval_end: float,
    *,
    target_sec: float,
    min_sec: float,
    max_sec: float,
    overlap_sec: float,
    use_silences: bool,
    silences: Sequence[SilenceSpan],
) -> list[tuple[float, float, str]]:
    span = interval_end - interval_start
    if span <= max_sec + 1e-6:
        return [(interval_start, interval_end, "single_interval")]

    cuts: list[tuple[float, str]] = []
    cursor = interval_start
    min_tail = min(60.0, min_sec * 0.5)

    while interval_end - cursor > max_sec + 1e-6:
        remaining = interval_end - cursor
        chosen_cut: float | None = None
        chosen_reason = "fixed"

        if use_silences and silences:
            lo = cursor + min_sec
            hi = min(cursor + max_sec, interval_end - min_tail)
            candidates = [s for s in silences if lo <= s.midpoint_sec <= hi]
            if candidates:
                width = max(1.0, max_sec - min_sec)
                ideal = cursor + target_sec
                best = min(
                    candidates,
                    key=lambda s: (
                        abs(s.midpoint_sec - ideal) / width
                        - min(0.6, s.duration_sec / 4.0)
                    ),
                )
                chosen_cut = best.midpoint_sec
                chosen_reason = "silence"

        if chosen_cut is None:
            if remaining <= 2.0 * max_sec and remaining - target_sec < max(
                min_tail, min_sec * 0.65
            ):
                chosen_cut = cursor + 0.5 * remaining
            else:
                chosen_cut = cursor + target_sec
            chosen_reason = "fixed_fallback" if use_silences else "fixed"

        cuts.append((chosen_cut, chosen_reason))
        cursor = chosen_cut

    bounds: list[tuple[float, float, str]] = []
    prev_start = interval_start
    half_overlap = 0.5 * overlap_sec
    for idx, (cut_pt, reason) in enumerate(cuts):
        pad_right = half_overlap if (overlap_sec > 0.0 and reason != "silence") else 0.0
        pad_left = (
            half_overlap
            if (idx > 0 and overlap_sec > 0.0 and cuts[idx - 1][1] != "silence")
            else 0.0
        )
        seg_start = max(interval_start, prev_start - pad_left)
        seg_end = min(interval_end, cut_pt + pad_right)
        bounds.append((seg_start, seg_end, reason))
        prev_start = cut_pt

    last_pad_left = (
        half_overlap if (overlap_sec > 0.0 and cuts[-1][1] != "silence") else 0.0
    )
    final_reason = cuts[-1][1] if cuts else "single_interval"
    bounds.append(
        (max(interval_start, prev_start - last_pad_left), interval_end, final_reason)
    )
    return bounds


def plan_long_audio_segments(
    duration_sec: float,
    *,
    base_title: str,
    split_threshold_sec: float = DEFAULT_SPLIT_THRESHOLD_SEC,
    target_segment_sec: float = DEFAULT_TARGET_SEGMENT_SEC,
    min_segment_sec: float = DEFAULT_MIN_SEGMENT_SEC,
    max_segment_sec: float = DEFAULT_MAX_SEGMENT_SEC,
    overlap_sec: float = 0.0,
    split_mode: SplitMode = "auto",
    force_split: bool = False,
    subdivide_long_chapters: bool = True,
    chapters: Sequence[ChapterMarker] | None = None,
    silences: Sequence[SilenceSpan] | None = None,
) -> list[AudioSegmentPlan]:
    """Plan playable 4-8 minute segments for long audio files exceeding the threshold."""
    if not math.isfinite(duration_sec) or duration_sec <= 0.0:
        raise ValueError("Audio duration must be finite and positive")
    if split_threshold_sec <= 0.0:
        raise ValueError("split_threshold_sec must be positive")
    if min_segment_sec <= 0.0 or target_segment_sec <= 0.0 or max_segment_sec <= 0.0:
        raise ValueError("Segment duration bounds must be positive")
    if not (min_segment_sec <= target_segment_sec <= max_segment_sec):
        raise ValueError(
            "Require min_segment_sec <= target_segment_sec <= max_segment_sec"
        )
    if overlap_sec < 0.0 or overlap_sec >= target_segment_sec:
        raise ValueError("overlap_sec must be in [0, target_segment_sec)")

    chapter_list = list(chapters or [])
    silence_list = list(silences or [])

    if not force_split and duration_sec <= split_threshold_sec:
        return [
            AudioSegmentPlan(
                index=1,
                total_parts=1,
                start_sec=0.0,
                end_sec=round(duration_sec, 3),
                duration_sec=round(duration_sec, 3),
                title=base_title,
                split_reason="below_threshold",
            )
        ]

    use_chapters = split_mode == "chapters" or (
        split_mode == "auto" and len(chapter_list) >= 2
    )
    if split_mode == "chapters" and not chapter_list:
        raise ValueError(
            "split_mode='chapters' requires embedded chapters or a --timestamps file"
        )

    raw_plans: list[tuple[float, float, str, str]] = []
    if use_chapters:
        for ch in chapter_list:
            ch_len = ch.end_sec - ch.start_sec
            if subdivide_long_chapters and ch_len > max_segment_sec + 1e-6:
                sub_bounds = _plan_interval_bounds(
                    ch.start_sec,
                    ch.end_sec,
                    target_sec=target_segment_sec,
                    min_sec=min_segment_sec,
                    max_sec=max_segment_sec,
                    overlap_sec=overlap_sec,
                    use_silences=True,
                    silences=silence_list,
                )
                sub_total = len(sub_bounds)
                for sub_i, (s0, s1, sub_reason) in enumerate(sub_bounds, start=1):
                    raw_plans.append(
                        (
                            s0,
                            s1,
                            f"{ch.title} (Part {sub_i} of {sub_total})",
                            f"chapter+{sub_reason}",
                        )
                    )
            else:
                raw_plans.append((ch.start_sec, ch.end_sec, ch.title, "chapter"))
    else:
        use_silences = split_mode in ("auto", "silence")
        bounds = _plan_interval_bounds(
            0.0,
            duration_sec,
            target_sec=target_segment_sec,
            min_sec=min_segment_sec,
            max_sec=max_segment_sec,
            overlap_sec=overlap_sec,
            use_silences=use_silences,
            silences=silence_list,
        )
        for s0, s1, reason in bounds:
            raw_plans.append((s0, s1, "", reason))

    total_parts = len(raw_plans)
    width = max(2, len(str(total_parts)))
    plans: list[AudioSegmentPlan] = []
    for idx, (s0, s1, raw_title, reason) in enumerate(raw_plans, start=1):
        if raw_title:
            title = f"{idx:0{width}d} - {raw_title}" if total_parts > 1 else raw_title
        elif total_parts == 1:
            title = base_title
        else:
            title = f"{base_title} (Part {idx:0{width}d} of {total_parts:0{width}d})"
        plans.append(
            AudioSegmentPlan(
                index=idx,
                total_parts=total_parts,
                start_sec=round(s0, 3),
                end_sec=round(s1, 3),
                duration_sec=round(max(0.0, s1 - s0), 3),
                title=title,
                split_reason=reason,
            )
        )
    return plans


def parse_part_selection(spec: str | None, total_parts: int) -> set[int]:
    """Parse a 1-indexed part range selector like ``'1-3,7,10-12'``."""
    if not spec or not spec.strip():
        return set(range(1, total_parts + 1))
    selected: set[int] = set()
    for token in spec.split(","):
        item = token.strip()
        if not item:
            continue
        if "-" in item:
            pieces = item.split("-", maxsplit=1)
            lo = int(pieces[0].strip())
            hi = int(pieces[1].strip())
            if lo < 1 or hi > total_parts or lo > hi:
                raise ValueError(
                    f"Part range {item!r} out of bounds for 1..{total_parts}"
                )
            selected.update(range(lo, hi + 1))
        else:
            part = int(item)
            if part < 1 or part > total_parts:
                raise ValueError(f"Part {part} out of bounds for 1..{total_parts}")
            selected.add(part)
    if not selected:
        raise ValueError("Part selection matched zero segments")
    return selected


def _verify_segment(
    path: Path, plan: AudioSegmentPlan, sample_rate: int, channels: int
) -> None:
    import soundfile as sf

    info = sf.info(path)
    if (
        info.format not in {"WAV", "WAVEX", "RF64"}
        or info.samplerate != sample_rate
        or info.channels != channels
        or info.subtype != "PCM_16"
        or info.frames <= 0
        or abs(info.duration - plan.duration_sec) > 0.1
    ):
        raise ValueError(
            f"Part {plan.index} WAV does not match the planned audio. Re-export the segment."
        )


def export_audio_segments(
    audio_path: Path,
    plans: Sequence[AudioSegmentPlan],
    output_dir: Path,
    *,
    sample_rate: int = 44100,
    channels: int = 2,
    fade_sec: float = 0.05,
    overwrite: bool = False,
    selected_parts: set[int] | None = None,
    cancelled: threading.Event | None = None,
) -> list[ExportedSegment]:
    """Stream-slice planned audio segments to 44.1 kHz stereo WAV files via ffmpeg."""
    decoder = _decoder_command()
    src = Path(audio_path).resolve(strict=True)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    width = max(2, len(str(len(plans))))

    plan_by_index = {p.index: p for p in plans}
    exported: list[ExportedSegment] = []
    for plan in plans:
        if selected_parts is not None and plan.index not in selected_parts:
            continue
        start_tag = format_compact_timestamp(plan.start_sec)
        end_tag = format_compact_timestamp(plan.end_sec)
        safe_title = sanitize_filename_component(plan.title, max_len=64)
        seg_name = f"part_{plan.index:0{width}d}_{start_tag}-{end_tag}_{safe_title}.wav"
        seg_path = out_root / seg_name

        if overwrite or not seg_path.is_file() or seg_path.stat().st_size <= 44:
            coarse_seek = max(0.0, plan.start_sec - 2.0)
            fine_seek = max(0.0, plan.start_sec - coarse_seek)
            cmd = [*decoder, "-y", "-loglevel", "error"]
            if coarse_seek > 0.0:
                cmd.extend(["-ss", f"{coarse_seek:.3f}"])
            cmd.extend(["-i", str(src)])
            if fine_seek > 0.0:
                cmd.extend(["-ss", f"{fine_seek:.3f}"])
            cmd.extend(["-t", f"{plan.duration_sec:.3f}", "-vn"])

            can_fade = fade_sec > 0.0 and plan.duration_sec > (2.0 * fade_sec + 0.5)
            prev_plan = plan_by_index.get(plan.index - 1)
            filters: list[str] = []
            if can_fade and prev_plan is not None and "fixed" in prev_plan.split_reason:
                filters.append(f"afade=t=in:st=0:d={fade_sec:.3f}")
            if (
                can_fade
                and plan.index < plan.total_parts
                and "fixed" in plan.split_reason
            ):
                fade_out_start = max(0.0, plan.duration_sec - fade_sec)
                filters.append(f"afade=t=out:st={fade_out_start:.3f}:d={fade_sec:.3f}")
            if filters:
                cmd.extend(["-af", ",".join(filters)])

            cmd.extend(
                [
                    "-ar",
                    str(int(sample_rate)),
                    "-ac",
                    str(int(channels)),
                    "-c:a",
                    "pcm_s16le",
                ]
            )
            with owned_directory(prefix=".segment-", parent=out_root) as folder:
                staged = Path(folder) / "segment.wav"
                _media_command(
                    [*cmd, str(staged)],
                    timeout=900,
                    stall_seconds=60,
                    cancelled=cancelled,
                )
                _verify_segment(staged, plan, sample_rate, channels)
                if cancelled is not None and cancelled.is_set():
                    raise asyncio.CancelledError
                staged.replace(seg_path)
        else:
            _verify_segment(seg_path, plan, sample_rate, channels)

        exported.append(
            ExportedSegment(
                plan=plan,
                audio_path=seg_path,
                sample_rate=int(sample_rate),
                channels=int(channels),
            )
        )
    return exported
