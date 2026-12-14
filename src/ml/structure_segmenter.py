"""4-stem neural song structure segmentation (allin1) with looper build-up preservation."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from src.ml.chart_arrangement_enhancer import segment_song_sections
from src.ml.tab_note_utils import STANDARD_OPEN_MIDI, note_fret, note_pitch, note_time

from src.config import resolve_models_dir

DEFAULT_ALLIN1_CACHE_DIR = resolve_models_dir() / "allin1"

_SECTION_LABEL_MAP: dict[str, str] = {
    "start": "intro",
    "intro": "intro",
    "verse": "verse",
    "pre-chorus": "verse",
    "prechorus": "verse",
    "chorus": "chorus",
    "refrain": "chorus",
    "bridge": "bridge",
    "break": "bridge",
    "breakdown": "bridge",
    "solo": "solo",
    "inst": "riff",
    "instrumental": "riff",
    "outro": "outro",
    "end": "outro",
}


def snap_boundary_to_downbeat(
    time_sec: float,
    downbeats: list[float],
    *,
    max_snap_sec: float = 1.25,
) -> float:
    """Snap a neural section boundary to the nearest bar downbeat within ``max_snap_sec``."""
    if not downbeats or time_sec <= 0.05:
        return round(max(0.0, float(time_sec)), 4)
    arr = np.asarray(downbeats, dtype=np.float64)
    idx = int(np.argmin(np.abs(arr - float(time_sec))))
    nearest = float(arr[idx])
    if abs(nearest - float(time_sec)) <= max_snap_sec:
        return round(nearest, 4)
    return round(float(time_sec), 4)


def map_allin1_label_to_section(
    raw_label: str,
    *,
    section_notes: list[dict[str, Any]] | None = None,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
) -> str:
    """Map an allin1 functional segment label to a canonical song section name."""
    norm = str(raw_label or "verse").strip().lower()
    mapped = _SECTION_LABEL_MAP.get(norm, "verse")
    if mapped == "riff" and section_notes:
        pitches = [note_pitch(n, open_midi) for n in section_notes]
        frets = [note_fret(n) for n in section_notes if note_fret(n) > 0]
        lead_techs = sum(
            1
            for n in section_notes
            if any(
                t_name in (n.get("techniques") or [])
                for t_name in ("bend", "slide", "vibrato", "hammer_on", "pull_off")
            )
        )
        if (
            pitches
            and float(np.median(pitches)) >= 61.0
            and (lead_techs >= 2 or (frets and float(np.median(frets)) >= 9.0))
        ):
            return "solo"
    return mapped


def _has_pre_demixed_stems(stems_dir: Path | None) -> bool:
    if stems_dir is None or not stems_dir.is_dir():
        return False
    return all(
        (stems_dir / f"{s}.wav").is_file() for s in ("drums", "bass", "vocals", "other")
    )


def _overlay_looper_build_sections(
    sections: list[dict[str, Any]],
    notes: list[dict[str, Any]],
    duration: float,
) -> list[dict[str, Any]]:
    """Preserve loop_build_rhythm / loop_build_bass section labels on looper intros."""
    if not notes or not sections:
        return sections
    out: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for idx, sec in enumerate(sections):
        t0 = float(sec["time"])
        t1 = (
            float(sections[idx + 1]["time"])
            if idx + 1 < len(sections)
            else max(t0 + 1.0, duration)
        )
        win = [n for n in notes if t0 <= note_time(n) < t1]
        r_cnt = sum(1 for n in win if n.get("layer") == "loop_build_rhythm")
        b_cnt = sum(1 for n in win if n.get("layer") == "loop_build_bass")
        label = str(sec["name"])
        if win and (r_cnt + b_cnt) * 2 >= len(win):
            label = "loop_build_bass" if b_cnt > r_cnt else "loop_build_rhythm"
        counts[label] = counts.get(label, 0) + 1
        out.append({"name": label, "number": counts[label], "time": round(t0, 4)})
    return out


def segment_song_structure_sota(
    notes: list[dict[str, Any]],
    *,
    beats: list[dict[str, Any]] | None = None,
    duration: float = 0.0,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    stems_dir: Path | str | None = None,
    audio_path: Path | str | None = None,
    allow_allin1: bool = True,
    analyzer_fn: Callable[..., Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Segment song sections using allin1 (with pre-demixed stems) or heuristic fallback."""
    downbeats = sorted(
        float(b["time"])
        for b in (beats or [])
        if isinstance(b, dict) and int(b.get("measure", 0)) > 0
    )
    stems_path = Path(stems_dir) if stems_dir is not None else None
    pre_demixed = _has_pre_demixed_stems(stems_path)

    raw_segments: list[dict[str, Any]] | None = None
    backend = "heuristic_chroma"
    if allow_allin1:
        if analyzer_fn is not None:
            res = analyzer_fn(
                audio_path=audio_path,
                stems_dir=stems_path,
                demix=not pre_demixed,
            )
            if isinstance(res, list) and res:
                raw_segments = res
                backend = "allin1"
        elif audio_path is not None and Path(audio_path).is_file():
            try:
                import allin1  # type: ignore[import-not-found]

                kwargs: dict[str, Any] = {
                    "keep_byproducts": False,
                    "overwrite": False,
                }
                if pre_demixed and stems_path is not None:
                    kwargs["demix_dir"] = stems_path.parent
                analyzed = allin1.analyze(str(audio_path), **kwargs)
                segs = getattr(analyzed, "segments", None) or []
                if segs:
                    raw_segments = [
                        {
                            "start": float(getattr(s, "start", 0.0)),
                            "end": float(getattr(s, "end", duration)),
                            "label": str(getattr(s, "label", "verse")),
                        }
                        for s in segs
                    ]
                    backend = "allin1"
            except Exception:
                raw_segments = None

    if not raw_segments:
        fallback = segment_song_sections(
            notes, beats=beats, duration=duration, open_midi=open_midi
        )
        return fallback, {
            "backend": "heuristic_chroma",
            "pre_demixed_used": pre_demixed,
            "section_count": len(fallback),
        }

    built: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for seg in raw_segments:
        raw_t = float(seg.get("start", 0.0))
        raw_end = float(seg.get("end", duration))
        snapped_t = snap_boundary_to_downbeat(raw_t, downbeats)
        if built and snapped_t <= float(built[-1]["time"]) + 0.25:
            continue
        sec_notes = [n for n in notes if snapped_t <= note_time(n) < raw_end]
        rs_label = map_allin1_label_to_section(
            str(seg.get("label", "verse")),
            section_notes=sec_notes,
            open_midi=open_midi,
        )
        counts[rs_label] = counts.get(rs_label, 0) + 1
        built.append({"name": rs_label, "number": counts[rs_label], "time": snapped_t})

    if not built:
        built = [{"name": "intro", "number": 1, "time": 0.0}]
    else:
        built[0]["time"] = 0.0

    built = _overlay_looper_build_sections(built, notes, duration)
    return built, {
        "backend": backend,
        "pre_demixed_used": pre_demixed,
        "section_count": len(built),
    }


def segment_song_structure(
    notes: list[dict[str, Any]],
    *,
    beats: list[dict[str, Any]] | None = None,
    duration: float = 0.0,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    mix_path: Path | str | None = None,
    stems_map: dict[str, str] | None = None,
    work_dir: Path | str | None = None,
    allow_allin1: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Workflow-compatible entry point for song structure segmentation."""
    _ = work_dir
    stems_dir: Path | None = None
    if isinstance(stems_map, dict):
        for role in ("drums", "bass", "vocals", "other"):
            p_str = stems_map.get(role)
            if p_str and Path(p_str).is_file():
                stems_dir = Path(p_str).parent
                break
    return segment_song_structure_sota(
        notes,
        beats=beats,
        duration=duration,
        open_midi=open_midi,
        stems_dir=stems_dir,
        audio_path=mix_path,
        allow_allin1=allow_allin1,
    )
