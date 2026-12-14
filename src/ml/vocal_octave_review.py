"""Check selected sung pitches for persistent lower octave evidence."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from src.ml.tab_note_utils import note_dur, note_time

TIMELINE_TOLERANCE_SEC = 0.020


def review_chart_vocal_octaves(
    notes: list[dict],
    vocal_path: Path | None,
    *,
    duration: float,
    sample_rate: int,
    backing_paths: Sequence[Path] = (),
) -> dict:
    """Find reviewable lower-partial candidates in the finished vocal arrangement."""
    vocal_notes = [n for n in notes if n.get("layer") == "vocal_to_guitar"]
    warnings_list: list[dict[str, object]] = []
    summary: dict[str, object] = dict(
        status="not_applicable",
        vocal_notes=len(vocal_notes),
        counts={},
        warnings=warnings_list,
        qa_completed=False,
    )
    if not vocal_notes:
        return summary
    if vocal_path is None or not vocal_path.is_file():
        return summary | {"status": "unavailable", "reason": "missing_vocal_stem"}
    counts: Counter[str] = Counter()
    with ExitStack() as stack:
        audio = stack.enter_context(sf.SoundFile(vocal_path))
        if (
            audio.samplerate != sample_rate
            or abs(len(audio) / audio.samplerate - duration) > TIMELINE_TOLERANCE_SEC
        ):
            return summary | {
                "status": "unavailable",
                "reason": "different_audio_timeline",
            }
        opened_backing: list[sf.SoundFile] = []
        for bpath in backing_paths:
            bp = Path(bpath)
            if not bp.is_file() or bp.resolve() == vocal_path.resolve():
                continue
            try:
                stem = stack.enter_context(sf.SoundFile(bp))
            except (OSError, sf.LibsndfileError):
                continue
            if stem.samplerate == audio.samplerate and len(stem) == len(audio):
                opened_backing.append(stem)
        backing_tuple = tuple(opened_backing)
        for note in vocal_notes:
            source = note.get("source_midi")
            if source is None:
                counts["missing_source_pitch"] += 1
                continue
            onset = note_time(note)
            sustain = min(note_dur(note), len(audio) / audio.samplerate - onset)
            if sustain <= 0:
                counts["no_usable_sustain"] += 1
                continue
            review = screen_lower_vocal_octave(
                audio, onset, sustain, int(source), backing=backing_tuple
            )
            counts[review["status"]] += 1
            if review["status"] == "review_lower_octave":
                warnings_list.append(
                    dict(
                        onset=onset,
                        duration=sustain,
                        source_midi=int(source),
                        chart_midi=int(note["midi"]),
                        string=int(note["string"]),
                        fret=int(note["fret"]),
                        **review,
                    )
                )
    return summary | {"status": "screened", "counts": dict(counts)}


def screen_lower_vocal_octave(
    audio: sf.SoundFile,
    onset: float,
    duration: float,
    source_midi: int,
    *,
    backing: tuple[sf.SoundFile, ...] = (),
) -> dict:
    """Require coherent odd partials below a reported harmonic before flagging it."""
    if not 0 <= onset < onset + duration <= len(audio) / audio.samplerate:
        raise ValueError("Vocal note lies outside the recording timeline")
    rate = audio.samplerate
    if any(stem.samplerate != rate or len(stem) != len(audio) for stem in backing):
        raise ValueError("Vocal and backing stems must share sample rate and length")
    width = round(0.072 * rate)
    hop = round(0.020 * rate)
    count = round(duration * rate)
    if count < width + 2 * hop:
        return {"status": "too_short", "frames": 0, "supporting_frames": 0}
    root = 440 * 2 ** ((source_midi - 12 - 69) / 12)
    if root < 75 or root * 3 >= rate / 2:
        return {"status": "outside_analysis_band", "frames": 0, "supporting_frames": 0}
    sample = round(onset * rate)
    audio.seek(sample)
    signal = audio.read(count, dtype="float32", always_2d=True)
    background = []
    for stem in backing:
        stem.seek(sample)
        background.append(stem.read(count, dtype="float32", always_2d=True))
    fft_size = 1 << (width * 8 - 1).bit_length()
    freq = np.fft.rfftfreq(fft_size, 1 / rate)
    window = np.hanning(width)
    supports = 0
    contrast_supports = 0
    contrast_db = []
    frame_count = 0
    ratios = []
    failed: Counter[str] = Counter()
    for first in range(0, len(signal) - width + 1, hop):
        frame_count += 1
        power = _frame_power(signal, first, window, fft_size)
        peaks = []
        floors = []
        roots = []
        peak_indices = []
        for multiple in (1, 2, 3):
            nominal = root * multiple
            nearby = np.flatnonzero(np.abs(freq - nominal) <= nominal * 0.045)
            index = nearby[int(np.argmax(power[nearby]))]
            offset = abs(freq[index] - nominal)
            fringe = (np.abs(freq - freq[index]) >= max(26.0, nominal * 0.05)) & (
                np.abs(freq - freq[index]) <= max(55.0, nominal * 0.13)
            )
            if offset >= nominal * 0.043 or not np.any(fringe):
                break
            peaks.append(float(power[index]))
            floors.append(max(1e-12, float(np.median(power[fringe]))))
            roots.append(float(freq[index]) / multiple)
            peak_indices.append(index)
        if len(peaks) != 3:
            failed["peak_at_search_edge"] += 1
            continue
        if peaks[1] < 1e-6:
            failed["quiet_second_partial"] += 1
            continue
        ratio = min(peaks[0], peaks[2]) / peaks[1]
        checks = {
            "partial_frequency_disagreement": 1200 * math.log2(max(roots) / min(roots))
            <= 28,
            "weak_odd_partial": ratio >= 10 ** (-23 / 10),
            "low_odd_partial_prominence": min(
                peaks[0] / floors[0], peaks[2] / floors[2]
            )
            >= 10 ** (12 / 10),
        }
        failed.update(name for name, passed in checks.items() if not passed)
        if all(checks.values()):
            supports += 1
            ratios.append(10 * math.log10(ratio))
        if (
            background
            and checks["partial_frequency_disagreement"]
            and checks["low_odd_partial_prominence"]
        ):
            backing_power = np.sum(
                [_frame_power(stem, first, window, fft_size) for stem in background],
                axis=0,
            )
            radius = math.ceil(fft_size / width)
            odd_ratios = [
                peak
                / max(
                    1e-12,
                    float(
                        np.max(
                            backing_power[max(0, index - radius) : index + radius + 1]
                        )
                    ),
                )
                for peak, index in zip(peaks[::2], peak_indices[::2], strict=True)
            ]
            weakest = min(odd_ratios)
            contrast_db.append(10 * math.log10(max(weakest, 1e-12)))
            if weakest >= 10:
                contrast_supports += 1
    warned = supports >= 3 and supports >= 0.60 * frame_count
    result: dict[str, object] = dict(
        status="review_lower_octave"
        if warned
        else "insufficient_lower_octave_evidence",
        frames=frame_count,
        supporting_frames=supports,
        failed_frame_checks=dict(failed),
        candidate_source_midi=source_midi - 12 if warned else None,
        weakest_odd_vs_second_db=round(float(np.median(ratios)), 2) if ratios else None,
    )
    if backing:
        contrast_warned = (
            contrast_supports >= 3 and contrast_supports >= 0.60 * frame_count
        )
        result["stem_contrast"] = dict(
            status="review_lower_octave"
            if contrast_warned
            else "insufficient_stem_contrast",
            candidate_source_midi=source_midi - 12 if contrast_warned else None,
            supporting_frames=contrast_supports,
            coherent_frames=len(contrast_db),
            weakest_vocal_vs_backing_db=round(float(np.median(contrast_db)), 2)
            if contrast_db
            else None,
            best_frame_vocal_vs_backing_db=round(max(contrast_db), 2)
            if contrast_db
            else None,
        )
    return result


def _frame_power(
    signal: np.ndarray, first: int, window: np.ndarray, fft_size: int
) -> np.ndarray:
    spectrum = np.fft.rfft(
        signal[first : first + len(window)] * window[:, None], n=fft_size, axis=0
    )
    return np.mean(np.abs(spectrum) ** 2, axis=1) / window.sum() ** 2
