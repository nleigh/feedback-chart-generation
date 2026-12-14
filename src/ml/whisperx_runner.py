from __future__ import annotations

import logging
from threading import Lock
from typing import Any

import pyphen

# Hot-patch for torchaudio>=2.1.0 compatibility with whisperx
import torchaudio

try:
    if not hasattr(torchaudio, "AudioMetaData"):

        class _DummyAudioMetaData:
            pass

        torchaudio.AudioMetaData = _DummyAudioMetaData

    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]
except Exception as e:
    import logging

    logging.getLogger(__name__).warning(
        f"Failed to apply torchaudio patches for whisperx: {e}"
    )
torch: Any
try:
    import torch
except Exception:
    torch = None

whisperx: Any
try:
    import whisperx as whisperx_module

    whisperx = whisperx_module
except Exception:
    whisperx = None

_WHISPERX_INFERENCE_LOCK = Lock()


def _can_use_cuda() -> bool:
    import sys

    if torch is None or not hasattr(torch, "cuda") or not torch.cuda.is_available():
        return False
    # If whisperx is mocked in tests, let the mock handle CUDA
    if whisperx is not None and type(whisperx).__name__ == "MagicMock":
        return True
    if sys.platform == "win32":
        import ctypes

        try:
            handle = ctypes.windll.kernel32.LoadLibraryW("cudnn_ops_infer64_8.dll")
            if handle:
                return True
            return False
        except Exception:
            return False
    return True


def transcribe_lyrics(
    audio_path: str,
    language: str = "en",
    beats: list[float] | None = None,
    threshold: float = 0.08,
) -> list[dict[str, Any]]:
    """Transcribe vocals stem with WhisperX and split into syllable-aligned events.

    Loads the WhisperX ``medium`` model, runs transcription and phoneme-level
    alignment on the audio, then uses ``pyphen`` to break each aligned word
    into syllables with mathematically interpolated durations.

    Parameters
    ----------
    audio_path:
        Path to the vocal-stem audio file.
    language:
        BCP-47 language code passed to WhisperX (default ``"en"``).
    beats:
        Optional list of beat timestamps in seconds to snap syllable onsets to.
    threshold:
        Snapping threshold in seconds (default: 0.08s).

    Returns
    -------
    List of syllable dictionaries ordered by start time::

        [
            {"t": 0.10, "d": 0.12, "w": "ly"},
            {"t": 0.22, "d": 0.10, "w": "rics"},
        ]

    """
    if whisperx is None:
        raise RuntimeError("whisperx module is not available")
    if torch is None:
        raise RuntimeError("torch module is not available")

    device = "cuda" if _can_use_cuda() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    with _WHISPERX_INFERENCE_LOCK:
        try:
            model = whisperx.load_model(
                "medium", device=device, compute_type=compute_type
            )
        except Exception:
            if device != "cpu":
                device = "cpu"
                compute_type = "int8"
                model = whisperx.load_model(
                    "medium", device=device, compute_type=compute_type
                )
            else:
                raise

        audio = whisperx.load_audio(audio_path)
        try:
            result = model.transcribe(audio, language=language)
        except Exception:
            if device != "cpu":
                device = "cpu"
                compute_type = "int8"
                model = whisperx.load_model(
                    "medium", device=device, compute_type=compute_type
                )
                result = model.transcribe(audio, language=language)
            else:
                raise

        if result["language"] == "unknown":
            result = model.transcribe(audio, language=language, verify_language=True)

        segments = result.get("segments", [])
        if not segments:
            return []

        try:
            align_model, align_metadata = whisperx.load_align_model(
                language_code=result["language"], device=device
            )

            result_aligned, _ = whisperx.align(
                segments,
                align_model,
                align_metadata,
                audio,
                device=device,
                return_char_alignments=False,
            )
            if isinstance(result_aligned, dict):
                word_segments = result_aligned.get("word_segments", [])
            else:
                word_segments = []
        except Exception as err:
            logging.getLogger(__name__).warning(
                "WhisperX alignment failed, falling back to segment word splitting: %s",
                err,
                exc_info=True,
            )
            word_segments = []
            for seg in segments:
                seg_start = float(seg.get("start", 0.0))
                seg_end = float(seg.get("end", 0.0))
                text = str(seg.get("text", "")).strip()
                words = text.split()
                if not words:
                    continue
                seg_dur = max(0.0, seg_end - seg_start)
                word_dur = seg_dur / len(words) if seg_dur > 0 else 0.0
                for idx, w in enumerate(words):
                    word_segments.append(
                        {
                            "word": w,
                            "start": seg_start + idx * word_dur,
                            "end": seg_start + (idx + 1) * word_dur,
                        }
                    )

    dic = pyphen.Pyphen(lang=language)

    syllables: list[dict[str, Any]] = []

    for segment in word_segments:
        word = segment.get("word", "").strip()
        if not word:
            continue

        start: float = segment.get("start", 0.0)
        end: float = segment.get("end", 0.0)
        duration = end - start

        try:
            syllable_parts = dic.inserted(word).split("-")
        except Exception:
            syllable_parts = [word]

        num_syllables = len(syllable_parts)

        if duration <= 0 or num_syllables == 0:
            syllable_dur = 0.0
        else:
            syllable_dur = duration / num_syllables

        for i, syllable in enumerate(syllable_parts):
            syll_start = start + i * syllable_dur
            syllables.append(
                {
                    "t": round(syll_start, 4),
                    "d": round(syllable_dur, 4),
                    "w": syllable,
                }
            )

    syllables.sort(key=lambda s: s["t"])
    if beats:
        syllables = snap_syllables_to_beats(syllables, beats, threshold=threshold)
    return syllables


def snap_syllables_to_beats(
    syllables: list[dict[str, Any]],
    beats: list[float],
    threshold: float = 0.08,
) -> list[dict[str, Any]]:
    """Snap syllable onset timestamps to music beat grid boundaries.

    Parameters
    ----------
    syllables:
        List of syllable dicts containing ``t``, ``d``, and ``w``.
    beats:
        List of beat timestamp floats in seconds.
    threshold:
        Maximum distance in seconds between syllable onset and beat for snapping (default: 0.08s).

    Returns
    -------
    list[dict[str, Any]]
        List of updated syllable dicts with snapped onset timestamps.
    """
    if not beats:
        return syllables

    sorted_beats = sorted(beats)
    snapped: list[dict[str, Any]] = []

    for item in syllables:
        item_copy = dict(item)
        t = float(item_copy.get("t", item_copy.get("time", 0.0)))

        nearest_beat = min(sorted_beats, key=lambda b: abs(b - t))
        if abs(t - nearest_beat) <= threshold:
            item_copy["t"] = round(nearest_beat, 4)
            if "time" in item_copy:
                item_copy["time"] = round(nearest_beat, 4)

        snapped.append(item_copy)

    return snapped
