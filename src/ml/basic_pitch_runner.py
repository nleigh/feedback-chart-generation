from __future__ import annotations

import json
import os
from pathlib import Path

from basic_pitch.inference import predict, Model
from basic_pitch import ICASSP_2022_MODEL_PATH


_cached_model: Model | None = None


def _get_basic_pitch_model() -> Model:
    """Retrieve or initialize the cached Basic Pitch model."""
    global _cached_model
    if _cached_model is None:
        _cached_model = Model(ICASSP_2022_MODEL_PATH)
    return _cached_model


def extract_pitch(stem_path: str) -> dict:
    """Run Basic Pitch inference on an audio stem and return MIDI note events.

    Loads the pretrained Basic Pitch model, runs prediction on the given
    audio path, and parses the returned ``note_events`` into the version-1
    vocal pitch schema.

    Parameters
    ----------
    stem_path:
        Path to the input audio file (WAV, MP3, etc.).

    Returns
    -------
    Dictionary matching the vocal pitch schema::

        {
            "version": 1,
            "notes": [
                {"t": 0.5, "d": 0.25, "midi": 60},
                {"t": 0.8, "d": 0.1, "midi": 64},
            ]
        }

    Raises
    ------
    RuntimeError
        When the Basic Pitch inference fails or the audio cannot be loaded.
    """
    stem_path = os.path.abspath(stem_path)

    model_output, midi_data, note_events = predict(stem_path, _get_basic_pitch_model())

    notes = []
    for event in note_events:
        start_time, end_time, pitch, _amplitude, *_ = event
        notes.append(
            {
                "t": start_time,
                "d": end_time - start_time,
                "midi": int(pitch),
            }
        )

    notes.sort(key=lambda n: n["t"])

    return {
        "version": 1,
        "notes": notes,
    }


def save_pitch_json(stem_path: str, output_path: str | None = None) -> str:
    """Run pitch extraction and write the result to a JSON file.

    Parameters
    ----------
    stem_path:
        Path to the input audio file.
    output_path:
        Destination path for the JSON file.  Defaults to
        ``<stem_stem>_pitch.json`` alongside the stem.

    Returns
    -------
    Absolute path to the written JSON file.
    """
    result = extract_pitch(stem_path)

    if output_path is None:
        stem = Path(stem_path).stem
        output_path = str(Path(stem_path).parent / f"{stem}_pitch.json")

    output_path = os.path.abspath(output_path)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return output_path
