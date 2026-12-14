"""Extract candidate notes and an audio-derived pulse for guitar passage packets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import soundfile as sf  # noqa: E402


def fingerprint(path: Path) -> str:
    """Hash a local audio or model artifact."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def detect(
    guitar: Path,
    rhythm: Path | None,
    origin: float,
    output: Path,
    lead_stem: Path | None = None,
    rhythm_stem: Path | None = None,
) -> None:
    """Detect pitched events on a guitar track and beats on a synchronized track."""
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model, predict

    if output.exists():
        raise FileExistsError(output)
    if not math.isfinite(origin) or origin < 0:
        raise ValueError("Use a finite nonnegative song-time origin")
    rhythm = rhythm or guitar
    duration = sf.info(guitar).duration
    if abs(sf.info(rhythm).duration - duration) > 0.002:
        raise ValueError("Supply guitar and rhythm clips covering the same interval")
    model = Path(ICASSP_2022_MODEL_PATH).parent / "nmp.onnx"
    _, _, detected = predict(guitar, model_or_model_path=Model(model))
    notes = sorted(
        (float(start) + origin, float(stop) + origin, int(pitch), float(strength))
        for start, stop, pitch, strength, *_ in detected
        if 0 <= start < stop and start < duration
    )
    from src.audio.beat_meter_tracker import track_beats_and_meter

    rhythm_audio, rhythm_sr = sf.read(str(rhythm), dtype="float32")
    beat_grid, meter_map = track_beats_and_meter(
        rhythm_audio,
        int(rhythm_sr),
        notes=notes,
        duration=duration,
        origin=origin,
    )
    beats_list = [float(b["time"]) for b in beat_grid]
    record: dict[str, object] = dict(
        origin=origin,
        duration=duration,
        audio_sha256=fingerprint(guitar),
        rhythm_sha256=fingerprint(rhythm),
        model_sha256=fingerprint(model),
        notes=notes,
        beats=beats_list,
        beat_grid=beat_grid,
        meter_map=meter_map,
        estimated_bpm=float(meter_map["estimated_bpm"])
        if len(beats_list) >= 2
        else None,
    )
    if lead_stem is not None or rhythm_stem is not None:
        from src.ml.lead_tab_refiner import score_lead_voice_attribution

        g_wav, g_sr = sf.read(str(guitar), dtype="float32")
        l_wav = (
            sf.read(str(lead_stem), dtype="float32")[0]
            if lead_stem is not None and lead_stem.is_file()
            else None
        )
        r_wav = (
            sf.read(str(rhythm_stem), dtype="float32")[0]
            if rhythm_stem is not None and rhythm_stem.is_file()
            else None
        )
        note_dicts = [
            {
                "t": round(start - origin, 4),
                "d": round(stop - start, 4),
                "midi": pitch,
                "string": 0,
                "fret": max(0, min(22, pitch - 40)),
            }
            for start, stop, pitch, _strength in notes
        ]
        scored = score_lead_voice_attribution(
            note_dicts,
            g_wav,
            int(g_sr),
            lead_audio=l_wav,
            rhythm_audio=r_wav,
        )
        record["lead_attribution"] = [
            {
                "t": round(start, 4),
                "pitch": pitch,
                "lead_rhythm_ratio_db": item.get("lead_rhythm_ratio_db", 0.0),
                "lead_probability": item.get("lead_probability", 1.0),
            }
            for (start, _stop, pitch, _strength), item in zip(notes, scored)
        ]
    with output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, allow_nan=False)


def main() -> None:
    """Run the installed Basic Pitch ONNX model with its default note thresholds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--rhythm", type=Path)
    parser.add_argument("--lead-stem", type=Path)
    parser.add_argument("--rhythm-stem", type=Path)
    parser.add_argument("--origin", type=float, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    detect(
        args.audio,
        args.rhythm,
        args.origin,
        args.output,
        lead_stem=args.lead_stem,
        rhythm_stem=args.rhythm_stem,
    )


if __name__ == "__main__":
    main()
