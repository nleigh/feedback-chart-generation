"""Extract bounded vocal pitch frames in a dedicated CPU process."""

from __future__ import annotations

import argparse
import importlib.util
from math import gcd
from pathlib import Path
import sys

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

_REPO_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2 if Path(__file__).parent.name == "workers" else 1]
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ml.guitar_acoustics import phase_safe_stereo_to_mono  # noqa: E402


def numpy_parabolic_interpolation(values: np.ndarray, *, axis: int = -2) -> np.ndarray:
    """Avoid the observed Windows Numba interpolation crash in this worker only."""
    moved = np.moveaxis(values, axis, -1)
    shifts = np.zeros_like(moved)
    a = moved[..., 2:] + moved[..., :-2] - 2 * moved[..., 1:-1]
    b = (moved[..., 2:] - moved[..., :-2]) / 2
    np.divide(-b, a, out=shifts[..., 1:-1], where=np.abs(b) < np.abs(a))
    return np.moveaxis(shifts, -1, axis)


def resolve_vocal_f0_backend(requested: str = "auto") -> str:
    """Resolve the active vocal F0 backend, falling back gracefully to ``pyin``."""
    choice = requested.strip().lower()
    if choice not in {"auto", "swiftf0", "rmvpe", "pyin"}:
        raise ValueError(
            f"Unsupported vocal F0 backend {requested!r}; "
            "expected one of 'auto', 'swiftf0', 'rmvpe', 'pyin'."
        )
    if choice == "pyin":
        return "pyin"
    if choice == "rmvpe":
        raise ValueError("RMVPE is not supported by this worker")
    if importlib.util.find_spec("swift_f0") is not None:
        return "swiftf0"
    if choice == "swiftf0":
        raise RuntimeError("SwiftF0 is unavailable")
    return "pyin"


def _extract_chunk_f0(
    mono: np.ndarray,
    backend: str,
    *,
    fmin: float = 65.406,
    fmax: float = 880.0,
    sr: int = 16000,
    hop_length: int = 320,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run the selected F0 backend on a 16 kHz mono chunk."""
    import librosa

    if backend == "swiftf0":
        from swift_f0 import SwiftF0

        result = SwiftF0(threads=2, spin=False).detect(
            mono.astype(np.float32), sr, fmin=fmin, fmax=fmax
        )
        return (
            result.pitch_hz,
            result.confidence >= 0.5,
            result.confidence,
            result.timestamps,
        )
    if backend != "pyin":
        raise ValueError("Unsupported vocal tracker")

    f0, voiced, probability = librosa.pyin(
        mono,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        frame_length=1024,
        hop_length=hop_length,
        resolution=0.2,
    )
    return (
        np.asarray(f0, dtype=np.float64),
        np.asarray(voiced, dtype=bool),
        np.asarray(probability, dtype=np.float64),
        np.arange(len(f0)) * hop_length / sr,
    )


def main() -> None:
    """Write aligned pitch, confidence and energy frames without GPU allocation."""
    import librosa
    import librosa.core.pitch as pitch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--backend",
        choices=("auto", "swiftf0", "rmvpe", "pyin"),
        default="auto",
        help="Vocal F0 extractor backend (default: auto with graceful pyin fallback).",
    )
    args = parser.parse_args()
    active_backend = resolve_vocal_f0_backend(args.backend)
    info = sf.info(args.source)
    rows = []
    original = pitch._parabolic_interpolation
    pitch._parabolic_interpolation = numpy_parabolic_interpolation
    try:
        if info.duration > 0.0 and info.frames > 0:
            for start in np.arange(0, info.duration, 25):
                left, right = max(0, start - 0.5), min(info.duration, start + 25.5)
                audio, sr = sf.read(
                    args.source,
                    start=round(left * info.samplerate),
                    stop=round(right * info.samplerate),
                    dtype="float32",
                    always_2d=True,
                )
                if len(audio) == 0:
                    continue
                mono_src = phase_safe_stereo_to_mono(audio)
                divisor = gcd(16000, sr)
                mono = resample_poly(mono_src, 16000 // divisor, sr // divisor)
                if len(mono) < 32:
                    continue
                f0, voiced, probability, offsets = _extract_chunk_f0(
                    mono, active_backend
                )
                times = np.round(left + offsets, 8)
                rms = librosa.feature.rms(y=mono, frame_length=1024, hop_length=320)[0]
                rms = np.interp(offsets, np.arange(len(rms)) * 0.02, rms)
                keep = (times >= start) & (times < min(start + 25, info.duration))
                rows.append(
                    {
                        "t": times[keep],
                        "f0": np.nan_to_num(f0[keep]),
                        "prob": probability[keep],
                        "rms": rms[keep],
                        "voiced": voiced[keep],
                    }
                )
    finally:
        pitch._parabolic_interpolation = original
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        np.savez_compressed(
            args.output,
            t=np.zeros(0, dtype=np.float64),
            f0=np.zeros(0, dtype=np.float64),
            prob=np.zeros(0, dtype=np.float64),
            rms=np.zeros(0, dtype=np.float32),
            voiced=np.zeros(0, dtype=bool),
        )
        return
    np.savez_compressed(
        args.output,
        backend=active_backend,
        **{key: np.concatenate([row[key] for row in rows]) for key in rows[0]},
    )


if __name__ == "__main__":
    main()
