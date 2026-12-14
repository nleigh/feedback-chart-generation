"""One CQT implementation shared by CRNN serving and dataset construction."""

from __future__ import annotations

import librosa
import numpy as np

FEATURE_VERSION = "mono-cqt-maxref-db-v1"
TOP_DB = 80.0
CQT_FLOOR_DB = -TOP_DB
SAMPLE_RATE = 22050
HOP_LENGTH = 512
N_BINS_CQT = 168
BINS_PER_OCTAVE_CQT = 24
FMIN_CQT = float(librosa.note_to_hz("E2"))


def compute_crnn_cqt(audio_path: str) -> np.ndarray:
    """Return finite float32 log CQT as (bins, frames), using whole-recording scaling."""
    audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("CRNN input audio must be nonempty and finite")
    cqt = librosa.cqt(
        audio,
        sr=SAMPLE_RATE,
        n_bins=N_BINS_CQT,
        bins_per_octave=BINS_PER_OCTAVE_CQT,
        fmin=FMIN_CQT,
        hop_length=HOP_LENGTH,
    )
    features = librosa.amplitude_to_db(np.abs(cqt), ref=np.max, top_db=TOP_DB)
    if (
        features.ndim != 2
        or features.shape[0] != N_BINS_CQT
        or not np.isfinite(features).all()
    ):
        raise ValueError("CRNN CQT features must have finite (bins, frames) values")
    return features.astype(np.float32)
