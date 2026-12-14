"""Lightweight supervised neural guitar technique head with zero-VRAM NumPy inference."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.config import resolve_models_dir

DEFAULT_TECHNIQUE_HEAD_PATH = (
    resolve_models_dir() / "tart-finetuned" / "technique_head.json"
)

TECHNIQUE_CLASSES: tuple[str, ...] = (
    "hammer_on",
    "pull_off",
    "slide",
    "bend",
    "palm_mute",
    "vibrato",
)

TECHNIQUE_CLASSES_V2: tuple[str, ...] = (
    "hammer_on",
    "pull_off",
    "slide",
    "bend",
    "palm_mute",
    "vibrato",
    "harmonic",
    "harmonic_pinch",
    "fret_hand_mute",
    "tap",
)

FEATURE_NAMES: tuple[str, ...] = (
    "s_norm",
    "f_norm",
    "d_clamped",
    "ndb_norm",
    "flux_ratio_norm",
    "atk_rise_norm",
    "h1_minus_hf_norm",
    "has_prev_contig",
    "gap_sec",
    "df_signed",
    "df_abs",
    "prev_dur",
    "gliss_bridge_margin",
    "bend_peak_shift",
    "centroid_std",
    "has_upper_neighbor",
)

SPECTRAL_FEATURE_NAMES: tuple[str, ...] = (
    "bark_tilt_atk",
    "bark_tilt_sus",
    "bark_tilt_delta",
    "mfcc_1_atk",
    "mfcc_2_atk",
    "mfcc_3_atk",
    "mfcc_1_delta",
    "mfcc_2_delta",
    "harmonic_node_hint",
    "spectral_flatness_atk",
)

FEATURE_NAMES_V2: tuple[str, ...] = FEATURE_NAMES + SPECTRAL_FEATURE_NAMES

_HARMONIC_NODE_FRETS: frozenset[int] = frozenset({5, 7, 12, 19, 24})
_BARK_BAND_EDGES_HZ: tuple[float, ...] = (
    80.0,
    200.0,
    300.0,
    400.0,
    510.0,
    630.0,
    770.0,
    920.0,
    1080.0,
    1270.0,
    1480.0,
    1720.0,
    2000.0,
    2320.0,
    2700.0,
    3150.0,
    3700.0,
    4400.0,
    5300.0,
    6400.0,
    7700.0,
)


def _bark_log_energies_and_flatness(
    segment: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, float]:
    n_bands = len(_BARK_BAND_EDGES_HZ) - 1
    if segment.size < 32 or sample_rate <= 0:
        return np.zeros(n_bands, dtype=np.float32), 0.0
    if segment.ndim == 2:
        mono = (
            np.mean(segment, axis=0)
            if segment.shape[0] <= segment.shape[1]
            else np.mean(segment, axis=1)
        )
    else:
        mono = segment
    win = np.hanning(len(mono)).astype(np.float32)
    spec_mag = np.abs(np.fft.rfft(mono.astype(np.float32) * win))
    power = (spec_mag * spec_mag).astype(np.float64) + 1e-12
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / float(sample_rate))

    band_logs = np.zeros(n_bands, dtype=np.float32)
    for idx in range(n_bands):
        lo_hz = _BARK_BAND_EDGES_HZ[idx]
        hi_hz = _BARK_BAND_EDGES_HZ[idx + 1]
        mask = (freqs >= lo_hz) & (freqs < hi_hz)
        if np.any(mask):
            band_logs[idx] = float(math.log10(float(np.mean(power[mask])) + 1e-12))
        else:
            band_logs[idx] = -12.0

    in_band = power[(freqs >= 80.0) & (freqs <= min(7700.0, sample_rate * 0.48))]
    if in_band.size > 0:
        geo_mean = float(math.exp(float(np.mean(np.log(in_band)))))
        arith_mean = float(np.mean(in_band)) + 1e-12
        flatness = max(0.0, min(1.0, geo_mean / arith_mean))
    else:
        flatness = 0.0
    return band_logs, flatness


def _dct_ii_coeffs(vec: np.ndarray, n_coeffs: int = 4) -> np.ndarray:
    n = len(vec)
    if n == 0:
        return np.zeros(n_coeffs, dtype=np.float32)
    k = np.arange(n_coeffs, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    basis = np.cos(math.pi * k * (i + 0.5) / float(n))
    return (basis @ vec.astype(np.float64) / float(n)).astype(np.float32)


def extract_note_spectral_cepstral_features(
    audio: np.ndarray,
    sample_rate: int,
    onset_sec: float,
    duration_sec: float,
    fret: int,
) -> np.ndarray:
    """Extract 10-D Bark-tilt, attack/sustain cepstral, and flatness features."""
    if audio.size == 0 or sample_rate <= 0:
        out = np.zeros(len(SPECTRAL_FEATURE_NAMES), dtype=np.float32)
        out[8] = 1.0 if int(fret) in _HARMONIC_NODE_FRETS else 0.0
        return out

    if audio.ndim == 2:
        n_samp = audio.shape[1] if audio.shape[0] <= audio.shape[1] else audio.shape[0]
        mono = (
            np.mean(audio, axis=0)
            if audio.shape[0] <= audio.shape[1]
            else np.mean(audio, axis=1)
        )
    else:
        n_samp = audio.shape[0]
        mono = audio

    t0 = max(0.0, float(onset_sec))
    dur = max(0.04, min(0.40, float(duration_sec)))
    a0 = max(0, min(n_samp - 1, int(round(t0 * sample_rate))))
    a1 = min(n_samp, max(a0 + 64, int(round((t0 + 0.040) * sample_rate))))
    s0 = max(0, min(n_samp - 1, int(round((t0 + min(0.060, dur * 0.4)) * sample_rate))))
    s1 = min(n_samp, max(s0 + 64, int(round((t0 + min(0.200, dur)) * sample_rate))))

    atk_bark, atk_flat = _bark_log_energies_and_flatness(mono[a0:a1], sample_rate)
    sus_bark, _ = _bark_log_energies_and_flatness(mono[s0:s1], sample_rate)

    tilt_atk = float(np.mean(atk_bark[:8]) - np.mean(atk_bark[12:]))
    tilt_sus = float(np.mean(sus_bark[:8]) - np.mean(sus_bark[12:]))
    tilt_delta = tilt_sus - tilt_atk

    cep_atk = _dct_ii_coeffs(atk_bark, n_coeffs=4)
    cep_sus = _dct_ii_coeffs(sus_bark, n_coeffs=4)

    return np.array(
        [
            float(np.clip(tilt_atk / 6.0, -2.0, 2.0)),
            float(np.clip(tilt_sus / 6.0, -2.0, 2.0)),
            float(np.clip(tilt_delta / 6.0, -2.0, 2.0)),
            float(np.clip(cep_atk[1], -3.0, 3.0)),
            float(np.clip(cep_atk[2], -3.0, 3.0)),
            float(np.clip(cep_atk[3], -3.0, 3.0)),
            float(np.clip(cep_sus[1] - cep_atk[1], -3.0, 3.0)),
            float(np.clip(cep_sus[2] - cep_atk[2], -3.0, 3.0)),
            1.0 if int(fret) in _HARMONIC_NODE_FRETS else 0.0,
            float(np.clip(atk_flat, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )


def extract_note_technique_feature_vector(
    *,
    string_idx: int,
    fret: int,
    duration: float,
    ndb: float,
    flux_ratio: float,
    attack_rise_db: float,
    h1_db: float,
    hf_db: float,
    has_prev_same_string: bool,
    gap_sec: float,
    df: int,
    prev_dur: float,
    gliss_bridge_rel_db: float,
    bend_peak_shift: float,
    centroid_std: float,
    has_upper_semitone_neighbor: bool,
    spectral_features: np.ndarray | None = None,
) -> np.ndarray:
    """Build a 16-D (v1) or 26-D (v2) normalized acoustic/kinematic feature vector."""
    has_contig = (
        has_prev_same_string
        and fret > 0
        and -0.02 <= gap_sec <= 0.045
        and 1 <= abs(df) <= 5
    )
    base = np.array(
        [
            float(max(0, min(5, int(string_idx)))) / 5.0,
            float(max(0, min(24, int(fret)))) / 22.0,
            float(min(max(duration, 0.02), 1.5)),
            float(min(max((ndb + 60.0) / 60.0, 0.0), 1.2)),
            float(min(max(flux_ratio, 0.0), 8.0)) / 8.0,
            float(min(max(attack_rise_db, -5.0), 15.0)) / 15.0,
            float(min(max(h1_db - hf_db, -10.0), 40.0)) / 40.0,
            1.0 if has_contig else 0.0,
            float(min(max(gap_sec, -0.05), 0.25)) if has_prev_same_string else 0.25,
            float(max(-8, min(8, int(df)))) / 8.0 if has_prev_same_string else 0.0,
            float(min(8, abs(int(df)))) / 8.0 if has_prev_same_string else 0.0,
            float(min(max(prev_dur, 0.02), 0.5)) if has_prev_same_string else 0.5,
            float(min(max((gliss_bridge_rel_db + 15.0) / 15.0, 0.0), 1.5)),
            float(min(max(bend_peak_shift, 0.0), 2.5)) / 2.5,
            float(min(max(centroid_std, 0.0), 0.6)) / 0.6,
            1.0 if has_upper_semitone_neighbor else 0.0,
        ],
        dtype=np.float32,
    )
    if spectral_features is None:
        return base
    spec = np.asarray(spectral_features, dtype=np.float32).reshape(-1)
    return np.concatenate([base, spec], axis=0).astype(np.float32)


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x**3))))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


class NeuralGuitarTechniqueHead:
    """Two-layer MLP guitar technique classifier with fast CPU/NumPy forward pass."""

    def __init__(
        self,
        *,
        means: np.ndarray,
        stds: np.ndarray,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        thresholds: dict[str, float] | None = None,
        classes: tuple[str, ...] | list[str] | None = None,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        """Initialize the MLP weights, feature normalization, and decision thresholds."""
        self.means = np.asarray(means, dtype=np.float32)
        self.stds = np.maximum(np.asarray(stds, dtype=np.float32), 1e-4)
        self.w1 = np.asarray(w1, dtype=np.float32)
        self.b1 = np.asarray(b1, dtype=np.float32)
        self.w2 = np.asarray(w2, dtype=np.float32)
        self.b2 = np.asarray(b2, dtype=np.float32)
        default_classes = (
            TECHNIQUE_CLASSES_V2
            if self.b2.shape[0] == len(TECHNIQUE_CLASSES_V2)
            else TECHNIQUE_CLASSES
        )
        self.classes: tuple[str, ...] = tuple(classes or default_classes)
        default_features = (
            FEATURE_NAMES_V2
            if self.means.shape[0] == len(FEATURE_NAMES_V2)
            else FEATURE_NAMES
        )
        self.feature_names: tuple[str, ...] = tuple(feature_names or default_features)
        default_thresholds = {
            "hammer_on": 0.52,
            "pull_off": 0.52,
            "slide": 0.54,
            "bend": 0.55,
            "palm_mute": 0.55,
            "vibrato": 0.54,
            "harmonic": 0.58,
            "harmonic_pinch": 0.60,
            "fret_hand_mute": 0.58,
            "tap": 0.60,
        }
        self.thresholds = dict(
            thresholds or {c: default_thresholds.get(c, 0.55) for c in self.classes}
        )

    def predict_proba(self, features: np.ndarray) -> dict[str, float]:
        """Predict independent per-technique probabilities for a v1 or v2 feature vector."""
        x = np.asarray(features, dtype=np.float32).reshape(-1)
        expected = int(self.means.shape[0])
        if x.shape[0] > expected:
            x = x[:expected]
        elif x.shape[0] < expected:
            x = np.pad(x, (0, expected - x.shape[0]), mode="constant")
        z = (x - self.means) / self.stds
        h = _gelu(z @ self.w1 + self.b1)
        probs = _sigmoid(h @ self.w2 + self.b2)
        return {name: round(float(probs[i]), 4) for i, name in enumerate(self.classes)}

    def to_dict(self) -> dict[str, Any]:
        """Serialize model parameters and thresholds to a JSON-compatible dictionary."""
        return {
            "classes": list(self.classes),
            "feature_names": list(self.feature_names),
            "means": [round(float(v), 6) for v in self.means.tolist()],
            "stds": [round(float(v), 6) for v in self.stds.tolist()],
            "w1": [[round(float(v), 6) for v in row] for row in self.w1.tolist()],
            "b1": [round(float(v), 6) for v in self.b1.tolist()],
            "w2": [[round(float(v), 6) for v in row] for row in self.w2.tolist()],
            "b2": [round(float(v), 6) for v in self.b2.tolist()],
            "thresholds": {k: round(float(v), 4) for k, v in self.thresholds.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> NeuralGuitarTechniqueHead:
        """Reconstruct a NeuralGuitarTechniqueHead from a serialized dictionary."""
        return cls(
            means=np.asarray(payload["means"], dtype=np.float32),
            stds=np.asarray(payload["stds"], dtype=np.float32),
            w1=np.asarray(payload["w1"], dtype=np.float32),
            b1=np.asarray(payload["b1"], dtype=np.float32),
            w2=np.asarray(payload["w2"], dtype=np.float32),
            b2=np.asarray(payload["b2"], dtype=np.float32),
            thresholds=payload.get("thresholds"),
            classes=payload.get("classes"),
            feature_names=payload.get("feature_names"),
        )


_CACHED_TECHNIQUE_HEAD: tuple[str, float, NeuralGuitarTechniqueHead] | None = None


def load_technique_head_if_available(
    model_path: Path | None = None,
) -> NeuralGuitarTechniqueHead | None:
    """Load and cache the trained NeuralGuitarTechniqueHead if present on disk."""
    global _CACHED_TECHNIQUE_HEAD
    target = Path(model_path) if model_path is not None else DEFAULT_TECHNIQUE_HEAD_PATH
    if not target.is_file():
        return None
    try:
        mtime = target.stat().st_mtime
        key = str(target.resolve())
        if (
            _CACHED_TECHNIQUE_HEAD is not None
            and _CACHED_TECHNIQUE_HEAD[0] == key
            and _CACHED_TECHNIQUE_HEAD[1] == mtime
        ):
            return _CACHED_TECHNIQUE_HEAD[2]
        payload = json.loads(target.read_text(encoding="utf-8"))
        head = NeuralGuitarTechniqueHead.from_dict(payload)
        _CACHED_TECHNIQUE_HEAD = (key, mtime, head)
        return head
    except Exception:
        return None


_TEMPORAL_REEXPORTS: dict[str, tuple[str, str]] = {
    "TemporalGuitarTechniqueHead": (
        "src.ml.temporal_technique_head",
        "TemporalGuitarTechniqueHead",
    ),
    "fit_temporal_technique_head": (
        "src.ml.temporal_technique_head",
        "fit_temporal_technique_head",
    ),
    "save_temporal_technique_head": (
        "src.ml.temporal_technique_head",
        "save_temporal_technique_head",
    ),
    "load_temporal_technique_head": (
        "src.ml.temporal_technique_head",
        "load_temporal_technique_head",
    ),
    "load_temporal_technique_head_if_available": (
        "src.ml.temporal_technique_head",
        "load_temporal_technique_head_if_available",
    ),
    "DEFAULT_TEMPORAL_TECHNIQUE_HEAD_PATH": (
        "src.ml.temporal_technique_head",
        "DEFAULT_TEMPORAL_TECHNIQUE_HEAD_PATH",
    ),
    "TEMPORAL_TECHNIQUE_HEAD_VERSION": (
        "src.ml.temporal_technique_head",
        "TEMPORAL_TECHNIQUE_HEAD_VERSION",
    ),
    "extract_note_temporal_sequence": (
        "src.ml.tab_note_acoustics",
        "extract_note_temporal_sequence",
    ),
    "select_muscriptor_latent_window": (
        "src.ml.temporal_technique_head",
        "select_muscriptor_latent_window",
    ),
    "MUSCRIPTOR_LATENT_DIM": (
        "src.ml.temporal_technique_head",
        "MUSCRIPTOR_LATENT_DIM",
    ),
    "MUSCRIPTOR_LATENT_PROJ_DIM": (
        "src.ml.temporal_technique_head",
        "MUSCRIPTOR_LATENT_PROJ_DIM",
    ),
    "extract_muscriptor_layer19_features": (
        "src.ml.muscriptor_transcriber",
        "extract_muscriptor_layer19_features",
    ),
    "capture_encoder_block_features": (
        "src.ml.muscriptor_transcriber",
        "capture_encoder_block_features",
    ),
    "assert_isolated_training_source": (
        "src.ml.muscriptor_transcriber",
        "assert_isolated_training_source",
    ),
}


def __getattr__(name: str) -> Any:
    """Lazily re-export temporal technique head symbols without importing torch."""
    entry = _TEMPORAL_REEXPORTS.get(name)
    if entry is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(entry[0])
    return getattr(module, entry[1])
