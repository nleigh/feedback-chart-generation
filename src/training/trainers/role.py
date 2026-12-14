"""Train the Lead-vs-Rhythm acoustic role classifier on stereo-separated and mono dual-guitar recordings."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.audio.lead_rhythm_separator import (  # noqa: E402
    DEFAULT_ROLE_MODEL_PATH,
    extract_role_audio_features,
)

FEATURE_KEYS = ("hi_ratio", "pitch_std", "centroid_khz", "flux_cv", "tonal_focus")
WEIGHT_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "hi_ratio": (0.35, None),
    "pitch_std": (0.15, None),
    "centroid_khz": (0.10, None),
    "flux_cv": (0.05, None),
    "tonal_focus": (None, -0.05),
}


def _wiener_separate_stereo_channels(
    stereo: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the exact cross-spectral stereo Wiener subtraction used at inference."""
    left = stereo[:, 0].astype(np.float32, copy=False)
    right = stereo[:, 1].astype(np.float32, copy=False)
    sl = librosa.stft(left, n_fft=2048, hop_length=256)
    sr_ = librosa.stft(right, n_fft=2048, hop_length=256)
    pl = np.abs(sl) ** 2
    pr = np.abs(sr_) ** 2
    s_lr = np.mean(sl * np.conj(sr_), axis=1, keepdims=True)
    raw_g_r = s_lr / (np.mean(pr, axis=1, keepdims=True) + 1e-8)
    raw_g_l = np.conj(s_lr) / (np.mean(pl, axis=1, keepdims=True) + 1e-8)
    g_r_real = np.clip(np.real(raw_g_r), 0.0, 0.95)
    g_l_real = np.clip(np.real(raw_g_l), 0.0, 0.95)
    g_r_imag = np.clip(np.imag(raw_g_r), -0.35 * g_r_real, 0.35 * g_r_real)
    g_l_imag = np.clip(np.imag(raw_g_l), -0.35 * g_l_real, 0.35 * g_l_real)
    sub_l = librosa.istft(
        sl - (g_r_real + 1j * g_r_imag) * sr_, hop_length=256, length=len(left)
    ).astype(np.float32)
    sub_r = librosa.istft(
        sr_ - (g_l_real + 1j * g_l_imag) * sl, hop_length=256, length=len(right)
    ).astype(np.float32)
    return sub_l, sub_r


def _channel_note_pitch_hit_rate(
    mono: np.ndarray,
    sample_rate: int,
    notes: list[dict[str, Any]],
) -> float:
    """Measure how strongly a separated channel carries the pitches of ``notes``."""
    if mono.size < sample_rate * 2 or len(notes) < 8:
        return 0.0
    hop = 256
    cqt = np.abs(
        librosa.cqt(
            mono.astype(np.float32, copy=False),
            sr=sample_rate,
            hop_length=hop,
            fmin=librosa.midi_to_hz(34),
            n_bins=60,
        )
    )
    cqt_db = librosa.amplitude_to_db(cqt, ref=max(float(cqt.max()), 1e-6), top_db=60)
    n_bins, n_frames = cqt_db.shape
    hits = 0
    checked = 0
    for note in notes:
        t = float(note.get("start", note.get("t", 0.0)))
        p = int(note.get("pitch", note.get("midi", -1)))
        f_idx = int(round(t * sample_rate / float(hop)))
        b_idx = p - 34
        if not (0 <= f_idx < n_frames and 0 <= b_idx < n_bins):
            continue
        f1 = min(n_frames, f_idx + 4)
        frame_peak = float(np.max(cqt_db[:, f_idx:f1]))
        h1 = float(np.max(cqt_db[b_idx, f_idx:f1]))
        h2 = (
            float(np.max(cqt_db[b_idx + 12, f_idx:f1]))
            if b_idx + 12 < n_bins
            else -60.0
        )
        act = max(h1, h2)
        if act >= frame_peak - 12.0 and act >= -32.0:
            hits += 1
        checked += 1
    return float(hits) / float(max(1, checked))


def extract_stereo_channel_role_samples(
    stereo_audio: np.ndarray,
    sample_rate: int,
    lead_notes: list[dict[str, Any]],
    rhythm_only: list[dict[str, Any]],
    *,
    min_side_margin: float = 0.06,
    window_sec: float = 12.0,
    max_pairs: int = 6,
) -> tuple[list[np.ndarray], list[int]]:
    """Extract paired Lead=1 / Rhythm=0 samples from stereo-separated twin-guitar channels."""
    if stereo_audio.ndim != 2 or stereo_audio.shape[1] < 2:
        return [], []
    if len(lead_notes) < 20 or len(rhythm_only) < 20:
        return [], []

    sub_l, sub_r = _wiener_separate_stereo_channels(stereo_audio)
    l_lead = _channel_note_pitch_hit_rate(sub_l, sample_rate, lead_notes)
    l_rhy = _channel_note_pitch_hit_rate(sub_l, sample_rate, rhythm_only)
    r_lead = _channel_note_pitch_hit_rate(sub_r, sample_rate, lead_notes)
    r_rhy = _channel_note_pitch_hit_rate(sub_r, sample_rate, rhythm_only)

    left_as_lead_margin = (l_lead - l_rhy) - (r_lead - r_rhy)
    if abs(left_as_lead_margin) < min_side_margin:
        return [], []

    lead_ch, rhy_ch = (sub_l, sub_r) if left_as_lead_margin > 0.0 else (sub_r, sub_l)
    xs: list[np.ndarray] = []
    ys: list[int] = []

    fl_full = extract_role_audio_features(lead_ch, sample_rate)
    fr_full = extract_role_audio_features(rhy_ch, sample_rate)
    xs.append(np.array([fl_full[k] for k in FEATURE_KEYS], dtype=np.float64))
    ys.append(1)
    xs.append(np.array([fr_full[k] for k in FEATURE_KEYS], dtype=np.float64))
    ys.append(0)

    dur = len(lead_ch) / float(sample_rate)
    n_pairs = 1
    t0 = 0.0
    while t0 + window_sec <= dur and n_pairs < max_pairs:
        t1 = t0 + window_sec
        n_l = sum(
            1 for n in lead_notes if t0 <= float(n.get("start", n.get("t", 0.0))) < t1
        )
        n_r = sum(
            1 for n in rhythm_only if t0 <= float(n.get("start", n.get("t", 0.0))) < t1
        )
        if n_l >= 10 and n_r >= 10:
            i0 = int(t0 * sample_rate)
            i1 = int(t1 * sample_rate)
            fl = extract_role_audio_features(lead_ch[i0:i1], sample_rate)
            fr = extract_role_audio_features(rhy_ch[i0:i1], sample_rate)
            xs.append(np.array([fl[k] for k in FEATURE_KEYS], dtype=np.float64))
            ys.append(1)
            xs.append(np.array([fr[k] for k in FEATURE_KEYS], dtype=np.float64))
            ys.append(0)
            n_pairs += 1
        t0 += window_sec
    return xs, ys


def _extract_song_role_samples(
    rec: dict[str, Any],
) -> tuple[list[np.ndarray], list[int], str]:
    """Extract stereo-separated channel pairs when available, else mono isolated windows."""
    ann_path = Path(rec["annotations"])
    wav_path = Path(rec["guitar_22k"])
    if not (ann_path.is_file() and wav_path.is_file()):
        return [], [], "none"
    ann = json.loads(ann_path.read_text(encoding="utf-8"))
    lead_notes = ann.get("lead_notes") or []
    rhythm_only = ann.get("rhythm_only_notes") or []
    if len(lead_notes) < 20 or len(rhythm_only) < 20:
        return [], [], "none"

    stereo_candidate = rec.get("guitar_stereo_22k") or ann.get("guitar_stereo_22k")
    if stereo_candidate and Path(stereo_candidate).is_file():
        st_audio, st_sr = sf.read(str(stereo_candidate), dtype="float32")
        xs_st, ys_st = extract_stereo_channel_role_samples(
            st_audio, int(st_sr), lead_notes, rhythm_only
        )
        if xs_st:
            return xs_st, ys_st, "stereo"

    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim == 2 and audio.shape[1] >= 2:
        xs_st, ys_st = extract_stereo_channel_role_samples(
            audio, int(sr), lead_notes, rhythm_only
        )
        if xs_st:
            return xs_st, ys_st, "stereo"
        audio = np.mean(audio, axis=1)
    dur = len(audio) / float(sr)

    xs: list[np.ndarray] = []
    ys: list[int] = []
    n_pos = 0
    n_neg = 0
    win = 4.0
    t0 = 0.0
    while t0 + win <= dur and (n_pos < 4 or n_neg < 4):
        t1 = t0 + win
        l_win = [
            n for n in lead_notes if t0 <= float(n.get("start", n.get("t", 0.0))) < t1
        ]
        r_win = [
            n for n in rhythm_only if t0 <= float(n.get("start", n.get("t", 0.0))) < t1
        ]
        n_l = len(l_win)
        n_r = len(r_win)
        label: int | None = None
        if n_l >= 6:
            l_times = [round(float(n.get("start", n.get("t", 0.0))), 2) for n in l_win]
            l_pitches = [int(n.get("pitch", n.get("midi", 50))) for n in l_win]
            unique_onsets = len(set(l_times))
            mono_ratio = float(unique_onsets) / float(max(1, n_l))
            med_l_pitch = float(np.median(l_pitches))
            max_l_pitch = int(max(l_pitches))
            r_pitches = [int(n.get("pitch", n.get("midi", 45))) for n in r_win]
            med_r_pitch = float(np.median(r_pitches)) if r_pitches else 48.0
            if mono_ratio >= 0.80 and (
                med_l_pitch >= 59.0
                or (
                    n_r >= 4
                    and med_l_pitch >= med_r_pitch + 5.0
                    and med_l_pitch >= 55.0
                )
            ):
                label = 1
            elif (mono_ratio <= 0.60 and med_l_pitch <= 54.0) or max_l_pitch <= 53:
                label = 0
        elif n_r >= 6 and n_l <= 1:
            label = 0
        if label == 1 and n_pos >= 4:
            label = None
        elif label == 0 and n_neg >= 4:
            label = None
        if label is not None:
            seg = audio[int(t0 * sr) : int(t1 * sr)]
            feats = extract_role_audio_features(seg, int(sr))
            xs.append(np.array([feats[k] for k in FEATURE_KEYS], dtype=np.float64))
            ys.append(label)
            if label == 1:
                n_pos += 1
            else:
                n_neg += 1
        t0 += win
    return xs, ys, ("mono" if xs else "none")


def _project_monotonic_weights(w: np.ndarray) -> np.ndarray:
    projected = w.copy()
    for idx, key in enumerate(FEATURE_KEYS):
        lo, hi = WEIGHT_BOUNDS[key]
        if lo is not None:
            projected[idx] = max(lo, float(projected[idx]))
        if hi is not None:
            projected[idx] = min(hi, float(projected[idx]))
    return projected


def train_role_classifier(
    corpus_dir: Path,
    out_path: Path = DEFAULT_ROLE_MODEL_PATH,
    max_songs: int = 0,
    *,
    strict_splits: bool = False,
    epochs: int = 800,
    lr: float = 0.05,
) -> dict[str, Any]:
    """Fit a physically sign-constrained L2 logistic role classifier on all dual-guitar corpus songs."""
    manifest = json.loads(
        (corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8")
    )
    from src.training.corpus_schema import validate_source_groups

    validate_source_groups(manifest)
    x_tr: list[np.ndarray] = []
    y_tr: list[int] = []
    x_va: list[np.ndarray] = []
    y_va: list[int] = []

    processed = 0
    stereo_songs = 0
    mono_songs = 0
    for rec in manifest:
        if strict_splits and rec.get("split") not in {"train", "val"}:
            continue
        if rec.get("n_rhythm_only_notes", 0) < 30:
            continue
        xs, ys, source = _extract_song_role_samples(rec)
        if not xs:
            continue
        processed += 1
        if source == "stereo":
            stereo_songs += 1
        else:
            mono_songs += 1
        if rec.get("split") == "val":
            x_va.extend(xs)
            y_va.extend(ys)
        else:
            x_tr.extend(xs)
            y_tr.extend(ys)
        if max_songs > 0 and processed >= max_songs:
            break

    if len(x_tr) < 20 or len(set(y_tr)) < 2:
        raise RuntimeError(f"Insufficient Lead vs Rhythm training windows: {len(x_tr)}")
    if strict_splits and len(set(y_va)) < 2:
        raise RuntimeError("Role validation requires both lead and rhythm examples")

    x_train = np.stack(x_tr, axis=0)
    y_train = np.asarray(y_tr, dtype=np.float64)
    means = x_train.mean(axis=0)
    stds = np.maximum(x_train.std(axis=0), 1e-4)
    z_train = (x_train - means) / stds

    pos_w = float(np.sum(y_train == 0)) / max(1.0, float(np.sum(y_train == 1)))
    sample_w = np.where(y_train == 1.0, pos_w, 1.0)
    w = _project_monotonic_weights(np.zeros(len(FEATURE_KEYS), dtype=np.float64))
    b = 0.0
    reg = 0.05
    for _ in range(epochs):
        logits = z_train @ w + b
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        err = (probs - y_train) * sample_w
        grad_w = (z_train.T @ err) / len(y_train) + reg * w
        grad_b = float(np.mean(err))
        w = _project_monotonic_weights(w - lr * grad_w)
        b -= lr * grad_b

    train_acc = float(np.mean(((z_train @ w + b) >= 0.0) == (y_train >= 0.5)))
    val_acc = 0.0
    if x_va:
        x_val = np.stack(x_va, axis=0)
        y_val = np.asarray(y_va, dtype=np.float64)
        z_val = (x_val - means) / stds
        val_acc = float(np.mean(((z_val @ w + b) >= 0.0) == (y_val >= 0.5)))

    payload = {
        "feature_keys": list(FEATURE_KEYS),
        "weights": {k: round(float(v), 5) for k, v in zip(FEATURE_KEYS, w)},
        "bias": round(float(b), 5),
        "means": {k: round(float(v), 5) for k, v in zip(FEATURE_KEYS, means)},
        "stds": {k: round(float(v), 5) for k, v in zip(FEATURE_KEYS, stds)},
        "monotonic_constraints": True,
        "songs_processed": processed,
        "stereo_songs_used": stereo_songs,
        "mono_songs_used": mono_songs,
        "train_windows": len(y_tr),
        "train_lead": int(sum(y_tr)),
        "train_rhythm": int(len(y_tr) - sum(y_tr)),
        "val_windows": len(y_va),
        "train_acc": round(train_acc, 4),
        "val_acc": round(val_acc, 4),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    """CLI entry point for training the Lead-vs-Rhythm role classifier."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus-dir", type=Path, default=REPO_ROOT / "scratch" / "tart-corpus"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_ROLE_MODEL_PATH)
    parser.add_argument("--max-songs", type=int, default=0)
    args = parser.parse_args()
    res = train_role_classifier(args.corpus_dir, args.out, max_songs=args.max_songs)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
