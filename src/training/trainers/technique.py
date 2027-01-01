"""Train NeuralGuitarTechniqueHead from annotated guitar corpus JSON and audio stems."""

from __future__ import annotations

from src.ml.guitar_acoustics import phase_safe_stereo_to_mono

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_OUT_DIR = REPO_ROOT / "scratch" / "tart-corpus"

from src.ml.lead_tab_refiner import (  # noqa: E402
    _cqt_and_flux_note_metrics,
    annotate_note_acoustics,
    compute_stereo_cqt_and_flux,
)
from src.ml.neural_guitar_heads import (  # noqa: E402
    DEFAULT_TECHNIQUE_HEAD_PATH,
    FEATURE_NAMES,
    FEATURE_NAMES_V2,
    TECHNIQUE_CLASSES,
    TECHNIQUE_CLASSES_V2,
    NeuralGuitarTechniqueHead,
    _gelu,
    _sigmoid,
    extract_note_spectral_cepstral_features,
    extract_note_technique_feature_vector,
)
from src.ml.tab_note_acoustics import extract_note_temporal_sequence  # noqa: E402


def _supervised_notes(ann: dict[str, Any]) -> list[dict[str, Any]]:
    """Filter unknown labels before sampling examples or propagating slide evidence."""
    from src.training.open_technique_corpora import requires_technique_mask

    if ann.get("technique_supervision", True) is not True:
        return []
    notes = ann.get("lead_notes") or []
    if not requires_technique_mask(ann):
        return list(notes) if any(n.get("techniques") for n in notes) else []
    admitted = []
    for note in notes:
        verified = note.get("verified_techniques", ann.get("verified_techniques", []))
        if not isinstance(verified, list) or any(
            name not in TECHNIQUE_CLASSES_V2 for name in verified
        ):
            raise ValueError("Unknown verified technique class")
        if "verified_techniques" in ann and not set(verified) <= set(
            ann["verified_techniques"]
        ):
            raise ValueError("Note exceeds verified technique classes")
        if verified:
            admitted.append(
                {
                    **note,
                    "verified_techniques": verified,
                    "techniques": [
                        name for name in note.get("techniques", []) if name in verified
                    ],
                }
            )
    return admitted


def _verify_training_pair(
    record: dict[str, Any], annotations: Path, audio: Path
) -> None:
    """Check declared file identities before and after technique extraction."""
    from src.training.corpus_schema import sha256

    for path, key in ((annotations, "annotation_sha256"), (audio, "audio_sha256")):
        if key in record and sha256(path) != record[key]:
            raise ValueError(f"Changed technique input: {path}")


def extract_song_technique_dataset(
    ann_path: Path,
    wav_path: Path,
    *,
    max_neg_ratio: int = 2,
    feature_version: str = "v1",
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract 16-D (v1) or 26-D (v2) technique vectors and multi-label targets."""
    if not (ann_path.is_file() and wav_path.is_file()):
        return [], []
    ann = json.loads(ann_path.read_text(encoding="utf-8"))
    raw_notes = _supervised_notes(ann)
    if not raw_notes or len(ann["lead_notes"]) < 12:
        return [], []

    open_midi = [
        int(p) for p in (ann.get("effective_open_midi") or [40, 45, 50, 55, 59, 64])
    ]
    lag_sec = float(ann.get("lag_audit", {}).get("best_lag_sec", 0.0))

    audio_seg, sr_read = sf.read(str(wav_path), dtype="float32")
    sr = int(sr_read)
    if audio_seg.size < int(0.5 * sr):
        return [], []

    local_notes: list[dict[str, Any]] = []
    for n in raw_notes:
        t_shifted = max(0.0, float(n["start"]) - lag_sec)
        s0 = (
            int(n["string"])
            if ann.get("version") == 1
            else int(n.get("string_0idx", 6 - int(n.get("string", 1))))
        )
        local_notes.append(
            {
                "t": round(t_shifted, 4),
                "d": round(float(n.get("duration", 0.12)), 4),
                "string": s0,
                "fret": int(n.get("fret", 0)),
                "midi": int(n.get("pitch", open_midi[s0] + int(n.get("fret", 0)))),
                "gt_techniques": list(n.get("techniques") or []),
                "verified": n.get("verified_techniques"),
            }
        )

    # Identify indices of all technique-bearing notes and their immediate neighbors
    active_indices: set[int] = set()
    neg_candidates: list[int] = []
    for idx_l, ln in enumerate(local_notes):
        if ln["gt_techniques"]:
            active_indices.add(idx_l)
            if idx_l > 0:
                active_indices.add(idx_l - 1)
            if idx_l + 1 < len(local_notes):
                active_indices.add(idx_l + 1)
        else:
            neg_candidates.append(idx_l)

    max_negs = max(24, min(160, len(active_indices) * max_neg_ratio))
    if len(neg_candidates) > max_negs:
        stride = max(1, len(neg_candidates) // max_negs)
        neg_candidates = neg_candidates[::stride][:max_negs]
    selected_indices = sorted(active_indices.union(neg_candidates))[:360]
    selected_notes = [local_notes[i] for i in selected_indices]

    annotated = annotate_note_acoustics(
        selected_notes, audio_seg, sr, open_midi=open_midi
    )
    db, flux, hop_sec = compute_stereo_cqt_and_flux(audio_seg, sr)
    ordered = sorted(
        annotated,
        key=lambda x: (float(x["t"]), int(x["string"]), int(x["fret"])),
    )

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    prev_by_string: dict[int, dict[str, Any]] = {}

    for idx_n, n in enumerate(ordered):
        t = float(n["t"])
        d = float(n["d"])
        s = int(n["string"])
        f = int(n["fret"])
        p = int(n["midi"])
        ndb, _spk, _cr, fr = _cqt_and_flux_note_metrics(db, flux, hop_sec, t, d, p)
        atk = float(n.get("attack_rise_db", 0.0))
        h1_db = float(n.get("h1_db", -90.0))
        hf_db = float(n.get("hf_db", -90.0))

        prev = prev_by_string.get(s)
        has_prev = prev is not None and f > 0
        gap = 0.25
        df = 0
        prev_dur = 0.5
        gliss_rel_db = -20.0
        if prev is not None and f > 0:
            prev_dur = float(prev["d"])
            prev_end = float(prev["t"]) + prev_dur
            gap = t - prev_end
            df = f - int(prev["fret"])
            p_prev = int(prev["midi"])
            mid_bins = [
                bm - 36
                for bm in range(min(p_prev, p) + 1, max(p_prev, p))
                if 0 <= bm - 36 < db.shape[0]
            ]
            tr_f0 = max(0, int(round((prev_end - 0.030) / hop_sec)))
            tr_f1 = min(db.shape[1], max(tr_f0 + 2, int(round((t + 0.025) / hop_sec))))
            if mid_bins and tr_f1 > tr_f0:
                bridge_db = float(np.max(db[mid_bins, tr_f0:tr_f1]))
                gliss_rel_db = bridge_db - ndb

        b = p - 36
        has_upper_neighbor = any(
            m is not n
            and int(m["midi"]) in (p + 1, p + 2)
            and float(m["t"]) <= t + min(d, 0.45)
            and (float(m["t"]) + float(m["d"])) >= t - 0.03
            for m in ordered
        )
        peak_shift = 0.0
        centroid_std = 0.0
        if d >= 0.22 and 2 <= b < db.shape[0] - 3 and not has_upper_neighbor:
            f_start = max(0, int(round((t + 0.03) / hop_sec)))
            f_end = min(db.shape[1], int(round((t + min(d, 0.45)) / hop_sec)))
            if f_end - f_start >= 10:
                patch = np.power(10.0, db[b - 1 : b + 3, f_start:f_end] / 20.0)
                offsets = np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float32)[:, None]
                centroid = np.sum(patch * offsets, axis=0) / (
                    np.sum(patch, axis=0) + 1e-8
                )
                peak_shift = float(np.max(centroid[2:]) - centroid[0])
                centroid_std = float(np.std(centroid))

        use_v2 = feature_version.lower() == "v2"
        spec_feats = (
            extract_note_spectral_cepstral_features(audio_seg, sr, t, d, f)
            if use_v2
            else None
        )
        feat = extract_note_technique_feature_vector(
            string_idx=s,
            fret=f,
            duration=d,
            ndb=ndb,
            flux_ratio=fr,
            attack_rise_db=atk,
            h1_db=h1_db,
            hf_db=hf_db,
            has_prev_same_string=has_prev,
            gap_sec=gap,
            df=df,
            prev_dur=prev_dur,
            gliss_bridge_rel_db=gliss_rel_db,
            bend_peak_shift=peak_shift,
            centroid_std=centroid_std,
            has_upper_semitone_neighbor=has_upper_neighbor,
            spectral_features=spec_feats,
        )
        gt_set = set(n.get("gt_techniques") or [])
        prev_gt_set = (
            set(prev.get("gt_techniques") or []) if prev is not None else set()
        )
        target_classes = TECHNIQUE_CLASSES_V2 if use_v2 else TECHNIQUE_CLASSES
        y_vals: list[float] = []
        for cls_name in target_classes:
            if n["verified"] is not None and cls_name not in n["verified"]:
                y_vals.append(-1.0)
            elif cls_name == "slide":
                y_vals.append(
                    1.0 if ("slide" in gt_set or "slide" in prev_gt_set) else 0.0
                )
            elif cls_name == "fret_hand_mute":
                y_vals.append(
                    1.0
                    if (
                        "fret_hand_mute" in gt_set
                        or "mute" in gt_set
                        or "dead_note" in gt_set
                    )
                    else 0.0
                )
            elif cls_name == "tap":
                y_vals.append(1.0 if ("tap" in gt_set or "tapping" in gt_set) else 0.0)
            else:
                y_vals.append(1.0 if cls_name in gt_set else 0.0)
        y_vec = np.array(y_vals, dtype=np.float32)
        if not (y_vec >= 0).any():
            continue
        xs.append(feat)
        ys.append(y_vec)
        prev_by_string[s] = n

    return xs, ys


def balance_rare_technique_classes(
    x: np.ndarray,
    y: np.ndarray,
    *,
    min_positives_per_class: int = 2000,
    noise_std: float = 0.04,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Oversample rare positive technique classes with Gaussian feature jitter."""
    if len(x) == 0 or min_positives_per_class <= 0:
        return x, y
    rng = np.random.default_rng(seed)
    feat_stds = np.maximum(np.std(x, axis=0), 1e-3).astype(np.float32)
    extra_x: list[np.ndarray] = [x]
    extra_y: list[np.ndarray] = [y]
    for c_i in range(y.shape[1]):
        pos_idx = np.where(y[:, c_i] >= 0.5)[0]
        if len(pos_idx) == 0 or len(pos_idx) >= min_positives_per_class:
            continue
        needed = int(min_positives_per_class - len(pos_idx))
        chosen = rng.choice(pos_idx, size=needed, replace=True)
        jitter = (
            rng.normal(0.0, noise_std, size=(needed, x.shape[1])).astype(np.float32)
            * feat_stds[None, :]
        )
        extra_x.append((x[chosen] + jitter).astype(np.float32))
        extra_y.append(y[chosen].astype(np.float32))
    return np.concatenate(extra_x, axis=0), np.concatenate(extra_y, axis=0)


def fit_mlp_technique_head(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    *,
    hidden_dim: int = 32,
    epochs: int = 350,
    lr: float = 0.03,
    weight_decay: float = 1e-3,
    seed: int = 2026,
    classes: tuple[str, ...] | list[str] | None = None,
    feature_names: tuple[str, ...] | list[str] | None = None,
    min_positives_per_class: int = 0,
) -> tuple[NeuralGuitarTechniqueHead, dict[str, Any]]:
    """Train a 2-layer GELU MLP with class-balanced BCE loss and calibrate F1 thresholds."""
    if min_positives_per_class > 0:
        x_train, y_train = balance_rare_technique_classes(
            x_train,
            y_train,
            min_positives_per_class=min_positives_per_class,
            seed=seed,
        )
    rng = np.random.default_rng(seed)
    means = x_train.mean(axis=0).astype(np.float32)
    stds = np.maximum(x_train.std(axis=0), 1e-4).astype(np.float32)
    z_tr = ((x_train - means) / stds).astype(np.float32)

    n_in = z_tr.shape[1]
    resolved_classes = tuple(
        classes
        or (
            TECHNIQUE_CLASSES_V2
            if y_train.shape[1] == len(TECHNIQUE_CLASSES_V2)
            else TECHNIQUE_CLASSES
        )
    )
    resolved_features = tuple(
        feature_names
        or (FEATURE_NAMES_V2 if n_in == len(FEATURE_NAMES_V2) else FEATURE_NAMES)
    )
    n_out = len(resolved_classes)
    w1 = (rng.standard_normal((n_in, hidden_dim)) * math.sqrt(2.0 / n_in)).astype(
        np.float32
    )
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    w2 = (
        rng.standard_normal((hidden_dim, n_out)) * math.sqrt(1.0 / hidden_dim)
    ).astype(np.float32)
    b2 = np.zeros(n_out, dtype=np.float32)

    known = y_train >= 0
    pos_counts = np.maximum(np.sum(y_train == 1, axis=0), 1.0)
    neg_counts = np.maximum(np.sum(y_train == 0, axis=0), 1.0)
    pos_weights = np.clip(np.sqrt(neg_counts / pos_counts), 1.0, 8.0).astype(np.float32)

    # Adam optimizer state
    params = [w1, b1, w2, b2]
    m_state = [np.zeros_like(p) for p in params]
    v_state = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n_samples = np.maximum(known.sum(axis=0), 1).astype(np.float32)
    for step in range(1, epochs + 1):
        pre_h = z_tr @ w1 + b1
        h = _gelu(pre_h)
        logits = h @ w2 + b2
        probs = _sigmoid(logits)

        sample_w = np.where(y_train >= 0.5, pos_weights[None, :], 1.0)
        d_logits = ((probs - y_train) * sample_w * known) / n_samples

        gw2 = h.T @ d_logits + weight_decay * w2
        gb2 = np.sum(d_logits, axis=0)

        dh = d_logits @ w2.T
        # Approximate GELU derivative
        c_val = math.sqrt(2.0 / math.pi)
        u = c_val * (pre_h + 0.044715 * (pre_h**3))
        tanh_u = np.tanh(u)
        sech2_u = 1.0 - tanh_u * tanh_u
        d_gelu = 0.5 * (1.0 + tanh_u) + 0.5 * pre_h * sech2_u * c_val * (
            1.0 + 3.0 * 0.044715 * (pre_h**2)
        )
        d_pre_h = dh * d_gelu

        gw1 = z_tr.T @ d_pre_h + weight_decay * w1
        gb1 = np.sum(d_pre_h, axis=0)

        grads = [gw1, gb1, gw2, gb2]
        for i, (p, g) in enumerate(zip(params, grads)):
            m_state[i] = beta1 * m_state[i] + (1.0 - beta1) * g
            v_state[i] = beta2 * v_state[i] + (1.0 - beta2) * (g * g)
            m_hat = m_state[i] / (1.0 - (beta1**step))
            v_hat = v_state[i] / (1.0 - (beta2**step))
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    z_eval = (
        ((x_val - means) / stds).astype(np.float32)
        if x_val is not None and len(x_val) > 0
        else z_tr
    )
    y_eval = y_val if y_val is not None and len(y_val) > 0 else y_train
    eval_probs = _sigmoid(_gelu(z_eval @ w1 + b1) @ w2 + b2)

    thresholds: dict[str, float] = {}
    class_metrics: dict[str, dict[str, float]] = {}
    for c_i, name in enumerate(resolved_classes):
        observed = y_eval[:, c_i] >= 0
        y_c = y_eval[observed, c_i]
        p_c = eval_probs[observed, c_i]
        best_th = 0.55
        best_f1 = -1.0
        for th in np.linspace(0.50, 0.80, 13).round(4):
            preds = p_c >= th
            tp = float(np.sum((preds == 1) & (y_c >= 0.5)))
            fp = float(np.sum((preds == 1) & (y_c < 0.5)))
            fn = float(np.sum((preds == 0) & (y_c >= 0.5)))
            prec = tp / max(1.0, tp + fp)
            rec = tp / max(1.0, tp + fn)
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_th = float(th)
        thresholds[name] = round(max(0.50, best_th), 4)
        class_metrics[name] = {
            "f1": round(max(0.0, best_f1), 4),
            "threshold": thresholds[name],
            "positives": int(np.sum(y_c >= 0.5)),
            "observed": int(observed.sum()),
            "validation": bool(y_val is not None and len(y_val) > 0),
        }

    head = NeuralGuitarTechniqueHead(
        means=means,
        stds=stds,
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        thresholds=thresholds,
        classes=resolved_classes,
        feature_names=resolved_features,
    )
    metrics = {
        "train_notes": int(len(x_train)),
        "val_notes": int(len(x_val)) if x_val is not None else 0,
        "class_metrics": class_metrics,
    }
    return head, metrics


def train_technique_head_from_corpus(
    corpus_dir: Path = DEFAULT_OUT_DIR,
    out_path: Path = DEFAULT_TECHNIQUE_HEAD_PATH,
    *,
    max_songs: int = 36,
    strict_splits: bool = False,
    epochs: int = 350,
    lr: float = 0.03,
    seed: int = 2026,
    feature_version: str = "v1",
    extra_corpus_dirs: tuple[Path, ...] | list[Path] = (),
    min_positives_per_class: int = 0,
) -> dict[str, Any]:
    """Train NeuralGuitarTechniqueHead on up to max_songs from corpus_dir (+ extra corpora)."""
    manifest: list[dict[str, Any]] = []
    for c_dir in (corpus_dir, *extra_corpus_dirs):
        manifest_path = Path(c_dir) / "corpus_manifest.json"
        if manifest_path.is_file():
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                manifest.extend(loaded)
    from src.training.corpus_schema import validate_source_groups

    validate_source_groups(manifest)
    x_tr: list[np.ndarray] = []
    y_tr: list[np.ndarray] = []
    x_va: list[np.ndarray] = []
    y_va: list[np.ndarray] = []

    processed = 0
    for rec in manifest:
        if max_songs and processed >= max_songs:
            break
        if rec.get("split") == "test":
            continue
        if strict_splits and rec.get("split") not in {"train", "val"}:
            continue
        ann_path = Path(rec["annotations"])
        wav_path = Path(rec.get("guitar_22k") or rec.get("audio") or "")
        _verify_training_pair(rec, ann_path, wav_path)
        xs, ys = extract_song_technique_dataset(
            ann_path, wav_path, feature_version=feature_version
        )
        _verify_training_pair(rec, ann_path, wav_path)
        if not xs:
            continue
        processed += 1
        if rec.get("split") == "val" or (
            not strict_splits and "split" not in rec and processed % 6 == 0
        ):
            x_va.extend(xs)
            y_va.extend(ys)
        else:
            x_tr.extend(xs)
            y_tr.extend(ys)

    if len(x_tr) < 30:
        raise RuntimeError(
            f"Insufficient training notes for technique head: {len(x_tr)}"
        )
    if strict_splits and not x_va:
        raise RuntimeError("No validation notes available for technique calibration")

    use_v2 = feature_version.lower() == "v2"
    head, metrics = fit_mlp_technique_head(
        np.stack(x_tr, axis=0),
        np.stack(y_tr, axis=0),
        np.stack(x_va, axis=0) if x_va else None,
        np.stack(y_va, axis=0) if y_va else None,
        epochs=epochs,
        lr=lr,
        seed=seed,
        classes=TECHNIQUE_CLASSES_V2 if use_v2 else TECHNIQUE_CLASSES,
        feature_names=FEATURE_NAMES_V2 if use_v2 else FEATURE_NAMES,
        min_positives_per_class=min_positives_per_class,
    )
    import tempfile
    import os

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out_path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(head.to_dict()), encoding="utf8")
        reopened = NeuralGuitarTechniqueHead.from_dict(
            json.loads(temporary.read_bytes())
        )
        if x_va:
            predictions = [reopened.predict_proba(x) for x in x_va]
            labels = np.stack(y_va)
            scores = {}
            for i, name in enumerate(reopened.classes):
                known = labels[:, i] >= 0
                actual = labels[known, i] >= 0.5
                probs = np.asarray([row[name] for row in predictions])[known]
                if not np.isfinite(probs).all():
                    raise ValueError("Nonfinite saved head output")
                predicted = probs >= reopened.thresholds[name]
                hits = int((predicted & actual).sum())
                total = int(predicted.sum() + actual.sum())
                scores[name] = dict(
                    observed=int(known.sum()),
                    unlabelled=int((~known).sum()),
                    positives=int(actual.sum()),
                    predicted=int(predicted.sum()),
                    f1=2 * hits / total if total else None,
                )
            metrics["saved_head_validation"] = scores
        else:
            metrics["saved_head_validation"] = None
        temporary.write_text(
            json.dumps({**head.to_dict(), "training_summary": metrics}, indent=2),
            encoding="utf8",
        )
        os.replace(temporary, out_path)
    finally:
        temporary.unlink(missing_ok=True)
    return metrics


def extract_song_temporal_technique_dataset(
    ann_path: Path,
    wav_path: Path,
    *,
    max_neg_ratio: int = 2,
    max_notes: int = 360,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-note 92-D temporal frame windows and multi-label targets."""
    empty = (
        np.zeros((0, 128, 92), dtype=np.float16),
        np.zeros((0, 128), dtype=bool),
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0, len(TECHNIQUE_CLASSES_V2)), dtype=np.float32),
    )
    if not (ann_path.is_file() and wav_path.is_file()):
        return empty
    ann = json.loads(ann_path.read_text(encoding="utf-8"))
    raw_notes = _supervised_notes(ann)
    if not raw_notes:
        return empty

    open_midi = [
        int(p) for p in (ann.get("effective_open_midi") or [40, 45, 50, 55, 59, 64])
    ]
    lag_sec = float(ann.get("lag_audit", {}).get("best_lag_sec", 0.0))

    audio_seg, sr_read = sf.read(str(wav_path), dtype="float32")
    sr = int(sr_read)
    if audio_seg.ndim == 2:
        channels = (
            audio_seg if audio_seg.shape[0] <= audio_seg.shape[1] else audio_seg.T
        )
        audio_seg = phase_safe_stereo_to_mono(channels)
    if sr != 22050:
        import librosa

        audio_seg = librosa.resample(
            audio_seg.astype(np.float32), orig_sr=sr, target_sr=22050
        )
        sr = 22050
    if audio_seg.size < int(0.5 * sr):
        return empty

    local_notes: list[dict[str, Any]] = []
    for n in raw_notes:
        t_shifted = max(0.0, float(n["start"]) - lag_sec)
        s0 = (
            int(n["string"])
            if ann.get("version") == 1
            else int(n.get("string_0idx", 6 - int(n.get("string", 1))))
        )
        local_notes.append(
            {
                "t": round(t_shifted, 4),
                "d": round(float(n.get("duration", 0.12)), 4),
                "string": s0,
                "fret": int(n.get("fret", 0)),
                "midi": int(n.get("pitch", open_midi[s0] + int(n.get("fret", 0)))),
                "gt_techniques": list(n.get("techniques") or []),
                "verified": n.get("verified_techniques"),
            }
        )

    active_indices: set[int] = set()
    neg_candidates: list[int] = []
    for idx_l, ln in enumerate(local_notes):
        if ln["gt_techniques"]:
            active_indices.add(idx_l)
            if idx_l > 0:
                active_indices.add(idx_l - 1)
            if idx_l + 1 < len(local_notes):
                active_indices.add(idx_l + 1)
        else:
            neg_candidates.append(idx_l)

    max_negs = max(24, min(160, len(active_indices) * max_neg_ratio))
    if len(neg_candidates) > max_negs:
        stride = max(1, len(neg_candidates) // max_negs)
        neg_candidates = neg_candidates[::stride][:max_negs]
    selected_indices = sorted(active_indices.union(neg_candidates))[:max_notes]
    selected_notes = [local_notes[i] for i in selected_indices]
    ordered = sorted(
        selected_notes,
        key=lambda x: (float(x["t"]), int(x["string"]), int(x["fret"])),
    )

    from src.ml.tab_note_acoustics import snap_onset_to_local_transient

    ch_audio = audio_seg[np.newaxis, :]
    sequences: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    statics: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    prev_by_string: dict[int, dict[str, Any]] = {}
    for idx_n, n in enumerate(ordered):
        t = float(n["t"])
        d = max(float(n["d"]), 0.02)
        s = int(n["string"])
        p = int(n["midi"])
        prev = ordered[idx_n - 1] if idx_n > 0 else None
        nxt = ordered[idx_n + 1] if idx_n + 1 < len(ordered) else None
        prev_interval = p - int(prev["midi"]) if prev is not None else 0.0
        next_interval = int(nxt["midi"]) - p if nxt is not None else 0.0
        raw_i0 = max(0, min(max(0, audio_seg.size - 1), int(round(t * sr))))
        prev_s = int(round(float(prev["t"]) * sr)) if prev is not None else None
        next_s = int(round(float(nxt["t"]) * sr)) if nxt is not None else None
        snapped_i0 = snap_onset_to_local_transient(
            ch_audio, sr, raw_i0, prev_sample=prev_s, next_sample=next_s
        )
        t_snapped = float(snapped_i0) / float(sr)
        seq, seq_mask, seq_static = extract_note_temporal_sequence(
            audio_seg, sr, t_snapped, d, p, prev_interval, next_interval
        )
        gt_set = set(n.get("gt_techniques") or [])
        prev_same = prev_by_string.get(s)
        prev_gt_set = (
            set(prev_same.get("gt_techniques") or [])
            if prev_same is not None
            else set()
        )
        y_vec = np.zeros(len(TECHNIQUE_CLASSES_V2), dtype=np.float32)
        for name in gt_set | ({"slide"} if "slide" in prev_gt_set else set()):
            if name in TECHNIQUE_CLASSES_V2:
                y_vec[TECHNIQUE_CLASSES_V2.index(name)] = 1.0
        if n["verified"] is not None:
            for idx, name in enumerate(TECHNIQUE_CLASSES_V2):
                if name not in n["verified"]:
                    y_vec[idx] = np.nan
        prev_by_string[s] = n
        sequences.append(seq.astype(np.float16))
        masks.append(seq_mask)
        statics.append(seq_static)
        labels.append(y_vec)

    if not sequences:
        return empty
    return (
        np.stack(sequences),
        np.stack(masks),
        np.stack(statics),
        np.stack(labels),
    )


def train_temporal_technique_head_from_corpus(
    corpus_dir: Path = DEFAULT_OUT_DIR,
    out_path: Path = DEFAULT_TECHNIQUE_HEAD_PATH.with_suffix(".pt"),
    *,
    max_songs: int = 12,
    strict_splits: bool = False,
    epochs: int = 150,
    lr: float = 2e-3,
    seed: int = 2026,
) -> dict[str, Any]:
    """Train the temporal Conv1D-BiGRU head on up to max_songs corpus songs."""
    from src.ml.temporal_technique_head import (
        fit_temporal_technique_head,
        save_temporal_technique_head,
    )

    manifest = json.loads(
        (corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8")
    )
    from src.training.corpus_schema import validate_source_groups

    validate_source_groups(manifest)
    chunks: dict[str, list[list[np.ndarray]]] = {
        "train": [[], [], [], []],
        "val": [[], [], [], []],
    }
    processed = 0
    for rec in manifest:
        if max_songs and processed >= max_songs:
            break
        if rec.get("split") == "test":
            continue
        if strict_splits and rec.get("split") not in {"train", "val"}:
            continue
        ann_path, wav_path = Path(rec["annotations"]), Path(rec["guitar_22k"])
        _verify_training_pair(rec, ann_path, wav_path)
        seqs, msk, stat, lab = extract_song_temporal_technique_dataset(
            ann_path, wav_path
        )
        _verify_training_pair(rec, ann_path, wav_path)
        if seqs.shape[0] == 0:
            continue
        processed += 1
        bucket = "val" if rec.get("split") == "val" else "train"
        for slot, arr in enumerate((seqs, msk, stat, lab)):
            chunks[bucket][slot].append(arr)

    def _stack(
        bucket: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        if not chunks[bucket][0]:
            return None
        seqs, msk, stat, lab = chunks[bucket]
        return (
            np.concatenate(seqs).astype(np.float32),
            np.concatenate(msk),
            np.concatenate(stat).astype(np.float32),
            np.concatenate(lab),
        )

    train_pack = _stack("train")
    val_pack = _stack("val")
    if train_pack is None or train_pack[0].shape[0] < 30:
        raise RuntimeError(
            "Insufficient training notes for temporal technique head: "
            + ("0" if train_pack is None else str(train_pack[0].shape[0]))
        )
    if strict_splits and val_pack is None:
        raise RuntimeError("No validation notes available for technique calibration")

    from src.training.runner import ManagedTrainingSession

    with ManagedTrainingSession("temporal technique head"):
        head, metrics = fit_temporal_technique_head(
            train_pack[0],
            train_pack[1],
            train_pack[2],
            train_pack[3],
            epochs=epochs,
            lr=lr,
            seed=seed,
            validation=val_pack,
        )
        save_temporal_technique_head(
            out_path, head, training_summary={**metrics, "backend": "temporal"}
        )
    return metrics


def main() -> None:
    """CLI entry point for training NeuralGuitarTechniqueHead on corpus notes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--extra-corpus-dir", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, default=DEFAULT_TECHNIQUE_HEAD_PATH)
    parser.add_argument("--max-songs", type=int, default=30)
    parser.add_argument(
        "--feature-version", type=str, choices=("v1", "v2"), default="v1"
    )
    parser.add_argument("--min-positives-per-class", type=int, default=0)
    parser.add_argument(
        "--backend",
        choices=("mlp", "temporal"),
        default="mlp",
        help="mlp trains the static 26-D head; temporal trains the Conv1D-BiGRU "
        "multi-label head from per-note 92-D frame sequences",
    )
    args = parser.parse_args()
    if args.backend == "temporal":
        temporal_out = (
            args.out
            if args.out.suffix in {".pt", ".safetensors"}
            else args.out.with_suffix(".pt")
        )
        res = train_temporal_technique_head_from_corpus(
            args.corpus_dir,
            temporal_out,
            max_songs=args.max_songs,
        )
    else:
        res = train_technique_head_from_corpus(
            args.corpus_dir,
            args.out,
            max_songs=args.max_songs,
            feature_version=args.feature_version,
            extra_corpus_dirs=args.extra_corpus_dir,
            min_positives_per_class=args.min_positives_per_class,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
