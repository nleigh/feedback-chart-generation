"""Dedicated Lead-vs-Rhythm stereo azimuth separation and co-panned guitar bleed recovery."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from src.config import resolve_models_dir

DEFAULT_ROLE_MODEL_PATH = (
    resolve_models_dir() / "tart-finetuned" / "lead_rhythm_role.json"
)


@dataclass(frozen=True)
class LeadRhythmReport:
    """Diagnostic summary returned by the Lead-vs-Rhythm guitar separator."""

    mode_used: str
    selected_lead_side: str
    copanned_fused_stems: list[str]
    pan_std: float
    stereo_coherence: float
    lr_chroma_sim: float
    lr_balance_db: float
    ret_left: float
    ret_right: float
    lead_score_left: float
    lead_score_right: float
    lead_wav: str
    rhythm_wav: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return asdict(self)


def _rms_db(arr: np.ndarray) -> float:
    if arr.size == 0:
        return -120.0
    val = float(np.sqrt(np.mean(np.square(arr.astype(np.float64))) + 1e-12))
    return 20.0 * math.log10(val + 1e-12)


def _normalize_rms(wav: np.ndarray, target_rms: float = 0.08) -> np.ndarray:
    arr = wav.astype(np.float32, copy=False)
    cur = float(np.sqrt(np.mean(np.square(arr.astype(np.float64))) + 1e-12))
    if cur < 1e-6:
        return arr
    scaled = arr * (target_rms / cur)
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.95:
        scaled = scaled * (0.95 / peak)
    return scaled.astype(np.float32)


def _as_stereo_channels_last(audio: np.ndarray) -> np.ndarray:
    arr = audio.astype(np.float32, copy=False)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=-1)
    if arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
        arr = arr.T
    if arr.shape[1] == 1:
        return np.repeat(arr, 2, axis=1)
    return arr[:, :2]


def _envelope_correlation(a: np.ndarray, b: np.ndarray, sample_rate: int) -> float:
    n = min(a.shape[0], b.shape[0])
    if n < max(256, int(sample_rate * 0.2)):
        return 0.0
    env_a = np.mean(np.abs(a[:n]), axis=1) if a.ndim == 2 else np.abs(a[:n])
    env_b = np.mean(np.abs(b[:n]), axis=1) if b.ndim == 2 else np.abs(b[:n])
    step = max(1, int(round(sample_rate * 0.02)))
    blocks = n // step
    if blocks < 10:
        return 0.0
    ba = env_a[: blocks * step].reshape(blocks, step).mean(axis=1)
    bb = env_b[: blocks * step].reshape(blocks, step).mean(axis=1)
    if float(np.std(ba)) < 1e-6 or float(np.std(bb)) < 1e-6:
        return 0.0
    return float(np.corrcoef(ba, bb)[0, 1])


def recover_copanned_guitar_bleed(
    stems_map: dict[str, str],
    output_wav: str | Path,
    *,
    companions: tuple[str, ...] = ("piano", "other"),
    max_level_gap_db: float = 4.0,
    min_companion_db: float = -32.0,
    max_env_corr: float = -0.15,
) -> tuple[Path, list[str]]:
    """Recover crunchy guitar energy split by BS-RoFormer into a co-panned companion stem.

    When a mask-based separator flips parts of a panned distorted guitar into ``piano``
    or ``other``, the two stems share the same stereo pan direction while exhibiting
    strongly anti-correlated 20 ms envelopes (one drops whenever the other spikes).
    """
    guitar_path = Path(stems_map["guitar"])
    g_raw, sr = sf.read(str(guitar_path), dtype="float32")
    g = _as_stereo_channels_last(g_raw)
    g_rms = _rms_db(g)
    g_pan = _rms_db(g[:, 1]) - _rms_db(g[:, 0])

    fused = g.copy()
    fused_names: list[str] = []
    if abs(g_pan) >= 1.2:
        for name in companions:
            c_str = stems_map.get(name)
            if not c_str or not Path(c_str).is_file():
                continue
            c_raw, c_sr = sf.read(c_str, dtype="float32")
            if int(c_sr) != int(sr):
                continue
            c = _as_stereo_channels_last(c_raw)
            n = min(fused.shape[0], c.shape[0])
            c_rms = _rms_db(c[:n])
            c_pan = _rms_db(c[:n, 1]) - _rms_db(c[:n, 0])
            same_pan = (g_pan * c_pan) > 0.0 and abs(c_pan) >= 0.8
            strong_enough = c_rms >= max(min_companion_db, g_rms - max_level_gap_db)
            env_corr = _envelope_correlation(g[:n], c[:n], int(sr))
            if same_pan and strong_enough and env_corr <= max_env_corr:
                comp_add = c[:n]
                if name == "piano" and n > 64:
                    from scipy.signal import butter, sosfiltfilt

                    sos = butter(2, 130.0, btype="highpass", fs=float(sr), output="sos")
                    comp_add = sosfiltfilt(sos, comp_add, axis=0).astype(np.float32)
                fused[:n] = fused[:n] + comp_add
                fused_names.append(name)

    if not fused_names:
        return guitar_path, []

    peak = float(np.max(np.abs(fused)))
    if peak > 0.96:
        fused = fused * (0.96 / peak)
    out_path = Path(output_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), fused.astype(np.float32), int(sr), subtype="PCM_16")
    return out_path, fused_names


def extract_role_audio_features(
    wav_mono: np.ndarray, sample_rate: int
) -> dict[str, float]:
    """Compute acoustic and melodic features separating Lead from Rhythm guitar."""
    raw_rms = _rms_db(wav_mono)
    wn = _normalize_rms(wav_mono)
    if len(wn) < max(1024, sample_rate // 2):
        return {
            "rms_db": round(raw_rms, 2),
            "hi_ratio": 0.0,
            "centroid_khz": 1.0,
            "tonal_focus": 0.5,
            "pitch_std": 0.0,
            "flux_cv": 0.0,
        }
    cqt = np.abs(
        librosa.cqt(
            wn,
            sr=sample_rate,
            hop_length=512,
            fmin=librosa.midi_to_hz(40),
            n_bins=48,
        )
    )
    cqt_sq = cqt * cqt
    hi_e = float(np.mean(cqt_sq[15:]))
    lo_e = float(np.mean(cqt_sq[:15])) + 1e-10
    hi_ratio = float(math.log10(hi_e / lo_e + 1e-6))
    centroid_khz = float(
        np.mean(librosa.feature.spectral_centroid(y=wn, sr=sample_rate)) / 1000.0
    )
    top3 = np.sort(cqt_sq, axis=0)[-3:].sum(axis=0)
    tot_f = cqt_sq.sum(axis=0) + 1e-10
    tonal_focus = float(np.median(top3 / tot_f))
    pk_bin = np.argmax(cqt, axis=0)
    pitch_std = float(np.std(pk_bin))
    flux = librosa.onset.onset_strength(y=wn, sr=sample_rate, hop_length=512)
    flux_cv = float(np.std(flux) / (float(np.mean(flux)) + 1e-6))
    return {
        "rms_db": round(raw_rms, 2),
        "hi_ratio": round(hi_ratio, 4),
        "centroid_khz": round(centroid_khz, 4),
        "tonal_focus": round(tonal_focus, 4),
        "pitch_std": round(pitch_std, 4),
        "flux_cv": round(flux_cv, 4),
    }


def score_lead_role(
    feats: dict[str, float],
    *,
    role_model_path: Path | None = DEFAULT_ROLE_MODEL_PATH,
) -> float:
    """Score how likely a guitar channel/stem is Lead vs Rhythm (higher = more Lead)."""
    weights = {
        "hi_ratio": 1.10,
        "centroid_khz": 0.35,
        "pitch_std": 0.14,
        "tonal_focus": -0.60,
        "flux_cv": 0.20,
        "rms_db": 0.15,
    }
    means = {k: 0.0 for k in weights}
    means["rms_db"] = -22.0
    stds = {k: 1.0 for k in weights}
    stds["rms_db"] = 4.0
    if role_model_path is not None and role_model_path.is_file():
        try:
            payload = json.loads(role_model_path.read_text(encoding="utf-8"))
            learned_w = payload.get("weights") or {}
            learned_m = payload.get("means") or {}
            learned_s = payload.get("stds") or {}
            for key in (
                "hi_ratio",
                "centroid_khz",
                "pitch_std",
                "tonal_focus",
                "flux_cv",
            ):
                if key in learned_w:
                    w_val = float(learned_w[key])
                    if key == "hi_ratio":
                        weights[key] = max(0.75, w_val)
                    elif key == "centroid_khz":
                        weights[key] = max(0.15, w_val)
                    elif key == "pitch_std":
                        weights[key] = max(0.35, w_val)
                    elif key == "tonal_focus":
                        weights[key] = min(-0.15, w_val)
                    elif key == "flux_cv":
                        weights[key] = max(0.10, w_val)
                    else:
                        weights[key] = w_val
                if key in learned_m:
                    means[key] = float(learned_m[key])
                if key in learned_s:
                    stds[key] = max(1e-6, float(learned_s[key]))
        except Exception:
            pass

    score = 0.0
    for key, w in weights.items():
        val = float(feats.get(key, 0.0))
        score += w * ((val - means.get(key, 0.0)) / stds.get(key, 1.0))
    return round(score, 4)


def separate_lead_rhythm_guitar_stem(
    guitar_wav: str | Path,
    output_dir: str | Path,
    *,
    stems_map: dict[str, str] | None = None,
    mode: str = "auto",
    role_model_path: Path | None = DEFAULT_ROLE_MODEL_PATH,
) -> tuple[Path, LeadRhythmReport]:
    """Separate Lead from Rhythm in stereo twin-guitar mixes while bypassing centered mixes.

    Combines:
    1. Anti-correlated co-panned stem-flip recovery (``guitar + piano/other``).
    2. Frequency-domain cross-spectral Wiener cancellation (``L - g_R(f) * R`` vs.
       ``R - g_L(f) * L``) for stereo-panned twin-guitar mixes.
    3. Dominant-channel isolation for hard-panned asymmetric Lead guitars.
    4. Learned/acoustic Lead-vs-Rhythm role selection between Left and Right stems.
    """
    src_path = Path(guitar_wav)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    copanned_fused: list[str] = []
    working_path = src_path
    if stems_map and "guitar" in stems_map and mode != "off":
        effective_map = dict(stems_map)
        effective_map["guitar"] = str(src_path)
        fused_cand, copanned_fused = recover_copanned_guitar_bleed(
            effective_map, out_dir / "guitar_copanned_fused.wav"
        )
        if copanned_fused:
            working_path = fused_cand

    raw_audio, sr = sf.read(str(working_path), dtype="float32")
    if mode == "off" or raw_audio.ndim == 1 or raw_audio.shape[1] < 2:
        rep = LeadRhythmReport(
            mode_used="bypass_mono_or_off",
            selected_lead_side="center",
            copanned_fused_stems=copanned_fused,
            pan_std=0.0,
            stereo_coherence=1.0,
            lr_chroma_sim=1.0,
            lr_balance_db=0.0,
            ret_left=0.0,
            ret_right=0.0,
            lead_score_left=0.0,
            lead_score_right=0.0,
            lead_wav=str(working_path),
            rhythm_wav=None,
        )
        return working_path, rep

    y = _as_stereo_channels_last(raw_audio)
    left = y[:, 0]
    right = y[:, 1]
    l_db = _rms_db(left)
    r_db = _rms_db(right)
    lr_balance_db = round(r_db - l_db, 2)
    coh = float(
        np.dot(left, right)
        / (float(np.linalg.norm(left)) * float(np.linalg.norm(right)) + 1e-12)
    )

    sl = librosa.stft(left, n_fft=2048, hop_length=256)
    sr_ = librosa.stft(right, n_fft=2048, hop_length=256)
    pl = np.abs(sl) ** 2
    pr = np.abs(sr_) ** 2
    tot = pl + pr + 1e-10
    pan = (pr - pl) / tot

    freqs = librosa.fft_frequencies(sr=int(sr), n_fft=2048)
    fmask = (freqs >= 80.0) & (freqs <= 4000.0)
    etot = tot[fmask]
    epan = pan[fmask]
    active = etot >= float(np.percentile(etot, 70))
    w_act = etot[active]
    p_act = epan[active]
    w_sum = float(np.sum(w_act)) + 1e-12
    p_mean = float(np.sum(w_act * p_act) / w_sum)
    pan_std = float(math.sqrt(float(np.sum(w_act * (p_act - p_mean) ** 2) / w_sum)))

    mask_l = np.clip((0.15 - pan) / 0.45, 0.0, 1.0) ** 1.5
    mask_r = np.clip((pan + 0.15) / 0.45, 0.0, 1.0) ** 1.5
    soft_l = librosa.istft(sl * mask_l, hop_length=256, length=len(left)).astype(
        np.float32
    )
    soft_r = librosa.istft(sr_ * mask_r, hop_length=256, length=len(right)).astype(
        np.float32
    )
    cl = librosa.feature.chroma_cqt(
        y=_normalize_rms(soft_l), sr=int(sr), hop_length=512
    )
    cr = librosa.feature.chroma_cqt(
        y=_normalize_rms(soft_r), sr=int(sr), hop_length=512
    )
    cl_n = cl / (np.linalg.norm(cl, axis=0, keepdims=True) + 1e-8)
    cr_n = cr / (np.linalg.norm(cr, axis=0, keepdims=True) + 1e-8)
    lr_chroma_sim = float(np.median(np.sum(cl_n * cr_n, axis=0)))

    s_lr = np.mean(sl * np.conj(sr_), axis=1, keepdims=True)
    raw_g_r = s_lr / (np.mean(pr, axis=1, keepdims=True) + 1e-8)
    raw_g_l = np.conj(s_lr) / (np.mean(pl, axis=1, keepdims=True) + 1e-8)
    g_r_real = np.clip(np.real(raw_g_r), 0.0, 0.95)
    g_l_real = np.clip(np.real(raw_g_l), 0.0, 0.95)
    g_r_imag = np.clip(np.imag(raw_g_r), -0.35 * g_r_real, 0.35 * g_r_real)
    g_l_imag = np.clip(np.imag(raw_g_l), -0.35 * g_l_real, 0.35 * g_l_real)
    g_r = g_r_real + 1j * g_r_imag
    g_l = g_l_real + 1j * g_l_imag
    sub_l = librosa.istft(sl - g_r * sr_, hop_length=256, length=len(left)).astype(
        np.float32
    )
    sub_r = librosa.istft(sr_ - g_l * sl, hop_length=256, length=len(right)).astype(
        np.float32
    )

    e_in = float(np.sqrt(np.mean(0.5 * (left * left + right * right)) + 1e-12))
    ret_l = float(np.sqrt(np.mean(sub_l * sub_l) + 1e-12) / e_in)
    ret_r = float(np.sqrt(np.mean(sub_r * sub_r) + 1e-12) / e_in)

    feats_l = extract_role_audio_features(sub_l, int(sr))
    feats_r = extract_role_audio_features(sub_r, int(sr))
    score_l = score_lead_role(feats_l, role_model_path=role_model_path)
    score_r = score_lead_role(feats_r, role_model_path=role_model_path)

    is_cross_spectral_twin = (
        pan_std >= 0.38
        and 0.15 <= coh <= 0.92
        and (
            lr_chroma_sim <= 0.72
            or (lr_chroma_sim <= 0.82 and abs(ret_l - ret_r) >= 0.08)
        )
    )
    is_dominant_panned_lead = (
        not is_cross_spectral_twin
        and abs(lr_balance_db) >= 2.0
        and pan_std >= 0.35
        and 0.15 <= coh <= 0.92
    )

    if mode == "on" and not (is_cross_spectral_twin or is_dominant_panned_lead):
        is_cross_spectral_twin = True

    if is_cross_spectral_twin:
        choose_left = score_l >= score_r
        lead_sig = _normalize_rms(sub_l if choose_left else sub_r)
        rhythm_sig = _normalize_rms(sub_r if choose_left else sub_l)
        mode_used = "cross_spectral_twin"
        side = "left" if choose_left else "right"
    elif is_dominant_panned_lead:
        choose_left = lr_balance_db < 0.0
        lead_sig = _normalize_rms(left if choose_left else right)
        rhythm_sig = _normalize_rms(right if choose_left else left)
        mode_used = "dominant_azimuth_channel"
        side = "left" if choose_left else "right"
    else:
        rep = LeadRhythmReport(
            mode_used=(
                "copanned_fused_bypass_stereo"
                if copanned_fused
                else "bypass_centered_or_unison"
            ),
            selected_lead_side="center",
            copanned_fused_stems=copanned_fused,
            pan_std=round(pan_std, 4),
            stereo_coherence=round(coh, 4),
            lr_chroma_sim=round(lr_chroma_sim, 4),
            lr_balance_db=lr_balance_db,
            ret_left=round(ret_l, 4),
            ret_right=round(ret_r, 4),
            lead_score_left=score_l,
            lead_score_right=score_r,
            lead_wav=str(working_path),
            rhythm_wav=None,
        )
        return working_path, rep

    lead_out = out_dir / "lead_separated.wav"
    rhythm_out = out_dir / "rhythm_separated.wav"
    sf.write(str(lead_out), lead_sig, int(sr), subtype="PCM_16")
    sf.write(str(rhythm_out), rhythm_sig, int(sr), subtype="PCM_16")
    rep = LeadRhythmReport(
        mode_used=mode_used,
        selected_lead_side=side,
        copanned_fused_stems=copanned_fused,
        pan_std=round(pan_std, 4),
        stereo_coherence=round(coh, 4),
        lr_chroma_sim=round(lr_chroma_sim, 4),
        lr_balance_db=lr_balance_db,
        ret_left=round(ret_l, 4),
        ret_right=round(ret_r, 4),
        lead_score_left=score_l,
        lead_score_right=score_r,
        lead_wav=str(lead_out),
        rhythm_wav=str(rhythm_out),
    )
    return lead_out, rep
