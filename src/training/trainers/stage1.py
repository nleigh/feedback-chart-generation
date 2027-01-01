"""Fine-tune TART Stage-1 (Kong CRNN or Sony hFT-Transformer) on lag-audited guitar corpus recordings."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import deque
from collections.abc import Iterator, Iterable
from concurrent.futures import ProcessPoolExecutor, Future
from fractions import Fraction
from pathlib import Path
from typing import Any

from src.training.random_state import capture_training_rng, restore_training_rng
from src.training.corpus_schema import sha256
from src.training.epoch_checkpoint import (
    BestCheckpoint,
    load_resume_state,
    fitting_identity,
)
from src.training.stem_window_dataset import read_stem
import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, fftconvolve, filtfilt, lfilter, resample_poly
from torch.utils.data import DataLoader, Dataset

os.environ.setdefault("USE_TF", "0")

from src.config import resolve_tart_trial  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
TART_UPSTREAM = resolve_tart_trial() / "upstream"
TART_MIDI_UTILS = TART_UPSTREAM / "pipeline_utils" / "midi_utils"
DEFAULT_PRETRAINED_STAGE1 = (
    TART_UPSTREAM
    / "models"
    / "audio_to_midi"
    / "gaps_goat_guitartechs_leduc_limited_regress_onset_offset_frame_velocity_bce_log332_iter2000_lr1e-05_bs4.pth"
)
DEFAULT_CORPUS_DIR = REPO_ROOT / "scratch" / "tart-corpus"
SUPPORTED_STAGE1_ARCHS = ("kong_crnn", "hft_transformer")

if str(TART_MIDI_UTILS) not in sys.path:
    sys.path.insert(0, str(TART_MIDI_UTILS))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import resolve_models_dir  # noqa: E402
from src.ml.tart_stage1 import freeze_velocity_submodule  # noqa: E402
from src.training.runner import (  # noqa: E402
    ManagedTrainingSession,
)
from src.training.runner import (  # noqa: E402
    save_checkpoint_atomic as _torch_save_atomic,
)
from src.training.runner import seed_training, training_checkpoints  # noqa: E402
from src.training.runner import (  # noqa: E402
    write_json_atomic as _write_json_atomic,
)
from src.training.stem_window_dataset import (  # noqa: E402
    load_song_labels,
)
from src.training.stem_window_dataset import (  # noqa: E402
    read_mono_window as _read_mono_wav_slice,
)
from src.training.wise_ft import EMAWeights, interpolate_wise_ft  # noqa: E402

DEFAULT_PRETRAINED_HFT = (
    resolve_models_dir() / "hft-transformer" / "hft_maestro_v3_state_dict.pt"
)
DEFAULT_OUT_DIR = resolve_models_dir() / "tart-finetuned" / "stage1"


SAMPLE_RATE = 16000
FRAMES_PER_SECOND = 100
CLASSES_NUM = 88
BEGIN_NOTE = 21
SEGMENT_SECONDS = 10.0
SEGMENT_SAMPLES = int(SAMPLE_RATE * SEGMENT_SECONDS)
FRAMES_NUM = int(round(SEGMENT_SECONDS * FRAMES_PER_SECOND)) + 1

REWIND_CURRICULUM_TWO_PHASE = "two_phase_rewind"
SUPPORTED_CURRICULA = ("none", REWIND_CURRICULUM_TWO_PHASE)
SUPPORTED_AUG_PROFILES = ("default", "clean", "phase2_noise_ir")
DEFAULT_REWIND_STEPS = 2000
REWIND_RING_SLACK_STEPS = 64
FROZEN_VELOCITY_OFFSET_WEIGHT = 0.1
PHASE2_IR_RT60_SEC = (0.12, 0.35)


def _regression_targets(events: list[float], frames: int, fps: int) -> np.ndarray:
    """Sample the upper envelope of 50 ms triangles, including nearby outside events."""
    if not events:
        return np.zeros(frames, dtype=np.float32)
    times = np.sort(np.asarray(events, dtype=np.float64))
    grid = np.arange(frames, dtype=np.float64) / fps
    boundaries = (times[:-1] + times[1:]) / 2
    nearest = times[np.searchsorted(boundaries, grid)]
    return np.clip(1.0 - 20.0 * np.abs(grid - nearest), 0.0, 1.0).astype(np.float32)


def compute_regression_roll_1d(raw_offsets: np.ndarray, fps: int = 100) -> np.ndarray:
    """Convert sparse sub-frame onset/offset offsets into Kong triangle targets."""
    indices = np.flatnonzero(raw_offsets < 0.5)
    return _regression_targets(
        (indices / fps + raw_offsets[indices]).tolist(), len(raw_offsets), fps
    )


def estimate_note_velocities(
    mono_16k: np.ndarray,
    notes: list[dict[str, Any]],
    sample_rate: int = SAMPLE_RATE,
) -> list[float]:
    """Estimate physically grounded MIDI velocities [48..118] from note attack RMS."""
    if not notes or mono_16k.size == 0:
        return [90.0] * len(notes)
    song_rms = float(np.sqrt(np.mean(np.square(mono_16k.astype(np.float64))) + 1e-12))
    song_db = 20.0 * math.log10(song_rms + 1e-12)
    win = int(0.060 * sample_rate)
    vels: list[float] = []
    n_samples = len(mono_16k)
    for note in notes:
        i0 = max(0, min(n_samples - 1, int(round(float(note["start"]) * sample_rate))))
        i1 = min(n_samples, max(i0 + 16, i0 + win))
        seg = mono_16k[i0:i1]
        note_rms = float(np.sqrt(np.mean(np.square(seg.astype(np.float64))) + 1e-12))
        note_db = 20.0 * math.log10(note_rms + 1e-12)
        rel_db = note_db - song_db
        vel = 88.0 + 2.2 * rel_db
        vels.append(float(max(48.0, min(118.0, vel))))
    return vels


def build_stage1_segment_targets(
    lead_notes: list[dict[str, Any]],
    lead_velocities: list[float],
    rhythm_only_notes: list[dict[str, Any]],
    start_time: float,
    *,
    segment_seconds: float = SEGMENT_SECONDS,
    fps: int = FRAMES_PER_SECOND,
    timing_shift_sec: float = 0.0,
) -> dict[str, np.ndarray]:
    """Build exact Kong Stage-1 regression targets with rhythm-only mask protection."""
    frames_num = int(round(segment_seconds * fps)) + 1
    onset_roll = np.zeros((frames_num, CLASSES_NUM), dtype=np.float32)
    offset_roll = np.zeros((frames_num, CLASSES_NUM), dtype=np.float32)
    attacks: dict[int, list[float]] = {}
    releases: dict[int, list[float]] = {}
    frame_roll = np.zeros((frames_num, CLASSES_NUM), dtype=np.float32)
    velocity_roll = np.zeros((frames_num, CLASSES_NUM), dtype=np.float32)
    mask_roll = np.ones((frames_num, CLASSES_NUM), dtype=np.float32)

    seg_end = start_time + segment_seconds

    for note, vel in zip(lead_notes, lead_velocities):
        t_on = float(note["start"]) + timing_shift_sec
        t_off = t_on + max(0.04, float(note["duration"]))
        if t_off < start_time - 0.05 or t_on > seg_end + 0.05:
            continue
        p_idx = int(note["pitch"]) - BEGIN_NOTE
        if not (0 <= p_idx < CLASSES_NUM):
            continue
        attacks.setdefault(p_idx, []).append(t_on - start_time)
        releases.setdefault(p_idx, []).append(t_off - start_time)
        bgn_f = int(round((t_on - start_time) * fps))
        fin_f = int(round((t_off - start_time) * fps))

        if fin_f >= 0 and bgn_f < frames_num:
            f0 = max(bgn_f, 0)
            f1 = min(fin_f + 1, frames_num)
            frame_roll[f0:f1, p_idx] = 1.0
            velocity_roll[f0:f1, p_idx] = vel

            if 0 <= bgn_f < frames_num:
                onset_roll[bgn_f, p_idx] = 1.0
            else:
                mask_roll[:f1, p_idx] = 0.0

            if 0 <= fin_f < frames_num:
                offset_roll[fin_f, p_idx] = 1.0
            else:
                mask_roll[f0:, p_idx] = 0.0

    reg_onset_roll = np.zeros((frames_num, CLASSES_NUM), dtype=np.float32)
    reg_offset_roll = np.zeros((frames_num, CLASSES_NUM), dtype=np.float32)
    for k in attacks:
        reg_onset_roll[:, k] = _regression_targets(attacks[k], frames_num, fps)
        reg_offset_roll[:, k] = _regression_targets(releases[k], frames_num, fps)

    for rnote in rhythm_only_notes:
        r_on = float(rnote["start"]) + timing_shift_sec
        r_off = r_on + max(0.05, float(rnote["duration"]))
        if r_off < start_time - 0.06 or r_on > seg_end + 0.06:
            continue
        p_idx = int(rnote["pitch"]) - BEGIN_NOTE
        if not (0 <= p_idx < CLASSES_NUM):
            continue
        f0 = max(0, int(round((r_on - start_time) * fps)) - 5)
        f1 = min(frames_num, int(round((r_off - start_time) * fps)) + 5)
        if f1 > f0:
            non_lead = (frame_roll[f0:f1, p_idx] < 0.5) & (
                reg_onset_roll[f0:f1, p_idx] < 0.05
            )
            mask_roll[f0:f1, p_idx] = np.where(non_lead, 0.0, mask_roll[f0:f1, p_idx])

    return {
        "onset_roll": onset_roll,
        "offset_roll": offset_roll,
        "reg_onset_roll": reg_onset_roll,
        "reg_offset_roll": reg_offset_roll,
        "frame_roll": frame_roll,
        "velocity_roll": velocity_roll,
        "mask_roll": mask_roll,
    }


_PINK_B = np.array(
    [0.049922035, -0.095993537, 0.050612699, -0.004408786], dtype=np.float32
)
_PINK_A = np.array([1.0, -2.494956002, 2.017265875, -0.522189400], dtype=np.float32)


def load_cabinet_irs(
    ir_dir: Path | None,
    *,
    sample_rate: int = SAMPLE_RATE,
    max_ir_seconds: float = 1.0,
) -> list[np.ndarray]:
    """Load mono peak-aligned impulse responses from a directory for zero-lag IR aug."""
    if ir_dir is None or not Path(ir_dir).is_dir():
        return []
    max_samples = max(64, int(round(max_ir_seconds * sample_rate)))
    irs: list[np.ndarray] = []
    for wav_path in sorted(Path(ir_dir).glob("*.wav")):
        try:
            ir, sr = sf.read(str(wav_path), dtype="float32")
            if ir.ndim > 1:
                ir = np.mean(ir, axis=-1, dtype=np.float32)
            if int(sr) != sample_rate and ir.size > 0:
                frac = Fraction(sample_rate, int(sr)).limit_denominator(200)
                ir = resample_poly(ir, frac.numerator, frac.denominator).astype(
                    np.float32
                )
            ir = ir[:max_samples]
            energy = float(np.sqrt(np.sum(ir.astype(np.float64) ** 2)) + 1e-12)
            if ir.size >= 8 and energy > 1e-6:
                irs.append((ir / energy).astype(np.float32))
        except Exception:
            continue
    return irs


def _convolve_zero_lag_ir(wave: np.ndarray, ir: np.ndarray) -> np.ndarray:
    """Convolve waveform with a cabinet/room IR compensated for IR peak delay."""
    if wave.size == 0 or ir.size == 0:
        return wave
    peak_idx = int(np.argmax(np.abs(ir)))
    conv = fftconvolve(wave.astype(np.float32), ir.astype(np.float32), mode="full")
    start = min(peak_idx, max(0, len(conv) - len(wave)))
    out = conv[start : start + len(wave)].astype(np.float32)
    if len(out) < len(wave):
        out = np.pad(out, (0, len(wave) - len(out)))
    orig_rms = float(np.sqrt(np.mean(np.square(wave.astype(np.float64))) + 1e-12))
    out_rms = float(np.sqrt(np.mean(np.square(out.astype(np.float64))) + 1e-12))
    if out_rms > 1e-7:
        out = out * float(orig_rms / out_rms)
    return out


def _apply_guitar_waveform_aug(
    wave: np.ndarray,
    rng: random.Random,
    *,
    ir_bank: list[np.ndarray] | None = None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    y = wave.astype(np.float32, copy=True)
    if rng.random() < 0.85:
        gain_db = rng.uniform(-8.0, 4.0)
        y *= float(10.0 ** (gain_db / 20.0))
    if rng.random() < 0.35 and y.size >= 64:
        b_hp, a_hp = butter(2, 80.0 / (0.5 * float(sample_rate)), btype="highpass")
        y = filtfilt(b_hp, a_hp, y).astype(np.float32)
    if ir_bank and rng.random() < 0.45:
        ir = ir_bank[rng.randrange(len(ir_bank))]
        y = _convolve_zero_lag_ir(y, ir)
    if rng.random() < 0.50:
        alpha = rng.uniform(-0.35, 0.35)
        shifted = np.empty_like(y)
        shifted[0] = y[0]
        shifted[1:] = y[:-1]
        y = y - alpha * shifted
    if rng.random() < 0.25 and y.size > int(0.6 * sample_rate):
        delay_sec = rng.uniform(0.16, 0.48)
        delay_samples = int(round(delay_sec * sample_rate))
        echo_db = rng.uniform(-18.0, -11.0)
        echo_gain = float(10.0 ** (echo_db / 20.0))
        if 0 < delay_samples < y.size:
            y[delay_samples:] = y[delay_samples:] + echo_gain * y[:-delay_samples]
    if rng.random() < 0.30:
        noise_db = rng.uniform(-54.0, -40.0)
        noise_std = float(10.0 ** (noise_db / 20.0))
        white = (
            np.random.default_rng(rng.getrandbits(64))
            .normal(0.0, 1.0, size=y.shape)
            .astype(np.float32)
        )
        if rng.random() < 0.60:
            pink = lfilter(_PINK_B, _PINK_A, white).astype(np.float32)
            pink_std = float(np.std(pink)) + 1e-8
            y += (pink / pink_std) * noise_std
        else:
            y += white * noise_std
    if rng.random() < 0.25 and y.size > 0:
        hum_hz = 60.0 if rng.random() < 0.5 else 50.0
        hum_db = rng.uniform(-52.0, -38.0)
        hum_amp = float(10.0 ** (hum_db / 20.0))
        phase = rng.uniform(0.0, 2.0 * math.pi)
        t_arr = np.arange(y.size, dtype=np.float32) / float(sample_rate)
        hum = np.sin(2.0 * math.pi * hum_hz * t_arr + phase) + 0.35 * np.sin(
            4.0 * math.pi * hum_hz * t_arr + phase
        )
        y += (hum_amp * hum).astype(np.float32)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.99:
        y *= 0.99 / peak
    return y


def make_short_room_ir(
    rng: random.Random,
    sample_rate: int = SAMPLE_RATE,
    *,
    rt60_sec: tuple[float, float] = PHASE2_IR_RT60_SEC,
) -> np.ndarray:
    """Synthesize a peak-normalized short room impulse response (RT60 0.12â€“0.35 s).

    Phase 2 of the two-phase rewind curriculum convolves with these short IRs
    instead of heavy cabinet/piano reverb tails (arXiv:2609.11904 Â§3.2).

    Args:
        rng: Seeded generator driving the noise tail and RT60 draw.
        sample_rate: IR sample rate in Hz.
        rt60_sec: ``(min, max)`` reverberation time bounds in seconds.

    Returns:
        ``(n_samples,)`` float32 IR whose first tap is the direct sound.
    """
    rt60 = float(rng.uniform(float(rt60_sec[0]), float(rt60_sec[1])))
    length = max(64, int(round(rt60 * float(sample_rate))))
    decay = 6.9 / max(0.05, rt60)
    noise = np.array([rng.gauss(0.0, 1.0) for _ in range(length)], dtype=np.float32)
    envelope = np.exp(-decay * (np.arange(length) / float(sample_rate)))
    ir = (noise * envelope).astype(np.float32)
    peak = float(np.max(np.abs(ir)))
    if peak > 1e-9:
        ir /= peak
    ir[0] = 1.0
    return ir


def apply_short_room_ir(
    wave: np.ndarray, ir: np.ndarray, wet: float, sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """Convolve ``wave`` with a short IR, peak-aligned and RMS-matched per mix.

    Args:
        wave: ``(n,)`` float32 dry audio.
        ir: ``(m,)`` float32 impulse response.
        wet: Wet mix ratio in ``[0, 1]``.
        sample_rate: Sample rate in Hz (documentation only).

    Returns:
        ``(n,)`` float32 wet/dry mixed audio at the dry RMS level.
    """
    del sample_rate
    if wave.size == 0 or ir.size == 0:
        return wave.astype(np.float32, copy=True)
    peak_idx = int(np.argmax(np.abs(ir)))
    conv = fftconvolve(wave.astype(np.float32), ir.astype(np.float32), mode="full")
    out = conv[peak_idx : peak_idx + wave.size].astype(np.float32)
    dry_rms = float(np.sqrt(np.mean(np.square(wave.astype(np.float64)))) + 1e-12)
    out_rms = float(np.sqrt(np.mean(np.square(out.astype(np.float64)))) + 1e-12)
    wet_mix = float(np.clip(wet, 0.0, 1.0))
    if out_rms > 1e-9:
        out = out * (dry_rms / out_rms)
    return (wet_mix * out + (1.0 - wet_mix) * wave).astype(np.float32)


def apply_phase2_augment(
    wave: np.ndarray, rng: random.Random, *, sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """Apply the Phase-2 Sim2Real augmentation: stochastic noise + short room IR.

    Per arXiv:2609.11904 Â§3.2 this chain **explicitly excludes** heavy
    parametric EQ and long piano reverb; it applies mild gain jitter,
    stochastic white noise, and short synthesized room IR convolution only.

    Args:
        wave: ``(n,)`` float32 audio.
        rng: Seeded generator.
        sample_rate: Sample rate in Hz.

    Returns:
        ``(n,)`` float32 augmented audio, peak-limited to 0.99.
    """
    y = wave.astype(np.float32, copy=True)
    if y.size == 0:
        return y
    gain_db = rng.uniform(-6.0, 3.0)
    y *= float(10.0 ** (gain_db / 20.0))
    if rng.random() < 0.80:
        noise_db = rng.uniform(-54.0, -38.0)
        noise_std = float(10.0 ** (noise_db / 20.0))
        np_rng = np.random.default_rng(rng.randrange(2**32))
        white = np_rng.standard_normal(y.size).astype(np.float32)
        y += white * noise_std
    if rng.random() < 0.60:
        ir = make_short_room_ir(rng, sample_rate)
        y = apply_short_room_ir(y, ir, rng.uniform(0.25, 0.50), sample_rate)
    peak = float(np.max(np.abs(y)))
    if peak > 0.99:
        y *= 0.99 / peak
    return y


def reference_velocities_uncalibrated(records: list[dict[str, Any]]) -> bool:
    """True when every corpus lead note carries the same explicit MIDI velocity.

    GAPS/GOAT/XML tab exports commonly stamp ``velocity == 100`` on every
    note; such constant references are uncalibrated, so the frozen-velocity
    Sim2Real transfer (arXiv:2606.24912) drops ``loss_velocity`` instead of
    training the velocity head against them. Notes without an explicit
    velocity mean the corpus relies on audio-estimated velocities, which are
    treated as calibrated.

    Args:
        records: Corpus manifest records with ``annotations`` JSON paths.

    Returns:
        ``True`` only when at least one lead note exists and every lead note
        across all records shares one explicit velocity value.
    """
    values: set[float] = set()
    seen = 0
    for rec in records:
        ann_path = rec.get("annotations")
        if not ann_path:
            return False
        try:
            payload = json.loads(Path(str(ann_path)).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(payload, dict):
            return False
        lead_notes = payload.get("lead_notes", [])
        if not isinstance(lead_notes, list):
            return False
        for note in lead_notes:
            if not isinstance(note, dict) or "velocity" not in note:
                return False
            values.add(float(note["velocity"]))
            seen += 1
    return seen > 0 and len(values) == 1


class RewindStepRingBuffer:
    """Disk-backed rolling ring of per-step CPU state checkpoints.

    Phase 1 of the two-phase rewind curriculum pushes one checkpoint per
    optimizer step; when clean validation plateaus, the trainer rewinds to
    ``best_step - rewind_steps`` to escape sharp clean-only minima
    (arXiv:2609.11904 Â§3.2). Entries beyond ``capacity`` evict oldest-first,
    and the ring is reconstructed from disk on resume.

    Attributes:
        ring_dir: Directory holding ``step_<n>.pth`` checkpoints.
        capacity: Maximum retained step checkpoints.
    """

    def __init__(self, ring_dir: Path, capacity: int, *, stride: int = 1) -> None:
        self.ring_dir = Path(ring_dir)
        self.capacity = max(1, int(capacity))
        self.stride = max(1, int(stride))
        self.ring_dir.mkdir(parents=True, exist_ok=True)
        self._steps: list[int] = self._sorted_steps()

    def path_for(self, step: int) -> Path:
        """Return the checkpoint path for one optimizer step."""
        return self.ring_dir / f"step_{int(step):09d}.pth"

    def _sorted_steps(self) -> list[int]:
        steps = []
        for path in self.ring_dir.glob("step_*.pth"):
            try:
                steps.append(int(path.stem.split("_")[1]))
            except (IndexError, ValueError):
                continue
        return sorted(steps)

    def push(self, step: int, state_dict: dict[str, Any]) -> None:
        """Atomically store one CPU state checkpoint and evict beyond capacity."""
        step_i = int(step)
        if self.stride > 1 and step_i != 0 and (step_i % self.stride) != 0:
            return
        cpu_state = {
            key: (value.detach().cpu() if torch.is_tensor(value) else value)
            for key, value in state_dict.items()
        }
        _torch_save_atomic(cpu_state, self.path_for(step_i))
        if step_i not in self._steps:
            self._steps.append(step_i)
            self._steps.sort()
        while len(self._steps) > self.capacity:
            old_step = self._steps.pop(0)
            self.path_for(old_step).unlink(missing_ok=True)

    def get(self, step: int) -> dict[str, Any] | None:
        """Load the checkpoint for ``step`` or return ``None`` when evicted."""
        path = self.path_for(step)
        if not path.is_file():
            return None
        return torch.load(str(path), map_location="cpu", weights_only=False)

    def nearest_step_le(self, target: int) -> int | None:
        """Return the largest retained step ``<= target``, or oldest retained."""
        if not self._steps:
            self._steps = self._sorted_steps()
        if not self._steps:
            return None
        candidates = [s for s in self._steps if s <= int(target)]
        return candidates[-1] if candidates else self._steps[0]

    def earliest_step(self) -> int | None:
        """Return the oldest retained step, or ``None`` for an empty ring."""
        if not self._steps:
            self._steps = self._sorted_steps()
        return self._steps[0] if self._steps else None

    def clear(self) -> None:
        """Delete every checkpoint in the ring directory."""
        for path in self.ring_dir.glob("step_*.pth"):
            path.unlink(missing_ok=True)
        self._steps.clear()


def rewind_target_step(best_step: int, rewind_steps: int) -> int:
    """Return the rewind destination ``best_step - rewind_steps`` clamped at 0.

    Args:
        best_step: Global optimizer step of the best clean-validation checkpoint.
        rewind_steps: Number of steps to rewind (default curriculum: 2000).

    Returns:
        Non-negative destination step for the ring buffer lookup.
    """
    return max(0, int(best_step) - int(rewind_steps))


def apply_pitch_shift_segment(
    wav: np.ndarray,
    start_sample: int,
    lead_notes: list[dict[str, Any]],
    lead_velocities: list[float],
    rhythm_only_notes: list[dict[str, Any]],
    semitones: int,
    *,
    segment_samples: int = SEGMENT_SAMPLES,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[
    np.ndarray,
    list[dict[str, Any]],
    list[float],
    list[dict[str, Any]],
]:
    """Extract a transient-preserving pitch-shifted segment via polyphase resampling.

    Resampling at rate `r = 2^(semitones / 12)` shifts pitch by exact integer
    `semitones` and scales event timestamps/durations by `1 / r` around
    `start_sample / sample_rate` without phase-vocoder transient smearing.
    """
    exact_start = start_sample / float(sample_rate)
    if semitones == 0:
        seg = wav[start_sample : start_sample + segment_samples]
        if len(seg) < segment_samples:
            seg = np.pad(seg, (0, segment_samples - len(seg)))
        else:
            seg = seg.copy()
        return seg, lead_notes, lead_velocities, rhythm_only_notes

    target_rate = 2.0 ** (float(semitones) / 12.0)
    frac = Fraction(target_rate).limit_denominator(200)
    up, down = int(frac.denominator), int(frac.numerator)
    actual_rate = float(down) / float(up)

    src_samples = max(1, int(round(segment_samples * actual_rate)))
    raw = wav[start_sample : start_sample + src_samples]
    if len(raw) < src_samples:
        raw = np.pad(raw, (0, src_samples - len(raw)))
    shifted = resample_poly(raw.astype(np.float32, copy=False), up, down).astype(
        np.float32, copy=False
    )
    if len(shifted) < segment_samples:
        shifted = np.pad(shifted, (0, segment_samples - len(shifted)))
    else:
        shifted = shifted[:segment_samples].copy()

    seg_dur = segment_samples / float(sample_rate)
    src_end = exact_start + (seg_dur + 0.10) * actual_rate
    src_begin = exact_start - 0.10 * actual_rate

    shifted_lead: list[dict[str, Any]] = []
    shifted_vels: list[float] = []
    for note, vel in zip(lead_notes, lead_velocities):
        t0 = float(note["start"])
        dur = max(0.03, float(note["duration"]))
        if t0 + dur < src_begin or t0 > src_end:
            continue
        new_pitch = int(note["pitch"]) + int(semitones)
        if not (BEGIN_NOTE <= new_pitch < BEGIN_NOTE + CLASSES_NUM):
            continue
        shifted_lead.append(
            {
                **note,
                "start": exact_start + (t0 - exact_start) / actual_rate,
                "duration": max(0.03, dur / actual_rate),
                "pitch": new_pitch,
            }
        )
        shifted_vels.append(float(vel))

    shifted_rhythm: list[dict[str, Any]] = []
    for rnote in rhythm_only_notes:
        t0 = float(rnote["start"])
        dur = max(0.03, float(rnote["duration"]))
        if t0 + dur < src_begin or t0 > src_end:
            continue
        new_pitch = int(rnote["pitch"]) + int(semitones)
        if not (BEGIN_NOTE <= new_pitch < BEGIN_NOTE + CLASSES_NUM):
            continue
        shifted_rhythm.append(
            {
                **rnote,
                "start": exact_start + (t0 - exact_start) / actual_rate,
                "duration": max(0.03, dur / actual_rate),
                "pitch": new_pitch,
            }
        )

    return shifted, shifted_lead, shifted_vels, shifted_rhythm


def quantize_start_to_hop_grid(
    start_t: float, max_start: float, hop_sec: float
) -> float:
    """Snap a window start onto the hop grid within ``[0, max_start]``.

    Args:
        start_t: Desired (continuous) window start in seconds.
        max_start: Latest legal window start in seconds.
        hop_sec: Hop between consecutive window starts in seconds.

    Returns:
        Grid-aligned start clamped to ``[0, max_start]``.
    """
    clamped = float(max(0.0, min(float(max_start), float(start_t))))
    if hop_sec <= 0 or max_start <= 0:
        return clamped
    n_grid = int(max_start // hop_sec) + 1
    best = 0.0
    best_dist = abs(clamped)
    for i in range(1, n_grid):
        candidate = i * float(hop_sec)
        dist = abs(candidate - clamped)
        if dist < best_dist:
            best = candidate
            best_dist = dist
    return best


class GuitarCorpusStage1Dataset(Dataset):
    """16kHz guitar corpus guitar stem dataset with automatic lazy sliced WAV loading."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        samples_per_epoch: int = 3200,
        augment: bool = True,
        pitch_shift_semitones: int = 0,
        pitch_shift_prob: float = 0.5,
        preload_audio: bool | None = None,
        ir_bank: list[np.ndarray] | None = None,
        seed: int = 42,
        window_sec: float = SEGMENT_SECONDS,
        hop_sec: float | None = None,
        augmentation_profile: str = "default",
    ) -> None:
        if float(window_sec) <= 0.0:
            raise ValueError("window_sec must be positive")
        resolved_hop = float(window_sec) if hop_sec is None else float(hop_sec)
        if resolved_hop <= 0.0 or resolved_hop > float(window_sec):
            raise ValueError("hop_sec must be positive and not exceed window_sec")
        if augmentation_profile not in SUPPORTED_AUG_PROFILES:
            raise ValueError(
                f"Unsupported augmentation_profile '{augmentation_profile}'; "
                f"expected one of {SUPPORTED_AUG_PROFILES}"
            )
        self.samples_per_epoch = samples_per_epoch
        self.augment = augment
        self.pitch_shift_semitones = max(0, int(pitch_shift_semitones))
        self.pitch_shift_prob = float(max(0.0, min(1.0, pitch_shift_prob)))
        self.ir_bank = list(ir_bank) if ir_bank else []
        self.window_seconds = float(window_sec)
        self.window_samples = int(round(self.window_seconds * SAMPLE_RATE))
        self.frames_num = int(round(self.window_seconds * FRAMES_PER_SECOND)) + 1
        self.hop_seconds = resolved_hop
        self.augmentation_profile = str(augmentation_profile)
        self.preload_audio = (
            bool(preload_audio) if preload_audio is not None else (len(records) <= 250)
        )
        self.rng = random.Random(seed)
        self.songs: list[dict[str, Any]] = []

        for rec in records:
            wav_path, duration, lead_notes, rhythm_only = load_song_labels(
                rec, SAMPLE_RATE
            )
            if self.preload_audio:
                wav, sr = read_stem(wav_path, rec.get("guitar_16k_sha256"))
                assert int(sr) == SAMPLE_RATE, f"Expected 16kHz wav, got {sr}"
                vels: list[float] | None = estimate_note_velocities(
                    wav, lead_notes, sample_rate=SAMPLE_RATE
                )
                dur = len(wav) / float(SAMPLE_RATE)
            else:
                wav = None
                vels = None
                dur = duration
            active_starts = [
                max(
                    0.0,
                    min(dur - self.window_seconds, float(n["start"]) - 2.0),
                )
                for n in lead_notes
            ]
            self.songs.append(
                {
                    "song_id": rec["song_id"],
                    "wav_path": wav_path,
                    "stem_sha256": rec.get("guitar_16k_sha256"),
                    "waveform": wav,
                    "duration": dur,
                    "lead_notes": lead_notes,
                    "lead_velocities": vels,
                    "rhythm_only_notes": rhythm_only,
                    "active_starts": active_starts or [0.0],
                }
            )

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        del idx
        song = self.songs[self.rng.randrange(len(self.songs))]
        max_start = max(0.0, song["duration"] - self.window_seconds)

        if self.rng.random() < 0.85 and song["active_starts"]:
            base_t = song["active_starts"][
                self.rng.randrange(len(song["active_starts"]))
            ]
            start_t = base_t + self.rng.uniform(-4.0, 4.0)
        else:
            start_t = self.rng.uniform(0.0, max_start) if max_start > 0 else 0.0
        if self.hop_seconds < self.window_seconds - 1e-9:
            start_t = quantize_start_to_hop_grid(start_t, max_start, self.hop_seconds)
        else:
            start_t = max(0.0, min(max_start, start_t))

        s0 = int(round(start_t * SAMPLE_RATE))
        exact_start = s0 / float(SAMPLE_RATE)

        semitones = 0
        if (
            self.augment
            and self.augmentation_profile != "clean"
            and self.pitch_shift_semitones > 0
            and self.rng.random() < self.pitch_shift_prob
        ):
            choices = [
                k
                for k in range(
                    -self.pitch_shift_semitones, self.pitch_shift_semitones + 1
                )
                if k != 0
            ]
            if choices:
                semitones = self.rng.choice(choices)

        wav = song["waveform"]
        if wav is not None:
            seg, lead_notes, lead_vels, rhythm_only = apply_pitch_shift_segment(
                wav,
                s0,
                song["lead_notes"],
                song["lead_velocities"],
                song["rhythm_only_notes"],
                semitones,
                segment_samples=self.window_samples,
            )
            target_start = exact_start
        else:
            if semitones == 0:
                src_samples = self.window_samples
            else:
                frac = Fraction(2.0 ** (float(semitones) / 12.0)).limit_denominator(200)
                actual_rate = float(frac.numerator) / float(frac.denominator)
                src_samples = max(1, int(round(self.window_samples * actual_rate)))
            raw_slice = _read_mono_wav_slice(
                song["wav_path"], s0, src_samples, expected=song.get("stem_sha256")
            )
            src_dur = src_samples / float(SAMPLE_RATE)
            rel_lead = [
                {
                    **n,
                    "start": float(n["start"]) - exact_start,
                }
                for n in song["lead_notes"]
                if float(n["start"]) + max(0.03, float(n["duration"]))
                >= exact_start - 0.15
                and float(n["start"]) <= exact_start + src_dur + 0.15
            ]
            rel_rhythm = [
                {
                    **n,
                    "start": float(n["start"]) - exact_start,
                }
                for n in song["rhythm_only_notes"]
                if float(n["start"]) + max(0.03, float(n["duration"]))
                >= exact_start - 0.15
                and float(n["start"]) <= exact_start + src_dur + 0.15
            ]
            local_vels = estimate_note_velocities(
                raw_slice, rel_lead, sample_rate=SAMPLE_RATE
            )
            seg, lead_notes, lead_vels, rhythm_only = apply_pitch_shift_segment(
                raw_slice,
                0,
                rel_lead,
                local_vels,
                rel_rhythm,
                semitones,
                segment_samples=self.window_samples,
            )
            target_start = 0.0

        timing_shift = 0.0
        if self.augment and self.augmentation_profile != "clean":
            if self.augmentation_profile == "phase2_noise_ir":
                seg = apply_phase2_augment(seg, self.rng)
            else:
                seg = _apply_guitar_waveform_aug(seg, self.rng, ir_bank=self.ir_bank)
            timing_shift = self.rng.uniform(-0.004, 0.004)

        targets = build_stage1_segment_targets(
            lead_notes,
            lead_vels,
            rhythm_only,
            target_start,
            timing_shift_sec=timing_shift,
            segment_seconds=self.window_seconds,
        )
        rate = float(Fraction(2.0 ** (semitones / 12.0)).limit_denominator(200))
        recorded = (song["duration"] - exact_start) / rate
        if recorded < self.window_seconds:
            targets["mask_roll"][max(0, math.ceil(recorded * FRAMES_PER_SECOND)) :] = 0
        out: dict[str, torch.Tensor] = {
            "waveform": torch.from_numpy(seg.astype(np.float32))
        }
        for key, arr in targets.items():
            out[key] = torch.from_numpy(arr)
        return out


def _match_pitch_f1(
    est_events: list[dict[str, Any]],
    ref_notes: list[dict[str, Any]],
    *,
    onset_tol: float = 0.050,
) -> tuple[int, int, int]:
    """Return maximum one-to-one onset matches independently per pitch."""
    from collections import defaultdict, deque

    references: dict[int, deque[float]] = defaultdict(deque)
    for note in sorted(ref_notes, key=lambda n: float(n["start"])):
        references[int(note["pitch"])].append(float(note["start"]))
    matched = 0
    for event in sorted(est_events, key=lambda n: float(n["onset_time"])):
        time = float(event["onset_time"])
        remaining = references[int(event["midi_note"])]
        while remaining and remaining[0] < time - onset_tol:
            remaining.popleft()
        if remaining and remaining[0] <= time + onset_tol:
            remaining.popleft()
            matched += 1
    return matched, len(est_events), len(ref_notes)


def predict_song_probs(
    model: torch.nn.Module,
    wav: np.ndarray,
    device: str,
    batch_size: int = 8,
    *,
    use_bf16: bool = False,
) -> dict[str, np.ndarray]:
    """Run 50%-overlap enframe/deframe inference on one full 16kHz mono song."""
    if wav.ndim != 1 or not len(wav) or batch_size < 1:
        raise ValueError("Expected nonempty mono audio and a positive batch size")
    hop = SEGMENT_SAMPLES // 2
    segment_count = 2 * math.ceil(len(wav) / SEGMENT_SAMPLES) - 1
    total_frames = round(len(wav) * FRAMES_PER_SECOND / SAMPLE_RATE) + 1
    hop_frames = (FRAMES_NUM - 1) // 2
    trim = hop_frames // 2
    deframed = {
        key: np.empty((total_frames, CLASSES_NUM), dtype=np.float32)
        for key in (
            "reg_onset_output",
            "reg_offset_output",
            "frame_output",
            "velocity_output",
        )
    }
    model.eval()
    amp_enabled = bool(use_bf16 and str(device).startswith("cuda"))
    with torch.no_grad():
        for first in range(0, segment_count, batch_size):
            count = min(batch_size, segment_count - first)
            batch = np.zeros((count, SEGMENT_SAMPLES), dtype=np.float32)
            for i in range(count):
                start = (first + i) * hop
                audio = wav[start : start + SEGMENT_SAMPLES]
                batch[i, : len(audio)] = audio
            chunk = torch.from_numpy(batch).to(device)
            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(chunk)
            else:
                pred = model(chunk)
            for key, output in deframed.items():
                values = pred[key].detach().float().cpu().numpy()
                if values.shape != (count, FRAMES_NUM, CLASSES_NUM):
                    raise ValueError(
                        f"Unexpected Stage-1 output shape for {key}: {values.shape}"
                    )
                for i in range(count):
                    segment = first + i
                    base = segment * hop_frames
                    left = trim if segment else 0
                    right = (
                        FRAMES_NUM
                        if segment == segment_count - 1
                        else hop_frames + trim
                    )
                    right = min(right, total_frames - base)
                    if left < right:
                        output[base + left : base + right] = values[i, left:right]
            del pred
    return deframed


_predict_song_probs = predict_song_probs


def flatten_rnn_parameters(model: torch.nn.Module) -> None:
    """Compact cuDNN RNN weight parameters into contiguous device memory."""
    for mod in model.modules():
        if isinstance(mod, torch.nn.RNNBase):
            mod.flatten_parameters()


_flatten_rnn_parameters = flatten_rnn_parameters


_Rolls = dict[str, np.ndarray]
_Score = tuple[float, float, float, int, int, int]
_Thresholds = tuple[float, float, float]


def _predict_validation(
    model: torch.nn.Module,
    songs: list[dict[str, Any]],
    device: str,
    batch_size: int,
    use_bf16: bool,
) -> Iterator[_Rolls]:
    flatten_rnn_parameters(model)
    for song in songs:
        wav = song.get("waveform")
        if wav is None:
            wav, _ = read_stem(song["wav_path"], song.get("stem_sha256"))
        yield predict_song_probs(
            model, wav, device, batch_size=batch_size, use_bf16=use_bf16
        )


def _decode_val_events(
    probs: dict[str, np.ndarray], on_th: float, fr_th: float, off_th: float
) -> list[dict[str, Any]]:
    probs_f32 = {k: v.astype(np.float32, copy=False) for k, v in probs.items()}
    if (TART_MIDI_UTILS / "utilities.py").is_file():
        from utilities import RegressionPostProcessor

        processor = RegressionPostProcessor(
            FRAMES_PER_SECOND,
            classes_num=CLASSES_NUM,
            onset_threshold=on_th,
            offset_threshold=off_th,
            frame_threshold=fr_th,
            pedal_offset_threshold=0.2,
        )
        events, _ = processor.output_dict_to_midi_events(probs_f32)
        return list(events)

    from src.ml.tart_stage1 import decode_stage1_regression_events

    return decode_stage1_regression_events(
        probs_f32,
        frames_per_second=FRAMES_PER_SECOND,
        onset_threshold=on_th,
        offset_threshold=off_th,
        frame_threshold=fr_th,
    )


def _decode_grid(
    probs: _Rolls, refs: list[dict[str, Any]], grid: list[_Thresholds], onset_tol: float
) -> list[_Score]:
    """Decode all thresholds for one song, isolating decoder mutations."""
    scores = []
    for onset, frame, offset in grid:
        events = _decode_val_events(probs, onset, frame, offset)
        tp, predicted, actual = _match_pitch_f1(events, refs, onset_tol=onset_tol)
        precision = tp / max(1, predicted)
        recall = tp / max(1, actual)
        f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
        scores.append((f1, precision, recall, tp, predicted, actual))
    return scores


def _score_songs(
    predictions: Iterable[_Rolls],
    references: list[list[dict[str, Any]]],
    grid: list[_Thresholds],
    workers: int,
    onset_tol: float,
) -> Iterator[list[_Score]]:
    """Keep at most one pending song per worker and reduce in manifest order."""

    def tasks() -> Iterator[tuple[_Rolls, list[dict[str, Any]]]]:
        for rolls, notes in zip(predictions, references, strict=True):
            yield (
                {
                    key: np.asarray(value, dtype=np.float16)
                    for key, value in rolls.items()
                },
                notes,
            )

    if not references or not grid:
        raise ValueError("Stage-1 scoring requires songs and threshold settings")
    if workers <= 1:
        for probs, refs in tasks():
            yield _decode_grid(probs, refs, grid, onset_tol)
        return
    pending: deque[Future[list[_Score]]] = deque()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for probs, refs in tasks():
            pending.append(pool.submit(_decode_grid, probs, refs, grid, onset_tol))
            if len(pending) == workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _metrics(decoded: list[_Score]) -> dict[str, float]:
    f1s, precs, recs, hits, predicted, actual = zip(*decoded, strict=True)
    micro_p = sum(hits) / max(1, sum(predicted))
    micro_r = sum(hits) / max(1, sum(actual))
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p else 0.0
    return {
        "mean_f1": round(float(np.mean(f1s)), 4),
        "mean_p": round(float(np.mean(precs)), 4),
        "mean_r": round(float(np.mean(recs)), 4),
        "micro_f1": round(micro_f1, 4),
        "n_songs": len(decoded),
    }


def evaluate_stage1_on_songs(
    model: torch.nn.Module,
    val_songs: list[dict[str, Any]],
    device: str,
    *,
    onset_threshold: float = 0.17,
    frame_threshold: float = 0.29,
    offset_threshold: float = 0.30,
    onset_tol: float = 0.050,
    cached_probs: list[dict[str, np.ndarray]] | None = None,
    decode_workers: int = 12,
    keep_probs: bool = True,
    infer_batch_size: int = 8,
    use_bf16: bool = False,
) -> tuple[dict[str, float], list[dict[str, np.ndarray]]]:
    """Decode all validation songs (in parallel on CPU) and compute @50ms Pitch F1."""
    retained = cached_probs if cached_probs is not None else []

    def predictions() -> Iterator[_Rolls]:
        if cached_probs is not None:
            yield from cached_probs
            return
        for rolls in _predict_validation(
            model, val_songs, device, infer_batch_size, use_bf16
        ):
            if keep_probs:
                retained.append(rolls)
            yield rolls

    workers = min(int(decode_workers), len(val_songs), os.cpu_count() or 1)
    scores = _score_songs(
        predictions(),
        [song["lead_notes"] for song in val_songs],
        [(onset_threshold, frame_threshold, offset_threshold)],
        workers if len(val_songs) >= 4 else 1,
        onset_tol,
    )
    return _metrics([row[0] for row in scores]), retained if keep_probs else []


def _masked_bce(
    output: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    """Compute numerically stable masked (optionally focal) BCE in FP32."""
    p = torch.clamp(output.float(), 1e-6, 1.0 - 1e-6)
    t = target.float()
    m = mask.float()
    elem = -(t * torch.log(p) + (1.0 - t) * torch.log(1.0 - p))
    if focal_gamma > 0.0:
        pt = t * p + (1.0 - t) * (1.0 - p)
        elem = ((1.0 - pt) ** float(focal_gamma)) * elem
    denom = torch.clamp(torch.sum(m), min=1.0)
    return torch.sum(elem * m) / denom


def _stage1_loss(
    output_dict: dict[str, torch.Tensor],
    target_dict: dict[str, torch.Tensor],
    *,
    velocity_weight: float = 0.20,
    aux_loss_weight: float = 0.50,
    focal_gamma: float = 0.0,
    velocity_supervised: bool = True,
    offset_weight: float = 1.0,
) -> torch.Tensor:
    """Compute the Stage-1 regression loss with optional frozen-velocity mode.

    Args:
        output_dict: Model outputs including ``reg_onset_output``,
            ``reg_offset_output``, ``frame_output``, and ``velocity_output``
            (plus ``aux_*`` variants for hFT).
        target_dict: Segment targets including the matching rolls and
            ``mask_roll`` / ``onset_roll`` masks.
        velocity_weight: Weight of the velocity BCE term when supervised.
        aux_loss_weight: Weight of the auxiliary hFT head loss (0 disables).
        focal_gamma: Focal modulation gamma for onset/offset/frame terms.
        velocity_supervised: When ``False`` (frozen velocity submodule on
            constant/uncalibrated reference velocities, arXiv:2606.24912),
            the velocity term is omitted entirely.
        offset_weight: Weight of the offset term; the frozen-velocity loss
            recipe uses ``L = L_onset + 0.1 * L_offset + L_frame``.

    Returns:
        Scalar total loss tensor.
    """
    onset_loss = _masked_bce(
        output_dict["reg_onset_output"],
        target_dict["reg_onset_roll"],
        target_dict["mask_roll"],
        focal_gamma=focal_gamma,
    )
    offset_loss = _masked_bce(
        output_dict["reg_offset_output"],
        target_dict["reg_offset_roll"],
        target_dict["mask_roll"],
        focal_gamma=focal_gamma,
    )
    frame_loss = _masked_bce(
        output_dict["frame_output"],
        target_dict["frame_roll"],
        target_dict["mask_roll"],
        focal_gamma=focal_gamma,
    )
    total = onset_loss + float(offset_weight) * offset_loss + frame_loss
    if velocity_supervised:
        vel_loss = _masked_bce(
            output_dict["velocity_output"],
            target_dict["velocity_roll"] / 128.0,
            target_dict["onset_roll"] * target_dict["mask_roll"],
            focal_gamma=0.0,
        )
        total = total + velocity_weight * vel_loss

    if aux_loss_weight > 0.0 and "aux_reg_onset_output" in output_dict:
        aux_onset = _masked_bce(
            output_dict["aux_reg_onset_output"],
            target_dict["reg_onset_roll"],
            target_dict["mask_roll"],
            focal_gamma=focal_gamma,
        )
        aux_offset = _masked_bce(
            output_dict["aux_reg_offset_output"],
            target_dict["reg_offset_roll"],
            target_dict["mask_roll"],
            focal_gamma=focal_gamma,
        )
        aux_frame = _masked_bce(
            output_dict["aux_frame_output"],
            target_dict["frame_roll"],
            target_dict["mask_roll"],
            focal_gamma=focal_gamma,
        )
        aux_total = aux_onset + float(offset_weight) * aux_offset + aux_frame
        if velocity_supervised:
            aux_vel = _masked_bce(
                output_dict["aux_velocity_output"],
                target_dict["velocity_roll"] / 128.0,
                target_dict["onset_roll"] * target_dict["mask_roll"],
                focal_gamma=0.0,
            )
            aux_total = aux_total + velocity_weight * aux_vel
        total = total + float(aux_loss_weight) * aux_total
    return total


def build_stage1_model(
    arch: str,
    pretrained_ckpt: Path | None = None,
    *,
    tone_conditioning: bool = False,
    tone_dim: int = 128,
) -> tuple[torch.nn.Module, dict[str, torch.Tensor]]:
    """Instantiate a Stage-1 backbone (`kong_crnn` or `hft_transformer`) and load weights."""
    norm_arch = str(arch).strip().lower()
    if norm_arch == "kong_crnn":
        model: torch.nn.Module
        if (TART_MIDI_UTILS / "models.py").is_file():
            from models import Regress_onset_offset_frame_velocity_CRNN

            model = Regress_onset_offset_frame_velocity_CRNN(
                frames_per_second=FRAMES_PER_SECOND, classes_num=CLASSES_NUM
            )
        else:
            from src.ml.tart_stage1 import KongStage1CRNN

            model = KongStage1CRNN(
                frames_per_second=FRAMES_PER_SECOND, classes_num=CLASSES_NUM
            )
        ckpt_path = pretrained_ckpt or DEFAULT_PRETRAINED_STAGE1
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        pre_state = (
            ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        )
        model.load_state_dict(pre_state, strict=True)
        return model, {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }

    if norm_arch == "hft_transformer":
        from src.ml.stage1_hft import (
            DEFAULT_HFT_STATE_DICT,
            DEFAULT_HFT_UPSTREAM_PKL,
            HFTStage1Model,
            load_hft_stage1_weights,
        )

        model = HFTStage1Model(
            frames_per_second=FRAMES_PER_SECOND,
            classes_num=CLASSES_NUM,
            eval_half_stride=True,
            chunk_microbatch=4,
            gradient_checkpointing=True,
            tone_conditioning=tone_conditioning,
            tone_dim=tone_dim,
            input_normalize_dbfs=-12.0 if tone_conditioning else None,
        )
        ckpt_path = pretrained_ckpt
        if ckpt_path is None:
            ckpt_path = (
                DEFAULT_HFT_STATE_DICT
                if DEFAULT_HFT_STATE_DICT.is_file()
                else DEFAULT_HFT_UPSTREAM_PKL
            )
        pre_state = load_hft_stage1_weights(
            model, ckpt_path, strict=not tone_conditioning
        )
        return model, pre_state

    raise ValueError(
        f"Unsupported Stage-1 arch '{arch}'. Expected one of {SUPPORTED_STAGE1_ARCHS}."
    )


def interpolate_stage1_state_dict(
    sd_pre: dict[str, torch.Tensor], sd_ft: dict[str, torch.Tensor], alpha: float
) -> dict[str, torch.Tensor]:
    """Blend compatible tensors while retaining newly initialized weights."""
    return interpolate_wise_ft(sd_pre, sd_ft, alpha, strict=False, allow_unblended=True)


def calibrate_stage1_thresholds_parallel(
    val_probs: Iterable[_Rolls],
    val_refs: list[list[dict[str, Any]]],
    *,
    onset_grid: tuple[float, ...] = (0.12, 0.14, 0.17, 0.21, 0.25),
    frame_grid: tuple[float, ...] = (0.14, 0.16, 0.18, 0.22, 0.26),
    offset_threshold: float = 0.30,
    max_workers: int = 8,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Calibrate Stage-1 post-processor thresholds in parallel using float16 IPC."""
    grid = [(on, frame, offset_threshold) for on in onset_grid for frame in frame_grid]
    cap = 6 if len(val_refs) > 40 else 8
    workers = min(int(max_workers), cap, len(val_refs), os.cpu_count() or 1)
    scores = _score_songs(val_probs, val_refs, grid, workers, 0.050)
    rows = [_metrics(list(column)) for column in zip(*scores, strict=True)]
    winner = max(range(len(rows)), key=lambda i: rows[i]["mean_f1"])
    onset, frame, offset = grid[winner]
    return {
        "onset_threshold": float(onset),
        "frame_threshold": float(frame),
        "offset_threshold": float(offset),
    }, rows[winner]


def train_stage1(
    corpus_dir: Path,
    pretrained_ckpt: Path | None,
    out_dir: Path,
    *,
    arch: str = "kong_crnn",
    epochs: int = 16,
    batch_size: int = 4,
    grad_accum: int = 2,
    samples_per_epoch: int = 3200,
    lr: float | None = None,
    weight_decay: float = 1e-4,
    ema_decay: float = 0.995,
    patience: int = 5,
    pitch_shift_semitones: int | None = None,
    pitch_shift_prob: float = 0.5,
    aux_loss_weight: float = 0.50,
    focal_gamma: float = 0.0,
    use_bf16: bool | None = None,
    max_val_songs: int | None = None,
    preload_audio: bool | None = None,
    seed: int = 42,
    resume: bool = False,
    pause_file: Path | None = None,
    force_gpu_lock: bool = False,
    extra_corpus_dirs: tuple[Path, ...] | list[Path] = (),
    ir_dir: Path | None = None,
    window_sec: float = SEGMENT_SECONDS,
    hop_sec: float | None = None,
    curriculum: str = "none",
    rewind_steps: int = DEFAULT_REWIND_STEPS,
    freeze_velocity: bool = False,
    velocity_uncalibrated: bool | None = None,
    tone_conditioning: bool = False,
    tone_dim: int = 128,
) -> dict[str, Any]:
    """Fine-tune a Stage-1 backbone (`kong_crnn` or `hft_transformer`) on guitar corpus recordings."""
    norm_arch = str(arch).strip().lower()
    if norm_arch not in SUPPORTED_STAGE1_ARCHS:
        raise ValueError(
            f"Unsupported Stage-1 arch '{arch}'. Expected one of {SUPPORTED_STAGE1_ARCHS}."
        )
    norm_curriculum = str(curriculum).strip().lower()
    if norm_curriculum not in SUPPORTED_CURRICULA:
        raise ValueError(
            f"Unsupported Stage-1 curriculum '{curriculum}'. "
            f"Expected one of {SUPPORTED_CURRICULA}."
        )
    hop_sec = window_sec if hop_sec is None else hop_sec
    if float(window_sec) <= 0 or float(hop_sec) <= 0:
        raise ValueError("window_sec and hop_sec must be positive")
    if float(hop_sec) > float(window_sec) + 1e-9:
        raise ValueError("hop_sec must not exceed window_sec")
    if int(rewind_steps) < 0:
        raise ValueError("rewind_steps must be non-negative")

    from src.training.schedule import stage1_schedule

    device = "cuda" if torch.cuda.is_available() else "cpu"
    resolved_lr, resolved_bf16 = stage1_schedule(
        norm_arch, lr, use_bf16, cuda=device == "cuda"
    )
    resolved_ps = (
        int(pitch_shift_semitones)
        if pitch_shift_semitones is not None
        else (2 if norm_arch == "hft_transformer" else 0)
    )
    resolved_pretrained = pretrained_ckpt
    if resolved_pretrained is None:
        resolved_pretrained = (
            DEFAULT_PRETRAINED_HFT
            if norm_arch == "hft_transformer"
            else DEFAULT_PRETRAINED_STAGE1
        )

    seed_training(seed, tf32=True, cudnn_tf32=True)

    infer_batch_size = 2 if norm_arch == "hft_transformer" else 8
    val_onset_th = 0.25 if norm_arch == "hft_transformer" else 0.17
    val_frame_th = 0.20 if norm_arch == "hft_transformer" else 0.29
    cal_onset_grid = (
        (0.14, 0.20, 0.28, 0.36, 0.45, 0.55)
        if norm_arch == "hft_transformer"
        else (0.12, 0.14, 0.17, 0.21, 0.25)
    )
    cal_frame_grid = (
        (0.16, 0.24, 0.34, 0.45)
        if norm_arch == "hft_transformer"
        else (0.14, 0.16, 0.18, 0.22, 0.26)
    )

    state_ckpt_path, best_ckpt_path = training_checkpoints(
        "stage1", out_dir, resume=resume
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    wise_ckpt_path = out_dir / "best_stage1_wise.pth"
    summary_path = out_dir / "stage1_training_summary.json"

    if tone_conditioning and norm_arch != "hft_transformer":
        raise ValueError(
            "SimCLR tone_conditioning is only supported for hft_transformer"
        )
    manifest = json.loads(
        (corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8")
    )
    from src.training.synthetic_augmentation_guard import (
        guard_flat_manifest_synthetic_isolation,
    )

    for extra_dir in extra_corpus_dirs:
        extra_manifest = Path(extra_dir) / "corpus_manifest.json"
        if extra_manifest.is_file():
            extra_rows = json.loads(extra_manifest.read_text(encoding="utf-8"))
            if isinstance(extra_rows, list):
                manifest.extend(extra_rows)
    from src.training.corpus_schema import validate_source_groups

    validate_source_groups(manifest)
    guard_flat_manifest_synthetic_isolation(manifest)
    ir_bank = load_cabinet_irs(ir_dir)
    training_config = dict(
        corpus=fitting_identity(manifest, "guitar_16k"),
        base=sha256(resolved_pretrained),
        cabinet_irs=[hashlib.sha256(ir.tobytes()).hexdigest() for ir in ir_bank],
        architecture=norm_arch,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        samples_per_epoch=samples_per_epoch,
        lr=resolved_lr,
        weight_decay=weight_decay,
        ema_decay=ema_decay,
        patience=patience,
        pitch_shift_semitones=resolved_ps,
        pitch_shift_prob=pitch_shift_prob,
        aux_loss_weight=aux_loss_weight,
        focal_gamma=focal_gamma,
        use_bf16=resolved_bf16,
        max_val_songs=max_val_songs,
        preload_audio=preload_audio,
        seed=seed,
        window_sec=window_sec,
        hop_sec=hop_sec,
        curriculum=norm_curriculum,
        rewind_steps=rewind_steps,
        freeze_velocity=freeze_velocity,
        velocity_uncalibrated=velocity_uncalibrated,
        tone_conditioning=tone_conditioning,
        tone_dim=tone_dim,
    )
    resume_state = (
        load_resume_state(state_ckpt_path, best_ckpt_path, training_config)
        if resume
        else None
    )
    train_recs = [r for r in manifest if r.get("split") == "train"]
    val_recs = [r for r in manifest if r.get("split") == "val"]
    if max_val_songs is not None and int(max_val_songs) > 0:
        val_recs = val_recs[: int(max_val_songs)]
    print(
        f"Stage-1 [{norm_arch}] Corpus: {len(train_recs)} train songs, "
        f"{len(val_recs)} val songs | device={device} bf16={resolved_bf16} "
        f"lr={resolved_lr:.1e} pitch_shift=+-{resolved_ps} (p={pitch_shift_prob:.2f}) "
        f"irs={len(ir_bank)}",
        flush=True,
    )

    train_ds = GuitarCorpusStage1Dataset(
        train_recs,
        samples_per_epoch=samples_per_epoch,
        augment=True,
        pitch_shift_semitones=resolved_ps,
        pitch_shift_prob=pitch_shift_prob,
        preload_audio=preload_audio,
        ir_bank=ir_bank,
        window_sec=window_sec,
        hop_sec=hop_sec,
        seed=seed,
    )
    val_ds = GuitarCorpusStage1Dataset(
        val_recs,
        samples_per_epoch=max(1, len(val_recs)),
        augment=False,
        preload_audio=False
        if (preload_audio is False or len(val_recs) > 250)
        else preload_audio,
        seed=seed + 1,
        window_sec=window_sec,
        hop_sec=hop_sec,
    )
    print(
        f"Stage-1 Audio IO: train={'preloaded' if train_ds.preload_audio else 'lazy_sliced'}, "
        f"val={'preloaded' if val_ds.preload_audio else 'lazy_sliced'}",
        flush=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    model: Any = None
    ema_model: Any = None
    optimizer: Any = None
    scheduler: Any = None
    gpu_lock: ManagedTrainingSession | None = None
    if device == "cuda":
        gpu_lock = ManagedTrainingSession(
            f"stage1_train[{norm_arch}]", force=force_gpu_lock
        )
        gpu_lock.acquire()
    try:
        model, pre_state = build_stage1_model(
            norm_arch,
            resolved_pretrained,
            tone_conditioning=tone_conditioning,
            tone_dim=tone_dim,
        )
        if sha256(resolved_pretrained) != training_config["base"]:
            raise ValueError("Changed Stage-1 weights while loading")
        model.to(device)
        _flatten_rnn_parameters(model)

        frozen_velocity_params = 0
        drop_velocity_loss = False
        reference_velocity_constant = False
        if freeze_velocity:
            frozen_velocity_params = freeze_velocity_submodule(model)
            reference_velocity_constant = (
                reference_velocities_uncalibrated(train_recs + val_recs)
                if velocity_uncalibrated is None
                else bool(velocity_uncalibrated)
            )
            drop_velocity_loss = reference_velocity_constant
            print(
                f"[FreezeVelocity] Froze {frozen_velocity_params:,} velocity "
                f"parameters (BN/dropout forced to eval); reference velocities "
                f"constant={reference_velocity_constant} -> "
                f"loss_velocity {'DROPPED (L = L_onset + 0.1 * L_offset + L_frame)' if drop_velocity_loss else 'kept'}",
                flush=True,
            )

        ema_model = copy.deepcopy(model).eval()
        ema = EMAWeights(ema_model, ema_decay)
        _flatten_rnn_parameters(ema_model)
        for p in ema_model.parameters():
            p.requires_grad_(False)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=resolved_lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
        )
        grad_accum = max(1, int(grad_accum))
        steps_per_epoch = max(1, math.ceil(len(train_loader) / float(grad_accum)))
        total_steps = max(1, epochs * steps_per_epoch)
        warmup_steps = steps_per_epoch

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(
                max(1, total_steps - warmup_steps)
            )
            return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

        curriculum_phase = 1
        rewind_done = False
        best_step = 0
        start_epoch = 1
        train_finished = False
        if resume_state is not None:
            st = resume_state
            saved_arch = str(st.get("arch", "kong_crnn")).lower()
            if saved_arch != norm_arch:
                raise ValueError(
                    f"Cannot resume arch={norm_arch} from checkpoint saved with arch={saved_arch}"
                )
            model.load_state_dict(st["model"], strict=True)
            ema_model.load_state_dict(st["ema_model"], strict=True)
            _flatten_rnn_parameters(model)
            _flatten_rnn_parameters(ema_model)
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            start_epoch = int(st["epoch"]) + 1
            global_step = int(st["global_step"])
            best_f1 = float(st["best_f1"])
            best_source = str(st["best_source"])
            no_improve = int(st["no_improve"])
            history = list(st["history"])
            base_metrics = dict(st["base_metrics"])
            best_file = BestCheckpoint(best_ckpt_path, st["best_checkpoint_sha256"])
            restore_training_rng(st["rng_state"], train_ds.rng)
            train_finished = bool(st.get("train_finished", False))
            curriculum_phase = int(st.get("curriculum_phase", 1))
            rewind_done = bool(st.get("rewind_done", False))
            best_step = int(st.get("best_step", 0))
            if curriculum_phase == 2:
                train_ds.augmentation_profile = "phase2_noise_ir"
            print(
                f"[Resume] Restored Stage-1 [{norm_arch}] epoch {st['epoch']}/{epochs} "
                f"(best Val F1={best_f1:.4f}, no_improve={no_improve}, "
                f"finished={train_finished})",
                flush=True,
            )
        else:
            base_metrics, _ = evaluate_stage1_on_songs(
                model,
                val_ds.songs,
                device,
                onset_threshold=val_onset_th,
                frame_threshold=val_frame_th,
                keep_probs=False,
                infer_batch_size=infer_batch_size,
                use_bf16=resolved_bf16,
            )
            print(f"[Epoch 00 Pretrained] Val@50ms: {base_metrics}", flush=True)
            best_f1 = base_metrics["mean_f1"]
            best_source = "pretrained"
            _torch_save_atomic(
                {
                    "arch": norm_arch,
                    "iteration": 0,
                    "epoch": 0,
                    "model": model.state_dict(),
                    "val_metrics": base_metrics,
                    "source": "pretrained",
                },
                best_ckpt_path,
            )
            best_file = BestCheckpoint(best_ckpt_path, sha256(best_ckpt_path))
            history = [
                {
                    "epoch": 0,
                    "train_loss": None,
                    "val_raw": base_metrics,
                    "val_ema": base_metrics,
                }
            ]
            global_step = 0
            no_improve = 0

        ring: RewindStepRingBuffer | None = None
        if (
            norm_curriculum == REWIND_CURRICULUM_TWO_PHASE
            and not train_finished
            and not rewind_done
        ):
            steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, grad_accum)))
            ring_stride = max(1, int(rewind_steps) // 25)
            required_span = (
                int(rewind_steps)
                + int(patience) * steps_per_epoch
                + REWIND_RING_SLACK_STEPS
            )
            ring_capacity = max(4, math.ceil(required_span / ring_stride) + 2)
            ring = RewindStepRingBuffer(
                out_dir / "rewind_ring",
                capacity=ring_capacity,
                stride=ring_stride,
            )

        if not train_finished:
            for epoch in range(start_epoch, epochs + 1):
                if pause_file is not None and pause_file.exists():
                    print(
                        f"Pause sentinel detected ({pause_file}); pausing Stage-1 "
                        f"before epoch {epoch}/{epochs}.",
                        flush=True,
                    )
                    return {
                        "paused": True,
                        "arch": norm_arch,
                        "last_epoch": epoch - 1,
                        "best_f1": best_f1,
                        "best_source": best_source,
                        "state_checkpoint": str(state_ckpt_path),
                    }

                t0 = time.perf_counter()
                model.train()
                _flatten_rnn_parameters(model)
                loss_sum = 0.0
                n_batches = 0
                optimizer.zero_grad(set_to_none=True)

                for b_idx, batch in enumerate(train_loader, start=1):
                    wave = batch["waveform"].to(device, non_blocking=True)
                    targets = {
                        k: v.to(device, non_blocking=True)
                        for k, v in batch.items()
                        if k != "waveform"
                    }
                    if resolved_bf16 and device == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            out = model(wave)
                    else:
                        out = model(wave)
                    loss = _stage1_loss(
                        out,
                        targets,
                        aux_loss_weight=aux_loss_weight,
                        focal_gamma=focal_gamma,
                        velocity_supervised=not drop_velocity_loss,
                        offset_weight=(
                            FROZEN_VELOCITY_OFFSET_WEIGHT if drop_velocity_loss else 1.0
                        ),
                    )
                    (loss / float(grad_accum)).backward()
                    loss_sum += float(loss.item())
                    n_batches += 1

                    if b_idx % grad_accum == 0 or b_idx == len(train_loader):
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        global_step += 1

                        ema.update(model)

                        if ring is not None:
                            ring.push(global_step, model.state_dict())

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                avg_loss = loss_sum / max(1, n_batches)
                raw_m, _ = evaluate_stage1_on_songs(
                    model,
                    val_ds.songs,
                    device,
                    onset_threshold=val_onset_th,
                    frame_threshold=val_frame_th,
                    keep_probs=False,
                    infer_batch_size=infer_batch_size,
                    use_bf16=resolved_bf16,
                )
                ema_m, _ = evaluate_stage1_on_songs(
                    ema_model,
                    val_ds.songs,
                    device,
                    onset_threshold=val_onset_th,
                    frame_threshold=val_frame_th,
                    keep_probs=False,
                    infer_batch_size=infer_batch_size,
                    use_bf16=resolved_bf16,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                dt = time.perf_counter() - t0
                cur_lr = optimizer.param_groups[0]["lr"]

                print(
                    f"[Epoch {epoch:02d}/{epochs}] loss={avg_loss:.4f} lr={cur_lr:.2e} ({dt:.1f}s) | "
                    f"ValRaw F1={raw_m['mean_f1']:.4f} (P={raw_m['mean_p']:.3f} R={raw_m['mean_r']:.3f}) | "
                    f"ValEMA F1={ema_m['mean_f1']:.4f} (P={ema_m['mean_p']:.3f} R={ema_m['mean_r']:.3f})",
                    flush=True,
                )
                history.append(
                    {
                        "epoch": epoch,
                        "train_loss": round(avg_loss, 5),
                        "lr": cur_lr,
                        "val_raw": raw_m,
                        "val_ema": ema_m,
                    }
                )

                best_epoch_f1 = max(raw_m["mean_f1"], ema_m["mean_f1"])
                if best_epoch_f1 > best_f1 + 1e-4:
                    best_f1 = best_epoch_f1
                    best_step = global_step
                    use_ema = ema_m["mean_f1"] >= raw_m["mean_f1"]
                    best_source = f"epoch_{epoch}_{'ema' if use_ema else 'raw'}"
                    chosen_model = ema_model if use_ema else model
                    chosen_metrics = ema_m if use_ema else raw_m
                    best_file.stage(
                        {
                            "arch": norm_arch,
                            "iteration": global_step,
                            "epoch": epoch,
                            "model": chosen_model.state_dict(),
                            "val_metrics": chosen_metrics,
                            "source": best_source,
                        },
                    )
                    print(
                        f"  -> Saved new best Stage-1 checkpoint ({best_source}, Val F1={best_f1:.4f})",
                        flush=True,
                    )
                    no_improve = 0
                else:
                    no_improve += 1

                stop_early = no_improve >= patience
                if (
                    stop_early
                    and ring is not None
                    and curriculum_phase == 1
                    and not rewind_done
                    and epoch < epochs
                ):
                    target = rewind_target_step(best_step, int(rewind_steps))
                    chosen_step = ring.nearest_step_le(target)
                    rewind_state = (
                        ring.get(chosen_step) if chosen_step is not None else None
                    )
                    rewind_from = chosen_step if chosen_step is not None else target
                    if rewind_state is not None:
                        model.load_state_dict(rewind_state, strict=True)
                        ema_model.load_state_dict(rewind_state, strict=True)
                        _flatten_rnn_parameters(model)
                        _flatten_rnn_parameters(ema_model)
                        optimizer.state.clear()
                        scheduler.last_epoch = max(0, int(rewind_from) - 1)
                        ring.clear()
                        ring = None
                        curriculum_phase = 2
                        rewind_done = True
                        no_improve = 0
                        stop_early = False
                        train_ds.augmentation_profile = "phase2_noise_ir"
                        print(
                            f"  [Two-phase rewind] Clean plateau at epoch {epoch}: "
                            f"rewound step {global_step} -> {rewind_from} "
                            f"(best clean step {best_step} - {rewind_steps}); "
                            f"Phase 2 = stochastic noise + short room IR "
                            f"(no heavy parametric EQ / long piano reverb)",
                            flush=True,
                        )
                    else:
                        print(
                            f"  [Two-phase rewind] Clean plateau at epoch {epoch} "
                            f"but the ring buffer is empty; stopping early.",
                            flush=True,
                        )
                train_finished = stop_early or (epoch >= epochs)
                _torch_save_atomic(
                    {
                        "arch": norm_arch,
                        "epoch": epoch,
                        "global_step": global_step,
                        "model": model.state_dict(),
                        "ema_model": ema_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "best_f1": best_f1,
                        "best_source": best_source,
                        "no_improve": no_improve,
                        "history": history,
                        "base_metrics": base_metrics,
                        "train_finished": train_finished,
                        "curriculum": norm_curriculum,
                        "curriculum_phase": curriculum_phase,
                        "rewind_done": rewind_done,
                        "best_step": best_step,
                        "window_sec": float(window_sec),
                        "hop_sec": float(hop_sec),
                        "best_checkpoint_sha256": best_file.digest,
                        "previous_best_sha256": best_file.previous,
                        "rng_state": capture_training_rng(train_ds.rng),
                        "training_config": training_config,
                    },
                    state_ckpt_path,
                )
                best_file.publish()

                if stop_early:
                    print(
                        f"  Early stopping at epoch {epoch} (patience={patience})",
                        flush=True,
                    )
                    break

                if (
                    not train_finished
                    and pause_file is not None
                    and pause_file.exists()
                ):
                    print(
                        f"Pause sentinel detected ({pause_file}); saved resumable "
                        f"Stage-1 state after epoch {epoch}/{epochs}.",
                        flush=True,
                    )
                    return {
                        "paused": True,
                        "arch": norm_arch,
                        "last_epoch": epoch,
                        "best_f1": best_f1,
                        "best_source": best_source,
                        "state_checkpoint": str(state_ckpt_path),
                    }

        if ring is not None:
            ring.clear()

        train_ds.songs.clear()
        gc.collect()
        best_file.verify()
        best_ck = torch.load(str(best_ckpt_path), map_location="cpu", weights_only=True)
        ft_state = best_ck["model"]
        val_refs = [s["lead_notes"] for s in val_ds.songs]

        print(
            "\nCalibrating Stage-1 (onset_threshold, frame_threshold) + WiSE-FT check...",
            flush=True,
        )
        wise_sweep: list[dict[str, Any]] = []
        best_alpha = 1.0
        best_th: dict[str, float] = {}
        best_cal_metrics: dict[str, Any] = {"mean_f1": -1.0}
        best_wise_state = ft_state
        wise_alphas = (1.0, 0.90) if norm_arch == "hft_transformer" else (1.0, 0.85)

        for alpha in wise_alphas:
            cand_state = interpolate_stage1_state_dict(pre_state, ft_state, alpha)
            model.load_state_dict(cand_state, strict=True)
            model.to(device).eval()
            val_probs = _predict_validation(
                model, val_ds.songs, device, infer_batch_size, resolved_bf16
            )
            cand_th, cand_metrics = calibrate_stage1_thresholds_parallel(
                val_probs,
                val_refs,
                onset_grid=cal_onset_grid,
                frame_grid=cal_frame_grid,
            )
            wise_sweep.append(
                {
                    "alpha": alpha,
                    "thresholds": cand_th,
                    "val_metrics": cand_metrics,
                }
            )
            print(
                f"  [WiSE alpha={alpha:.2f}] Val@50ms: {cand_metrics} | th={cand_th}",
                flush=True,
            )
            if float(cand_metrics["mean_f1"]) > float(best_cal_metrics["mean_f1"]):
                best_alpha = alpha
                best_th = cand_th
                best_cal_metrics = cand_metrics
                best_wise_state = cand_state

        _torch_save_atomic(
            {
                "arch": norm_arch,
                "alpha": best_alpha,
                "iteration": best_ck.get("iteration", 0),
                "epoch": best_ck.get("epoch", 0),
                "model": best_wise_state,
                "val_metrics": best_cal_metrics,
                "source": best_source,
                "calibrated_thresholds": best_th,
            },
            wise_ckpt_path,
        )
        print(
            f"Saved Best Calibrated Stage-1 [{norm_arch}] (alpha={best_alpha:.2f}) -> {wise_ckpt_path}",
            flush=True,
        )

        meta = {
            "paused": False,
            "arch": norm_arch,
            "checkpoint": str(best_ckpt_path),
            "wise_checkpoint": str(wise_ckpt_path),
            "best_wise_alpha": best_alpha,
            "pretrained_checkpoint": str(resolved_pretrained),
            "pitch_shift_semitones": resolved_ps,
            "pitch_shift_prob": pitch_shift_prob,
            "aux_loss_weight": aux_loss_weight,
            "focal_gamma": focal_gamma,
            "use_bf16": resolved_bf16,
            "lr": resolved_lr,
            "device": device,
            "gradient_checkpointing": norm_arch == "hft_transformer",
            "chunk_microbatch": 4 if norm_arch == "hft_transformer" else None,
            "tf32": bool(torch.backends.cuda.matmul.allow_tf32)
            if device == "cuda"
            else False,
            "tone_conditioning": bool(tone_conditioning),
            "tone_dim": int(tone_dim),
            "train_songs": len(train_recs),
            "val_songs": len(val_recs),
            "pretrained_val_metrics": base_metrics,
            "best_source": best_source,
            "best_val_metrics_default_th": best_ck["val_metrics"],
            "best_val_metrics_calibrated": best_cal_metrics,
            "calibrated_thresholds": best_th,
            "wise_sweep": wise_sweep,
            "history": history,
            "window_sec": float(window_sec),
            "hop_sec": float(hop_sec),
            "curriculum": norm_curriculum,
            "rewind_steps": int(rewind_steps),
            "curriculum_phase": curriculum_phase,
            "freeze_velocity_submodule": bool(freeze_velocity),
            "frozen_velocity_params": frozen_velocity_params,
            "velocity_loss_dropped": drop_velocity_loss,
            "reference_velocity_constant": reference_velocity_constant,
        }
        _write_json_atomic(summary_path, meta)
        return meta
    finally:
        del model, ema_model, optimizer, scheduler
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        if gpu_lock is not None:
            gpu_lock.release()


def main() -> None:
    """CLI entry point for TART Stage-1 guitar corpus fine-tuning."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arch",
        type=str,
        default="kong_crnn",
        choices=SUPPORTED_STAGE1_ARCHS,
        help="Stage-1 backbone architecture (`kong_crnn` or `hft_transformer`).",
    )
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--extra-corpus-dir", type=Path, action="append", default=[])
    parser.add_argument("--ir-dir", type=Path, default=None)
    parser.add_argument("--pretrained", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--samples-per-epoch", type=int, default=3200)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--pitch-shift-semitones", type=int, default=None)
    parser.add_argument("--pitch-shift-prob", type=float, default=0.5)
    parser.add_argument("--aux-loss-weight", type=float, default=0.50)
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    parser.add_argument("--bf16", action="store_true", default=None)
    parser.add_argument("--no-bf16", dest="bf16", action="store_false")
    parser.add_argument("--max-val-songs", type=int, default=None)
    parser.add_argument("--preload-audio", action="store_true", default=None)
    parser.add_argument("--lazy-audio", dest="preload_audio", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pause-file", type=Path, default=None)
    parser.add_argument("--force-gpu-lock", action="store_true")
    parser.add_argument(
        "--window-sec",
        type=float,
        default=SEGMENT_SECONDS,
        help="Training window length in seconds (e.g. 30.0).",
    )
    parser.add_argument(
        "--hop-sec",
        type=float,
        default=None,
        help="Window-start hop in seconds; defaults to --window-sec when omitted.",
    )
    parser.add_argument(
        "--curriculum",
        type=str,
        default="none",
        choices=SUPPORTED_CURRICULA,
        help="Training curriculum (`two_phase_rewind` = clean phase 1 + "
        "rewind + noise/short-IR phase 2 per arXiv:2609.11904 Â§3.2).",
    )
    parser.add_argument(
        "--rewind-steps",
        type=int,
        default=DEFAULT_REWIND_STEPS,
        help="Optimizer steps to rewind before the best clean step on plateau.",
    )
    parser.add_argument(
        "--freeze-velocity-submodule",
        action="store_true",
        help="Freeze the Kong velocity CRNN for Sim2Real transfer "
        "(arXiv:2606.24912); drops loss_velocity when reference MIDI "
        "velocities are constant/uncalibrated.",
    )
    parser.add_argument(
        "--velocity-uncalibrated",
        action="store_true",
        default=None,
        help="Force the uncalibrated-reference verdict instead of auto-detecting "
        "constant explicit velocities in corpus annotations.",
    )
    parser.add_argument(
        "--tone-conditioning",
        action="store_true",
        help="Enable SimCLR amp-tone cross-attention conditioning (hFT only).",
    )
    parser.add_argument("--tone-dim", type=int, default=128)
    args = parser.parse_args()
    meta = train_stage1(
        args.corpus_dir,
        args.pretrained,
        args.out_dir,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        samples_per_epoch=args.samples_per_epoch,
        lr=args.lr,
        patience=args.patience,
        pitch_shift_semitones=args.pitch_shift_semitones,
        pitch_shift_prob=args.pitch_shift_prob,
        aux_loss_weight=args.aux_loss_weight,
        focal_gamma=args.focal_gamma,
        use_bf16=args.bf16,
        max_val_songs=args.max_val_songs,
        preload_audio=args.preload_audio,
        seed=args.seed,
        resume=args.resume,
        pause_file=args.pause_file,
        force_gpu_lock=args.force_gpu_lock,
        extra_corpus_dirs=args.extra_corpus_dir,
        ir_dir=args.ir_dir,
        window_sec=args.window_sec,
        hop_sec=args.window_sec if args.hop_sec is None else args.hop_sec,
        curriculum=args.curriculum,
        rewind_steps=args.rewind_steps,
        freeze_velocity=args.freeze_velocity_submodule,
        velocity_uncalibrated=args.velocity_uncalibrated,
        tone_conditioning=args.tone_conditioning,
        tone_dim=args.tone_dim,
    )
    if meta.get("paused"):
        sys.exit(2)


if __name__ == "__main__":
    main()
