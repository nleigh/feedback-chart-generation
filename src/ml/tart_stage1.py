"""Native in-repo Stage-1 guitar transcription (Kong CRNN & hFT-Transformer).

Replaces the external ``scratch/tart-trial`` subprocess and ``torchlibrosa``
dependency with pure PyTorch + librosa STFT/Logmel layers whose parameter and
buffer names match existing Stage-1 checkpoints 1-to-1.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pretty_midi
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ml.stage1_hft import (
    HFTStage1Model,
    detect_stage1_arch,
    extract_hft_state_dict,
    load_hft_stage1_weights,
)
from src.utils.device import resolve_torch_device
from src.utils.safe_torch import safe_torch_load

STAGE1_SAMPLE_RATE = 16000
STAGE1_FRAMES_PER_SECOND = 100
STAGE1_CLASSES_NUM = 88
STAGE1_BEGIN_NOTE = 21
STAGE1_VELOCITY_SCALE = 128


class _NativeDFTSTFT(nn.Module):
    """Pure-PyTorch 1D-conv STFT matching ``torchlibrosa.stft.STFT`` state_dict keys."""

    def __init__(
        self,
        n_fft: int = 2048,
        hop_length: int = 160,
        win_length: int = 2048,
        center: bool = True,
        pad_mode: str = "reflect",
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.center = center
        self.pad_mode = pad_mode

        n_freqs = n_fft // 2 + 1
        self.conv_real = nn.Conv1d(
            1, n_freqs, kernel_size=n_fft, stride=hop_length, padding=0, bias=False
        )
        self.conv_imag = nn.Conv1d(
            1, n_freqs, kernel_size=n_fft, stride=hop_length, padding=0, bias=False
        )

        window = librosa.filters.get_window("hann", win_length, fftbins=True)
        window = librosa.util.pad_center(window, size=n_fft)
        fourier_basis = np.fft.fft(np.eye(n_fft))[:n_freqs]
        real_w = (np.real(fourier_basis) * window[None, :]).astype(np.float32)[
            :, None, :
        ]
        imag_w = (np.imag(fourier_basis) * window[None, :]).astype(np.float32)[
            :, None, :
        ]
        self.conv_real.weight.data.copy_(torch.from_numpy(real_w))
        self.conv_imag.weight.data.copy_(torch.from_numpy(imag_w))
        self.conv_real.weight.requires_grad_(False)
        self.conv_imag.weight.requires_grad_(False)

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = waveform[:, None, :]
        if self.center:
            x = F.pad(x, (self.n_fft // 2, self.n_fft // 2), mode=self.pad_mode)
        real = self.conv_real(x).transpose(1, 2)[:, None, :, :]
        imag = self.conv_imag(x).transpose(1, 2)[:, None, :, :]
        return real, imag


class NativeSpectrogram(nn.Module):
    """Power spectrogram layer matching ``torchlibrosa.stft.Spectrogram``."""

    def __init__(
        self,
        n_fft: int = 2048,
        hop_length: int = 160,
        win_length: int = 2048,
        center: bool = True,
        pad_mode: str = "reflect",
        power: float = 2.0,
    ) -> None:
        super().__init__()
        self.power = power
        self.stft = _NativeDFTSTFT(
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            center=center,
            pad_mode=pad_mode,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        real, imag = self.stft(waveform)
        mag_sq = real.pow(2) + imag.pow(2)
        if self.power == 2.0:
            return mag_sq
        return mag_sq.clamp(min=1e-10).pow(self.power / 2.0)


class NativeLogmelFilterBank(nn.Module):
    """Log-mel filterbank matching ``torchlibrosa.stft.LogmelFilterBank``."""

    melW: torch.Tensor

    def __init__(
        self,
        sr: int = STAGE1_SAMPLE_RATE,
        n_fft: int = 2048,
        n_mels: int = 229,
        fmin: float = 30.0,
        fmax: float = 8000.0,
        ref: float = 1.0,
        amin: float = 1e-10,
        top_db: float | None = None,
    ) -> None:
        super().__init__()
        self.ref = float(ref)
        self.amin = float(amin)
        self.top_db = top_db
        mel_basis = librosa.filters.mel(
            sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
        ).T.astype(np.float32)
        self.register_buffer("melW", torch.from_numpy(mel_basis))

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        mel = torch.matmul(spec, self.melW)
        log_mel = 10.0 * torch.log10(torch.clamp(mel, min=self.amin))
        log_mel = log_mel - 10.0 * math.log10(max(self.amin, self.ref))
        if self.top_db is not None:
            max_val = log_mel.amax(dim=(-2, -1), keepdim=True)
            log_mel = torch.maximum(log_mel, max_val - float(self.top_db))
        return log_mel


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, momentum: float) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False,
        )
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels, momentum=momentum)
        self.bn2 = nn.BatchNorm2d(out_channels, momentum=momentum)

    def forward(
        self, x: torch.Tensor, pool_size: tuple[int, int] = (1, 2)
    ) -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool_size)


class _AcousticCRNN(nn.Module):
    def __init__(self, classes_num: int, midfeat: int, momentum: float) -> None:
        super().__init__()
        self.conv_block1 = _ConvBlock(1, 48, momentum)
        self.conv_block2 = _ConvBlock(48, 64, momentum)
        self.conv_block3 = _ConvBlock(64, 96, momentum)
        self.conv_block4 = _ConvBlock(96, 128, momentum)
        self.fc5 = nn.Linear(midfeat, 768, bias=False)
        self.bn5 = nn.BatchNorm1d(768, momentum=momentum)
        self.gru = nn.GRU(
            input_size=768,
            hidden_size=256,
            num_layers=2,
            bias=True,
            batch_first=True,
            dropout=0.0,
            bidirectional=True,
        )
        self.fc = nn.Linear(512, classes_num, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.dropout(self.conv_block1(x, (1, 2)), p=0.2, training=self.training)
        x = F.dropout(self.conv_block2(x, (1, 2)), p=0.2, training=self.training)
        x = F.dropout(self.conv_block3(x, (1, 2)), p=0.2, training=self.training)
        x = F.dropout(self.conv_block4(x, (1, 2)), p=0.2, training=self.training)
        x = x.transpose(1, 2).flatten(2)
        x = torch.relu(self.bn5(self.fc5(x).transpose(1, 2)).transpose(1, 2))
        x = F.dropout(x, p=0.5, training=self.training)
        x, _ = self.gru(x)
        x = F.dropout(x, p=0.5, training=self.training)
        return torch.sigmoid(self.fc(x))


class KongStage1CRNN(nn.Module):
    """Native PyTorch port of Kong's high-resolution onset/offset/frame/velocity CRNN."""

    def __init__(
        self,
        frames_per_second: int = STAGE1_FRAMES_PER_SECOND,
        classes_num: int = STAGE1_CLASSES_NUM,
    ) -> None:
        super().__init__()
        hop_size = STAGE1_SAMPLE_RATE // frames_per_second
        mel_bins = 229
        midfeat = 1792
        momentum = 0.01

        self.spectrogram_extractor = NativeSpectrogram(
            n_fft=2048,
            hop_length=hop_size,
            win_length=2048,
            center=True,
            pad_mode="reflect",
            power=2.0,
        )
        self.logmel_extractor = NativeLogmelFilterBank(
            sr=STAGE1_SAMPLE_RATE,
            n_fft=2048,
            n_mels=mel_bins,
            fmin=30.0,
            fmax=STAGE1_SAMPLE_RATE // 2,
            ref=1.0,
            amin=1e-10,
            top_db=None,
        )
        self.bn0 = nn.BatchNorm2d(mel_bins, momentum=momentum)
        self.frame_model = _AcousticCRNN(classes_num, midfeat, momentum)
        self.reg_onset_model = _AcousticCRNN(classes_num, midfeat, momentum)
        self.reg_offset_model = _AcousticCRNN(classes_num, midfeat, momentum)
        self.velocity_model = _AcousticCRNN(classes_num, midfeat, momentum)

        self.reg_onset_gru = nn.GRU(
            input_size=classes_num * 2,
            hidden_size=256,
            num_layers=1,
            bias=True,
            batch_first=True,
            dropout=0.0,
            bidirectional=True,
        )
        self.reg_onset_fc = nn.Linear(512, classes_num, bias=True)
        self.frame_gru = nn.GRU(
            input_size=classes_num * 3,
            hidden_size=256,
            num_layers=1,
            bias=True,
            batch_first=True,
            dropout=0.0,
            bidirectional=True,
        )
        self.frame_fc = nn.Linear(512, classes_num, bias=True)

    def forward(self, waveform: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.spectrogram_extractor(waveform)
        x = self.logmel_extractor(x)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)

        frame_out = self.frame_model(x)
        reg_onset_out = self.reg_onset_model(x)
        reg_offset_out = self.reg_offset_model(x)
        vel_out = self.velocity_model(x)

        onset_in = torch.cat(
            (reg_onset_out, (reg_onset_out**0.5) * vel_out.detach()), dim=2
        )
        onset_h, _ = self.reg_onset_gru(onset_in)
        onset_h = F.dropout(onset_h, p=0.5, training=self.training)
        reg_onset_out = torch.sigmoid(self.reg_onset_fc(onset_h))

        frame_in = torch.cat(
            (frame_out, reg_onset_out.detach(), reg_offset_out.detach()), dim=2
        )
        frame_h, _ = self.frame_gru(frame_in)
        frame_h = F.dropout(frame_h, p=0.5, training=self.training)
        frame_out = torch.sigmoid(self.frame_fc(frame_h))

        return {
            "reg_onset_output": reg_onset_out,
            "reg_offset_output": reg_offset_out,
            "frame_output": frame_out,
            "velocity_output": vel_out,
        }


def _force_velocity_eval_hook(module: nn.Module, args: Any) -> None:
    """Keep a frozen velocity submodule in eval mode across parent ``train()`` calls."""
    del args
    module.eval()


def freeze_velocity_submodule(model: nn.Module) -> int:
    """Freeze the Kong Stage-1 velocity CRNN for Sim2Real transfer.

    Implements the frozen-velocity recommendation of arXiv:2606.24912: set
    ``requires_grad = False`` on every ``velocity_model`` parameter and force
    its BatchNorms (and dropout) to eval mode on each forward, so pretrained
    velocity statistics transfer to real guitar corpora instead of being
    overwritten by constant/uncalibrated reference velocities. The pre-hook
    survives later ``model.train()`` calls.

    Args:
        model: Kong Stage-1 model exposing a ``velocity_model`` submodule
            (upstream ``Regress_onset_offset_frame_velocity_CRNN`` or the
            native :class:`KongStage1CRNN`).

    Returns:
        Number of velocity parameters frozen.

    Raises:
        ValueError: If the model has no ``velocity_model`` submodule. The hFT
            Stage-1 predicts velocity through decoder heads and must not be
            partially frozen this way.
    """
    velocity_model = getattr(model, "velocity_model", None)
    if not isinstance(velocity_model, nn.Module):
        raise ValueError(
            "freeze_velocity_submodule requires a Kong Stage-1 model with a "
            "`velocity_model` submodule; hFT Stage-1 predicts velocity via "
            "decoder heads and cannot be frozen this way"
        )
    frozen = 0
    for param in velocity_model.parameters():
        param.requires_grad_(False)
        frozen += int(param.numel())
    velocity_model.eval()
    if not getattr(velocity_model, "_velocity_freeze_registered", False):
        velocity_model.register_forward_pre_hook(_force_velocity_eval_hook)
        setattr(velocity_model, "_velocity_freeze_registered", True)
    return frozen


def _note_detection_with_onset_offset_regress(
    frame_output: np.ndarray,
    onset_output: np.ndarray,
    onset_shift_output: np.ndarray,
    offset_output: np.ndarray,
    offset_shift_output: np.ndarray,
    velocity_output: np.ndarray,
    frame_threshold: float,
) -> list[list[float]]:
    """Decode per-pitch onset/offset/frame tracks into frame-indexed note tuples."""
    output_tuples: list[list[float]] = []
    bgn: int | None = None
    frame_disappear: int | None = None
    offset_occur: int | None = None
    n_frames = onset_output.shape[0]

    for i in range(n_frames):
        if onset_output[i] == 1:
            if bgn:
                fin = max(i - 1, 0)
                output_tuples.append(
                    [
                        float(bgn),
                        float(fin),
                        float(onset_shift_output[bgn]),
                        0.0,
                        float(velocity_output[bgn]),
                    ]
                )
                frame_disappear, offset_occur = None, None
            bgn = i

        if bgn and i > bgn:
            if frame_output[i] <= frame_threshold and not frame_disappear:
                frame_disappear = i
            if offset_output[i] == 1 and not offset_occur:
                offset_occur = i
            if frame_disappear:
                if offset_occur and (offset_occur - bgn) > (
                    frame_disappear - offset_occur
                ):
                    fin = offset_occur
                else:
                    fin = frame_disappear
                output_tuples.append(
                    [
                        float(bgn),
                        float(fin),
                        float(onset_shift_output[bgn]),
                        float(offset_shift_output[fin]),
                        float(velocity_output[bgn]),
                    ]
                )
                bgn, frame_disappear, offset_occur = None, None, None
            if bgn and (i - bgn >= 600 or i == n_frames - 1):
                fin = i
                output_tuples.append(
                    [
                        float(bgn),
                        float(fin),
                        float(onset_shift_output[bgn]),
                        float(offset_shift_output[fin]),
                        float(velocity_output[bgn]),
                    ]
                )
                bgn, frame_disappear, offset_occur = None, None, None

    output_tuples.sort(key=lambda pair: pair[0])
    return output_tuples


def decode_stage1_regression_events(
    output_dict: dict[str, np.ndarray],
    *,
    frames_per_second: int = STAGE1_FRAMES_PER_SECOND,
    onset_threshold: float = 0.21,
    offset_threshold: float = 0.30,
    frame_threshold: float = 0.14,
    min_note_duration: float = 0.03,
) -> list[dict[str, Any]]:
    """Convert Stage-1 probability matrices to MIDI note event dicts."""

    def _binarize(
        reg: np.ndarray, threshold: float, neighbour: int = 1
    ) -> tuple[np.ndarray, np.ndarray]:
        binary = np.zeros_like(reg)
        shifts = np.zeros_like(reg)
        frames_num, classes_num = reg.shape
        for k in range(classes_num):
            x = reg[:, k]
            for n in range(neighbour, frames_num - neighbour):
                if x[n] > threshold and x[n] >= x[n - 1] and x[n] >= x[n + 1]:
                    binary[n, k] = 1.0
                    denom = (
                        (x[n] - x[n + 1]) if x[n - 1] > x[n + 1] else (x[n] - x[n - 1])
                    )
                    shifts[n, k] = (
                        ((x[n + 1] - x[n - 1]) / denom / 2.0)
                        if abs(denom) > 1e-7
                        else 0.0
                    )
        return binary, shifts

    onset_bin, onset_shift = _binarize(
        output_dict["reg_onset_output"], onset_threshold, 1
    )
    offset_bin, offset_shift = _binarize(
        output_dict["reg_offset_output"], offset_threshold, 1
    )
    frame_out = output_dict["frame_output"]
    vel_out = output_dict["velocity_output"]
    classes_num = frame_out.shape[-1]

    events: list[dict[str, Any]] = []
    for key_idx in range(classes_num):
        tuples = _note_detection_with_onset_offset_regress(
            frame_output=frame_out[:, key_idx],
            onset_output=onset_bin[:, key_idx],
            onset_shift_output=onset_shift[:, key_idx],
            offset_output=offset_bin[:, key_idx],
            offset_shift_output=offset_shift[:, key_idx],
            velocity_output=vel_out[:, key_idx],
            frame_threshold=frame_threshold,
        )
        midi_pitch = key_idx + STAGE1_BEGIN_NOTE
        for bgn, fin, on_s, off_s, vel in tuples:
            onset_sec = max(0.0, (bgn + on_s) / float(frames_per_second))
            offset_sec = max(onset_sec, (fin + off_s) / float(frames_per_second))
            if (offset_sec - onset_sec) < min_note_duration:
                continue
            velocity = max(1, min(127, int(round(vel * STAGE1_VELOCITY_SCALE))))
            events.append(
                {
                    "onset_time": float(onset_sec),
                    "offset_time": float(offset_sec),
                    "midi_note": int(midi_pitch),
                    "velocity": velocity,
                }
            )
    events.sort(key=lambda ev: (ev["onset_time"], ev["midi_note"]))
    return events


def write_stage1_events_to_midi(
    events: list[dict[str, Any]],
    midi_path: Path,
) -> Path:
    """Write decoded Stage-1 note events to a standard single-track MIDI file."""
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=27, name="Electric Guitar")
    for ev in events:
        start = max(0.0, float(ev["onset_time"]))
        end = max(start + 0.01, float(ev["offset_time"]))
        inst.notes.append(
            pretty_midi.Note(
                velocity=max(1, min(127, int(ev.get("velocity", 80)))),
                pitch=max(0, min(127, int(ev["midi_note"]))),
                start=start,
                end=end,
            )
        )
    pm.instruments.append(inst)
    midi_path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(midi_path))
    return midi_path


def _enframe_audio(audio: np.ndarray, segment_samples: int) -> np.ndarray:
    step = segment_samples // 2
    chunks = []
    ptr = 0
    while ptr + segment_samples <= audio.shape[1]:
        chunks.append(audio[:, ptr : ptr + segment_samples])
        ptr += step
    return np.concatenate(chunks, axis=0)


def _deframe_predictions(x: np.ndarray) -> np.ndarray:
    if x.shape[0] == 1:
        return x[0]
    trimmed = x[:, :-1, :]
    n_seg, seg_len, classes = trimmed.shape
    q1 = seg_len // 4
    q3 = (seg_len * 3) // 4
    parts = [trimmed[0, :q3, :]]
    for i in range(1, n_seg - 1):
        parts.append(trimmed[i, q1:q3, :])
    parts.append(trimmed[-1, q1:, :])
    return np.concatenate(parts, axis=0).reshape(-1, classes)


def transcribe_stage1_native(
    audio_path: Path,
    checkpoint_path: Path,
    midi_path: Path,
    *,
    stage1_arch: str = "auto",
    onset_threshold: float = 0.21,
    frame_threshold: float = 0.14,
    offset_threshold: float = 0.30,
    corroboration_midi: Path | None = None,
    device: str | None = None,
    segment_samples: int = STAGE1_SAMPLE_RATE * 10,
) -> list[dict[str, Any]]:
    """Run native in-repo Stage-1 transcription (Kong CRNN or hFT-Transformer)."""
    resolved_device = device or resolve_torch_device()
    is_pkl = str(checkpoint_path).lower().endswith(".pkl")
    if is_pkl:
        checkpoint: Any = {
            "arch": "hft_transformer",
            "model": extract_hft_state_dict(checkpoint_path),
        }
    else:
        checkpoint = safe_torch_load(checkpoint_path, map_location="cpu")

    norm_type = str(stage1_arch or "auto").strip().lower()
    detected = detect_stage1_arch(checkpoint)
    use_hft = norm_type in ("hft_transformer", "hftstage1model") or (
        norm_type in ("auto", "regress_onset_offset_frame_velocity_crnn")
        and detected == "hft_transformer"
    )

    model: nn.Module
    if use_hft:
        hft = HFTStage1Model(
            frames_per_second=STAGE1_FRAMES_PER_SECOND,
            classes_num=STAGE1_CLASSES_NUM,
            eval_half_stride=True,
            chunk_microbatch=4,
            gradient_checkpointing=False,
        )
        sd = (
            checkpoint["model"]
            if isinstance(checkpoint, dict) and "model" in checkpoint
            else checkpoint
        )
        load_hft_stage1_weights(hft, sd)
        model = hft
    else:
        crnn = KongStage1CRNN(
            frames_per_second=STAGE1_FRAMES_PER_SECOND,
            classes_num=STAGE1_CLASSES_NUM,
        )
        sd = (
            checkpoint["model"]
            if isinstance(checkpoint, dict) and "model" in checkpoint
            else checkpoint
        )
        crnn.load_state_dict(sd, strict=False)
        model = crnn

    model.to(resolved_device).eval()

    audio, _ = librosa.load(str(audio_path), sr=STAGE1_SAMPLE_RATE, mono=True)
    audio_2d = audio[None, :].astype(np.float32)
    audio_len = audio_2d.shape[1]
    pad_len = (
        int(math.ceil(audio_len / float(segment_samples))) * segment_samples - audio_len
    )
    if pad_len > 0:
        audio_2d = np.concatenate(
            (audio_2d, np.zeros((1, pad_len), dtype=np.float32)), axis=1
        )
    segments = _enframe_audio(audio_2d, segment_samples)

    accum: dict[str, list[np.ndarray]] = {}
    batch_size = 2 if (use_hft and resolved_device.startswith("cuda")) else 1
    with torch.no_grad():
        for start_i in range(0, len(segments), batch_size):
            batch_t = torch.from_numpy(segments[start_i : start_i + batch_size]).to(
                resolved_device
            )
            if use_hft and resolved_device.startswith("cuda"):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(batch_t)
            else:
                out = model(batch_t)
            for key, val in out.items():
                if key.startswith("aux_"):
                    continue
                accum.setdefault(key, []).append(val.float().cpu().numpy())

    n_audio_frames = (
        int(round(audio_len * STAGE1_FRAMES_PER_SECOND / float(STAGE1_SAMPLE_RATE))) + 1
    )
    output_dict = {
        key: _deframe_predictions(np.concatenate(chunks, axis=0))[:n_audio_frames]
        for key, chunks in accum.items()
    }

    if corroboration_midi is not None and corroboration_midi.is_file():
        from src.ml.muscriptor_transcriber import fuse_stage1_probs_with_midi

        output_dict, _ = fuse_stage1_probs_with_midi(
            output_dict,
            corroboration_midi,
            fps=STAGE1_FRAMES_PER_SECOND,
        )

    events = decode_stage1_regression_events(
        output_dict,
        frames_per_second=STAGE1_FRAMES_PER_SECOND,
        onset_threshold=onset_threshold,
        offset_threshold=offset_threshold,
        frame_threshold=frame_threshold,
    )
    write_stage1_events_to_midi(events, midi_path)
    return events
