"""Sony hFT-Transformer (ISMIR 2023) Stage-1 drop-in backbone for TART transcription.

Implements a modernized, device-agnostic, SDPA-accelerated PyTorch port of Sony's
Hierarchical Frequency-Time Transformer (`Model_SPEC2MIDI`) with exact `strict=True`
weight compatibility against the official MAESTRO-V3 checkpoint (`model_016_003.pkl` /
`hft_maestro_v3_state_dict.pt`) and a Stage-1 wrapper matching Kong CRNN's waveform-in,
100 fps multi-roll output contract.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import pickle
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
import torchaudio

from src.config import resolve_models_dir
from src.ml.hft_tone_conditioning import (
    TONE_EMBEDDING_DIM,
    ToneConditionEncoder,
    ToneCrossAttention,
    crop_tone_window,
    normalize_to_dbfs,
)
from src.utils.safe_torch import safe_torch_load

DEFAULT_HFT_STATE_DICT = (
    resolve_models_dir() / "hft-transformer" / "hft_maestro_v3_state_dict.pt"
)
DEFAULT_HFT_UPSTREAM_PKL = (
    resolve_models_dir()
    / "hft-transformer"
    / "checkpoint"
    / "checkpoint"
    / "MAESTRO-V3"
    / "model_016_003.pkl"
)
DEFAULT_HFT_UPSTREAM_DIR = resolve_models_dir() / "hft-transformer" / "upstream"


@dataclass(frozen=True)
class HFTConfig:
    """Hyperparameters matching Sony's ISMIR 2023 MAESTRO-V3 hFT-Transformer."""

    sample_rate: int = 16000
    n_fft: int = 2048
    win_length: int = 2048
    hop_length: int = 256
    n_mels: int = 256
    log_offset: float = 1e-8
    margin_b: int = 32
    margin_f: int = 32
    n_frame: int = 128
    n_note: int = 88
    n_velocity: int = 128
    cnn_channel: int = 4
    cnn_kernel: int = 5
    hid_dim: int = 256
    pf_dim: int = 512
    enc_layers: int = 3
    dec_layers: int = 3
    enc_heads: int = 4
    dec_heads: int = 4
    dropout: float = 0.1
    frames_per_second: int = 100

    @property
    def min_value(self) -> float:
        """Return log-mel floor fill value used for context margin padding."""
        return float(math.log(self.log_offset))

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-safe dictionary."""
        return asdict(self)


class MultiHeadAttentionLayer(nn.Module):
    """Multi-head attention using PyTorch SDPA with Sony hFT parameter names."""

    def __init__(self, hid_dim: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if hid_dim % n_heads != 0:
            raise ValueError(
                f"hid_dim ({hid_dim}) must be divisible by n_heads ({n_heads})"
            )
        self.hid_dim = hid_dim
        self.n_heads = n_heads
        self.head_dim = hid_dim // n_heads
        self.fc_q = nn.Linear(hid_dim, hid_dim)
        self.fc_k = nn.Linear(hid_dim, hid_dim)
        self.fc_v = nn.Linear(hid_dim, hid_dim)
        self.fc_o = nn.Linear(hid_dim, hid_dim)
        self.dropout_p = float(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        """Compute multi-head scaled dot-product attention."""
        batch_size = query.shape[0]
        q = (
            self.fc_q(query)
            .view(batch_size, -1, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.fc_k(key)
            .view(batch_size, -1, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.fc_v(value)
            .view(batch_size, -1, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        drop_p = self.dropout_p if self.training else 0.0
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.hid_dim)
        return self.fc_o(x)


class PositionwiseFeedforwardLayer(nn.Module):
    """Two-layer ReLU feed-forward block matching Sony hFT parameter names."""

    def __init__(self, hid_dim: int, pf_dim: int, dropout: float) -> None:
        super().__init__()
        self.fc_1 = nn.Linear(hid_dim, pf_dim)
        self.fc_2 = nn.Linear(pf_dim, hid_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply position-wise MLP."""
        return self.fc_2(self.dropout(F.relu(self.fc_1(x))))


class EncoderLayer(nn.Module):
    """Transformer encoder block with shared post-residual LayerNorm (Sony parity)."""

    def __init__(self, hid_dim: int, n_heads: int, pf_dim: int, dropout: float) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(hid_dim)
        self.self_attention = MultiHeadAttentionLayer(hid_dim, n_heads, dropout)
        self.positionwise_feedforward = PositionwiseFeedforwardLayer(
            hid_dim, pf_dim, dropout
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        """Run self-attention and feed-forward sub-layers."""
        src = self.layer_norm(src + self.dropout(self.self_attention(src, src, src)))
        src = self.layer_norm(src + self.dropout(self.positionwise_feedforward(src)))
        return src


class DecoderLayerZero(nn.Module):
    """First frequency-to-pitch cross-attention decoder layer (no self-attention)."""

    def __init__(self, hid_dim: int, n_heads: int, pf_dim: int, dropout: float) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(hid_dim)
        self.encoder_attention = MultiHeadAttentionLayer(hid_dim, n_heads, dropout)
        self.positionwise_feedforward = PositionwiseFeedforwardLayer(
            hid_dim, pf_dim, dropout
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, enc_src: torch.Tensor, trg: torch.Tensor) -> torch.Tensor:
        """Cross-attend pitch queries against frequency bins."""
        trg = self.layer_norm(
            trg + self.dropout(self.encoder_attention(trg, enc_src, enc_src))
        )
        trg = self.layer_norm(trg + self.dropout(self.positionwise_feedforward(trg)))
        return trg


class DecoderLayer(nn.Module):
    """Frequency-to-pitch decoder layer with pitch self-attention and cross-attention."""

    def __init__(self, hid_dim: int, n_heads: int, pf_dim: int, dropout: float) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(hid_dim)
        self.self_attention = MultiHeadAttentionLayer(hid_dim, n_heads, dropout)
        self.encoder_attention = MultiHeadAttentionLayer(hid_dim, n_heads, dropout)
        self.positionwise_feedforward = PositionwiseFeedforwardLayer(
            hid_dim, pf_dim, dropout
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, enc_src: torch.Tensor, trg: torch.Tensor) -> torch.Tensor:
        """Run pitch self-attention, frequency cross-attention, and feed-forward."""
        trg = self.layer_norm(trg + self.dropout(self.self_attention(trg, trg, trg)))
        trg = self.layer_norm(
            trg + self.dropout(self.encoder_attention(trg, enc_src, enc_src))
        )
        trg = self.layer_norm(trg + self.dropout(self.positionwise_feedforward(trg)))
        return trg


class EncoderSpec2Midi(nn.Module):
    """First-hierarchy temporal-conv + frequency-axis Transformer encoder."""

    def __init__(self, cfg: HFTConfig) -> None:
        super().__init__()
        self.n_frame = cfg.n_frame
        self.n_bin = cfg.n_mels
        self.cnn_channel = cfg.cnn_channel
        self.cnn_kernel = cfg.cnn_kernel
        self.hid_dim = cfg.hid_dim
        self.n_proc = cfg.margin_b + cfg.margin_f + 1
        self.cnn_dim = self.cnn_channel * (self.n_proc - (self.cnn_kernel - 1))

        self.conv = nn.Conv2d(1, self.cnn_channel, kernel_size=(1, self.cnn_kernel))
        self.tok_embedding_freq = nn.Linear(self.cnn_dim, self.hid_dim)
        self.pos_embedding_freq = nn.Embedding(self.n_bin, self.hid_dim)
        self.layers_freq = nn.ModuleList(
            [
                EncoderLayer(self.hid_dim, cfg.enc_heads, cfg.pf_dim, cfg.dropout)
                for _ in range(cfg.enc_layers)
            ]
        )
        self.tone_adapters: nn.ModuleList | None = None
        self.dropout = nn.Dropout(cfg.dropout)
        self._scale_freq = math.sqrt(float(self.hid_dim))

    def enable_tone_conditioning(self, tone_dim: int = TONE_EMBEDDING_DIM) -> None:
        """Attach zero-initialized tone cross-attention adapters to frequency-axis blocks.

        Adapters are identity at initialization (zeroed output projection), so
        Sony ``strict=True`` state-dict parity is preserved until they are
        trained. Calling this twice is a no-op.

        Args:
            tone_dim: Tone embedding width (128 per T-R26-7 spec).
        """
        if self.tone_adapters is None:
            self.tone_adapters = nn.ModuleList(
                [
                    ToneCrossAttention(self.hid_dim, int(tone_dim))
                    for _ in range(len(self.layers_freq))
                ]
            )

    def forward(
        self,
        spec_in: torch.Tensor,
        tone: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode spectrogram chunk `(B, n_bin, margin_b + n_frame + margin_f)`.

        Args:
            spec_in: Padded log-mel chunk.
            tone: Optional `(B, tone_dim)` SimCLR tone embeddings injected via
                cross-attention into the Stage-1 frequency-axis blocks.

        Returns:
            `(B, n_frames, n_bin, hid_dim)` encoded frequency frames.

        Raises:
            ValueError: If `tone` is passed before `enable_tone_conditioning()`.
        """
        batch_size = spec_in.shape[0]
        spec = spec_in.unfold(2, self.n_proc, 1).permute(0, 2, 1, 3).contiguous()
        n_frames = spec.shape[1]

        spec_cnn = spec.reshape(batch_size * n_frames, 1, self.n_bin, self.n_proc)
        spec_cnn = self.conv(spec_cnn).permute(0, 2, 1, 3).contiguous()
        spec_cnn_freq = spec_cnn.reshape(
            batch_size * n_frames, self.n_bin, self.cnn_dim
        )

        spec_emb_freq = self.tok_embedding_freq(spec_cnn_freq)
        pos_freq = torch.arange(self.n_bin, device=spec_in.device).unsqueeze(0)
        spec_freq = self.dropout(
            (spec_emb_freq * self._scale_freq) + self.pos_embedding_freq(pos_freq)
        )

        tone_expanded: torch.Tensor | None = None
        if tone is not None:
            if self.tone_adapters is None:
                raise ValueError(
                    "Call enable_tone_conditioning() before passing tone embeddings"
                )
            tone_expanded = tone.repeat_interleave(n_frames, dim=0)
        for index, layer_freq in enumerate(self.layers_freq):
            spec_freq = layer_freq(spec_freq)
            if tone_expanded is not None and self.tone_adapters is not None:
                spec_freq = self.tone_adapters[index](spec_freq, tone_expanded)
        return spec_freq.reshape(batch_size, n_frames, self.n_bin, self.hid_dim)


class DecoderSpec2Midi(nn.Module):
    """Frequency-to-pitch cross-attention decoder + time-axis Transformer encoder."""

    def __init__(self, cfg: HFTConfig) -> None:
        super().__init__()
        self.n_note = cfg.n_note
        self.n_frame = cfg.n_frame
        self.n_velocity = cfg.n_velocity
        self.n_bin = cfg.n_mels
        self.hid_dim = cfg.hid_dim
        self.dropout = nn.Dropout(cfg.dropout)

        self.pos_embedding_freq = nn.Embedding(self.n_note, self.hid_dim)
        self.layer_zero_freq = DecoderLayerZero(
            self.hid_dim, cfg.dec_heads, cfg.pf_dim, cfg.dropout
        )
        self.layers_freq = nn.ModuleList(
            [
                DecoderLayer(self.hid_dim, cfg.dec_heads, cfg.pf_dim, cfg.dropout)
                for _ in range(cfg.dec_layers - 1)
            ]
        )

        self.fc_onset_freq = nn.Linear(self.hid_dim, 1)
        self.fc_offset_freq = nn.Linear(self.hid_dim, 1)
        self.fc_mpe_freq = nn.Linear(self.hid_dim, 1)
        self.fc_velocity_freq = nn.Linear(self.hid_dim, self.n_velocity)

        self._scale_time = math.sqrt(float(self.hid_dim))
        self.pos_embedding_time = nn.Embedding(self.n_frame, self.hid_dim)
        self.layers_time = nn.ModuleList(
            [
                EncoderLayer(self.hid_dim, cfg.dec_heads, cfg.pf_dim, cfg.dropout)
                for _ in range(cfg.dec_layers)
            ]
        )

        self.fc_onset_time = nn.Linear(self.hid_dim, 1)
        self.fc_offset_time = nn.Linear(self.hid_dim, 1)
        self.fc_mpe_time = nn.Linear(self.hid_dim, 1)
        self.fc_velocity_time = nn.Linear(self.hid_dim, self.n_velocity)

        self.tone_adapters: nn.ModuleList | None = None

    def enable_tone_conditioning(self, tone_dim: int = TONE_EMBEDDING_DIM) -> None:
        """Attach zero-initialized tone adapters to the frequency/pitch-axis blocks.

        Only the frequency-to-pitch cross-attention decoder blocks receive
        tone conditioning; the Stage-2 temporal Transformer blocks
        (`layers_time`) are intentionally left unmodified per T-R26-7.
        Calling this twice is a no-op.

        Args:
            tone_dim: Tone embedding width (128 per T-R26-7 spec).
        """
        if self.tone_adapters is None:
            self.tone_adapters = nn.ModuleList(
                [
                    ToneCrossAttention(self.hid_dim, int(tone_dim))
                    for _ in range(1 + len(self.layers_freq))
                ]
            )

    def forward(
        self,
        enc_spec: torch.Tensor,
        tone: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Decode pitch activations from encoded frequency frames `(B, T, F, D)`.

        Args:
            enc_spec: Encoded frequency frames from `EncoderSpec2Midi`.
            tone: Optional `(B, tone_dim)` SimCLR tone embeddings injected via
                cross-attention strictly into the frequency/pitch-axis blocks;
                the Stage-2 temporal blocks stay unmodified.

        Returns:
            Dual-hierarchy activation dict (see class docstring).

        Raises:
            ValueError: If `tone` is passed before `enable_tone_conditioning()`.
        """
        batch_size, n_frames, _, _ = enc_spec.shape
        enc_flat = enc_spec.reshape(batch_size * n_frames, self.n_bin, self.hid_dim)

        tone_flat: torch.Tensor | None = None
        if tone is not None:
            if self.tone_adapters is None:
                raise ValueError(
                    "Call enable_tone_conditioning() before passing tone embeddings"
                )
            tone_flat = tone.repeat_interleave(n_frames, dim=0)

        pos_note = torch.arange(self.n_note, device=enc_spec.device).unsqueeze(0)
        midi_freq = self.pos_embedding_freq(pos_note).expand(
            batch_size * n_frames, -1, -1
        )
        midi_freq = self.layer_zero_freq(enc_flat, midi_freq)
        if tone_flat is not None and self.tone_adapters is not None:
            midi_freq = self.tone_adapters[0](midi_freq, tone_flat)
        for index, layer_freq in enumerate(self.layers_freq):
            midi_freq = layer_freq(enc_flat, midi_freq)
            if tone_flat is not None and self.tone_adapters is not None:
                midi_freq = self.tone_adapters[index + 1](midi_freq, tone_flat)

        onset_a = torch.sigmoid(
            self.fc_onset_freq(midi_freq).reshape(batch_size, n_frames, self.n_note)
        )
        offset_a = torch.sigmoid(
            self.fc_offset_freq(midi_freq).reshape(batch_size, n_frames, self.n_note)
        )
        mpe_a = torch.sigmoid(
            self.fc_mpe_freq(midi_freq).reshape(batch_size, n_frames, self.n_note)
        )
        vel_logits_a = self.fc_velocity_freq(midi_freq).reshape(
            batch_size, n_frames, self.n_note, self.n_velocity
        )

        midi_time = (
            midi_freq.reshape(batch_size, n_frames, self.n_note, self.hid_dim)
            .permute(0, 2, 1, 3)
            .contiguous()
            .reshape(batch_size * self.n_note, n_frames, self.hid_dim)
        )
        pos_time = torch.arange(n_frames, device=enc_spec.device).unsqueeze(0)
        midi_time = self.dropout(
            (midi_time * self._scale_time) + self.pos_embedding_time(pos_time)
        )
        for layer_time in self.layers_time:
            midi_time = layer_time(midi_time)

        onset_b = torch.sigmoid(
            self.fc_onset_time(midi_time)
            .reshape(batch_size, self.n_note, n_frames)
            .permute(0, 2, 1)
            .contiguous()
        )
        offset_b = torch.sigmoid(
            self.fc_offset_time(midi_time)
            .reshape(batch_size, self.n_note, n_frames)
            .permute(0, 2, 1)
            .contiguous()
        )
        mpe_b = torch.sigmoid(
            self.fc_mpe_time(midi_time)
            .reshape(batch_size, self.n_note, n_frames)
            .permute(0, 2, 1)
            .contiguous()
        )
        vel_logits_b = (
            self.fc_velocity_time(midi_time)
            .reshape(batch_size, self.n_note, n_frames, self.n_velocity)
            .permute(0, 2, 1, 3)
            .contiguous()
        )

        return {
            "onset_a": onset_a,
            "offset_a": offset_a,
            "mpe_a": mpe_a,
            "vel_logits_a": vel_logits_a,
            "onset_b": onset_b,
            "offset_b": offset_b,
            "mpe_b": mpe_b,
            "vel_logits_b": vel_logits_b,
        }


class ModelSpec2Midi(nn.Module):
    """Exact state-dict parity port of Sony's `Model_SPEC2MIDI`."""

    def __init__(self, cfg: HFTConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or HFTConfig()
        self.encoder_spec2midi = EncoderSpec2Midi(self.cfg)
        self.decoder_spec2midi = DecoderSpec2Midi(self.cfg)

    def forward(
        self,
        input_spec: torch.Tensor,
        tone: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run hierarchical frequency-time transformer on padded log-mel chunks.

        Args:
            input_spec: Padded log-mel chunks `(B, n_mels, win_len)`.
            tone: Optional `(B, tone_dim)` SimCLR tone embeddings injected
                strictly into the Stage-1 frequency/pitch-axis blocks.

        Returns:
            Dual-hierarchy activation dict.
        """
        enc_vector = self.encoder_spec2midi(input_spec, tone=tone)
        return self.decoder_spec2midi(enc_vector, tone=tone)


def _velocity_logits_to_unit_scalar(
    vel_logits: torch.Tensor,
    vel_bins: torch.Tensor,
) -> torch.Tensor:
    """Convert 128-class velocity logits into expected `[0, 1]` Kong-compatible velocity."""
    probs = F.softmax(vel_logits.float(), dim=-1)
    return torch.sum(
        probs * vel_bins.to(device=probs.device, dtype=probs.dtype), dim=-1
    )


def _interpolate_roll_time(
    roll: torch.Tensor,
    target_frames: int,
    *,
    preserve_peaks: bool = False,
) -> torch.Tensor:
    """Align `(B, T_src, C)` probability roll onto `(B, target_frames, C)`."""
    if roll.shape[1] == target_frames:
        return roll
    x = roll.float().transpose(1, 2)
    y = F.interpolate(x, size=target_frames, mode="linear", align_corners=False)
    if preserve_peaks:
        y_nearest = F.interpolate(x, size=target_frames, mode="nearest")
        y = torch.maximum(y, y_nearest)
    return y.transpose(1, 2).contiguous()


class HFTStage1Model(nn.Module):
    """Drop-in Stage-1 adapter wrapping Sony `ModelSpec2Midi` on 16 kHz waveforms.

    Accepts `(B, samples)` 16 kHz mono waveforms and outputs Kong-compatible
    `100 fps` regression rolls (`reg_onset_output`, `reg_offset_output`,
    `frame_output`, `velocity_output`) plus 1st-hierarchy auxiliary rolls for
    dual-hierarchy training supervision.
    """

    def __init__(
        self,
        frames_per_second: int = 100,
        classes_num: int = 88,
        cfg: HFTConfig | None = None,
        *,
        eval_half_stride: bool = True,
        chunk_microbatch: int = 4,
        gradient_checkpointing: bool = True,
        tone_conditioning: bool = False,
        tone_dim: int = TONE_EMBEDDING_DIM,
        input_normalize_dbfs: float | None = None,
    ) -> None:
        super().__init__()
        base_cfg = cfg or HFTConfig()
        if (
            base_cfg.frames_per_second != frames_per_second
            or base_cfg.n_note != classes_num
        ):
            base_cfg = HFTConfig(
                **{
                    **base_cfg.to_dict(),
                    "frames_per_second": int(frames_per_second),
                    "n_note": int(classes_num),
                }
            )
        self.cfg = base_cfg
        self.eval_half_stride = bool(eval_half_stride)
        self.chunk_microbatch = max(1, int(chunk_microbatch))
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.tone_dim = int(tone_dim)
        self.input_normalize_dbfs = input_normalize_dbfs

        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.cfg.sample_rate,
            n_fft=self.cfg.n_fft,
            win_length=self.cfg.win_length,
            hop_length=self.cfg.hop_length,
            pad_mode="constant",
            n_mels=self.cfg.n_mels,
            norm="slaney",
        )
        self.hft = ModelSpec2Midi(self.cfg)
        self.tone_encoder: ToneConditionEncoder | None = None
        if tone_conditioning:
            self.tone_encoder = ToneConditionEncoder(
                sample_rate=self.cfg.sample_rate,
                embed_dim=self.tone_dim,
            )
            self.hft.encoder_spec2midi.enable_tone_conditioning(self.tone_dim)
            self.hft.decoder_spec2midi.enable_tone_conditioning(self.tone_dim)
        self._vel_bins: torch.Tensor
        self.register_buffer(
            "_vel_bins",
            torch.arange(self.cfg.n_velocity, dtype=torch.float32) / 128.0,
            persistent=False,
        )

    def waveform_to_log_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        """Compute Sony-exact `(B, 256, T_mel)` log-mel spectrogram in float32."""
        mel = self.mel_spec(waveform.float())
        return torch.log(mel + self.cfg.log_offset)

    def _run_chunks(
        self,
        chunks: torch.Tensor,
        tone: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run `self.hft` over `(N_chunks, F, W)` with optional checkpointing/microbatching."""
        keys = (
            "onset_a",
            "offset_a",
            "mpe_a",
            "vel_logits_a",
            "onset_b",
            "offset_b",
            "mpe_b",
            "vel_logits_b",
        )
        if (
            self.training
            and self.gradient_checkpointing
            and chunks.requires_grad is False
        ):
            chunks = chunks.requires_grad_(True)

        if self.training and self.gradient_checkpointing:
            parts: dict[str, list[torch.Tensor]] = {k: [] for k in keys}

            def _hft_tuple(
                sub_x: torch.Tensor, sub_tone: torch.Tensor | None
            ) -> tuple[torch.Tensor, ...]:
                out = self.hft(sub_x, tone=sub_tone)
                return tuple(out[k] for k in keys)

            step = min(self.chunk_microbatch, max(1, chunks.shape[0]))
            for start in range(0, chunks.shape[0], step):
                sub_x = chunks[start : start + step]
                sub_tone = tone[start : start + step] if tone is not None else None
                res = grad_checkpoint(_hft_tuple, sub_x, sub_tone, use_reentrant=False)
                for k, v in zip(keys, res):
                    parts[k].append(v)
            return {k: torch.cat(parts[k], dim=0) for k in keys}

        if self.training or chunks.shape[0] <= self.chunk_microbatch:
            return self.hft(chunks, tone=tone)
        parts_eval: dict[str, list[torch.Tensor]] = {}
        for start in range(0, chunks.shape[0], self.chunk_microbatch):
            sub_tone = (
                tone[start : start + self.chunk_microbatch]
                if tone is not None
                else None
            )
            sub = self.hft(chunks[start : start + self.chunk_microbatch], tone=sub_tone)
            for key, val in sub.items():
                parts_eval.setdefault(key, []).append(val)
        return {key: torch.cat(vals, dim=0) for key, vals in parts_eval.items()}

    def _forward_log_mel(
        self,
        log_mel: torch.Tensor,
        tone: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Tile `(B, 256, T_mel)` into native `128`-frame hFT windows and reassemble."""
        batch_size, _, n_mel_frames = log_mel.shape
        n_frame = self.cfg.n_frame
        margin_b = self.cfg.margin_b
        margin_f = self.cfg.margin_f
        win_len = margin_b + n_frame + margin_f
        min_val = self.cfg.min_value

        use_half_stride = (not self.training) and self.eval_half_stride
        if use_half_stride:
            stride = n_frame // 2
            crop_offset = stride // 2
            n_chunks = max(1, int(math.ceil(n_mel_frames / float(stride))))
            pad_left = margin_b + crop_offset
            needed = (n_chunks - 1) * stride + win_len
            pad_right = max(0, needed - (pad_left + n_mel_frames))
            padded = F.pad(
                log_mel, (pad_left, pad_right), mode="constant", value=min_val
            )
            starts = [i * stride for i in range(n_chunks)]
        else:
            stride = n_frame
            crop_offset = 0
            n_chunks = max(1, int(math.ceil(n_mel_frames / float(n_frame))))
            pad_left = margin_b
            needed = (n_chunks - 1) * n_frame + win_len
            pad_right = max(0, needed - (pad_left + n_mel_frames))
            padded = F.pad(
                log_mel, (pad_left, pad_right), mode="constant", value=min_val
            )
            starts = [i * n_frame for i in range(n_chunks)]

        windows = torch.stack([padded[:, :, s : s + win_len] for s in starts], dim=1)
        flat_windows = windows.reshape(batch_size * n_chunks, self.cfg.n_mels, win_len)
        tone_chunks = (
            tone.repeat_interleave(n_chunks, dim=0) if tone is not None else None
        )
        raw = self._run_chunks(flat_windows, tone=tone_chunks)

        assembled: dict[str, torch.Tensor] = {}
        for key in (
            "onset_a",
            "offset_a",
            "mpe_a",
            "onset_b",
            "offset_b",
            "mpe_b",
        ):
            t = raw[key].reshape(batch_size, n_chunks, n_frame, self.cfg.n_note)
            if use_half_stride:
                t = t[:, :, crop_offset : crop_offset + stride, :]
            t = t.reshape(batch_size, n_chunks * stride, self.cfg.n_note)
            assembled[key] = t[:, :n_mel_frames, :]

        for v_key, out_key in (
            ("vel_logits_a", "vel_a"),
            ("vel_logits_b", "vel_b"),
        ):
            vel_unit = _velocity_logits_to_unit_scalar(raw[v_key], self._vel_bins)
            v = vel_unit.reshape(batch_size, n_chunks, n_frame, self.cfg.n_note)
            if use_half_stride:
                v = v[:, :, crop_offset : crop_offset + stride, :]
            v = v.reshape(batch_size, n_chunks * stride, self.cfg.n_note)
            assembled[out_key] = v[:, :n_mel_frames, :]

        return assembled

    def forward(
        self,
        waveform: torch.Tensor,
        tone_embedding: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Transcribe `(B, samples)` 16 kHz mono audio into 100 fps Stage-1 rolls.

        Args:
            waveform: Mono waveforms at the configured sample rate.
            tone_embedding: Optional `(B, tone_dim)` SimCLR tone embeddings.
                When omitted and a tone encoder is attached, a centered
                `3-5 s` crop of the waveform is encoded automatically.

        Returns:
            Kong-compatible Stage-1 roll dict.

        Raises:
            ValueError: If `tone_embedding` is passed without
                `tone_conditioning=True`.
        """
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if self.input_normalize_dbfs is not None:
            waveform = normalize_to_dbfs(waveform, float(self.input_normalize_dbfs))
        if tone_embedding is not None and self.tone_encoder is None:
            raise ValueError(
                "tone_embedding requires tone_conditioning=True at construction"
            )
        if tone_embedding is None and self.tone_encoder is not None:
            window = crop_tone_window(waveform, self.cfg.sample_rate)
            tone_embedding = self.tone_encoder(window)
        n_samples = int(waveform.shape[-1])
        target_frames = (
            int(
                round(
                    (n_samples / float(self.cfg.sample_rate))
                    * float(self.cfg.frames_per_second)
                )
            )
            + 1
        )
        log_mel = self.waveform_to_log_mel(waveform)
        rolls_hft = self._forward_log_mel(log_mel, tone=tone_embedding)

        preserve = not self.training
        return {
            "reg_onset_output": _interpolate_roll_time(
                rolls_hft["onset_b"], target_frames, preserve_peaks=preserve
            ),
            "reg_offset_output": _interpolate_roll_time(
                rolls_hft["offset_b"], target_frames, preserve_peaks=preserve
            ),
            "frame_output": _interpolate_roll_time(rolls_hft["mpe_b"], target_frames),
            "velocity_output": _interpolate_roll_time(
                rolls_hft["vel_b"], target_frames
            ),
            "aux_reg_onset_output": _interpolate_roll_time(
                rolls_hft["onset_a"], target_frames, preserve_peaks=preserve
            ),
            "aux_reg_offset_output": _interpolate_roll_time(
                rolls_hft["offset_a"], target_frames, preserve_peaks=preserve
            ),
            "aux_frame_output": _interpolate_roll_time(
                rolls_hft["mpe_a"], target_frames
            ),
            "aux_velocity_output": _interpolate_roll_time(
                rolls_hft["vel_a"], target_frames
            ),
        }


def detect_stage1_arch(checkpoint: dict[str, Any] | Any) -> str:
    """Detect whether a Stage-1 checkpoint belongs to `hft_transformer` or `kong_crnn`."""
    if isinstance(checkpoint, dict):
        arch = checkpoint.get("arch")
        if isinstance(arch, str) and arch.strip():
            low = arch.strip().lower()
            if "hft" in low:
                return "hft_transformer"
            if "kong" in low or "crnn" in low:
                return "kong_crnn"
        state = checkpoint.get("model", checkpoint)
        if isinstance(state, dict):
            keys = list(state.keys())
            if any(
                k.startswith("hft.encoder_spec2midi.")
                or k.startswith("encoder_spec2midi.")
                for k in keys
            ):
                return "hft_transformer"
    return "kong_crnn"


def extract_hft_state_dict(
    ckpt_path: Path | str,
    *,
    upstream_dir: Path = DEFAULT_HFT_UPSTREAM_DIR,
) -> dict[str, torch.Tensor]:
    """Load an hFT state_dict from a `.pt`/`.pth` checkpoint or Sony `.pkl` file."""
    path = Path(ckpt_path)
    if path.suffix.lower() == ".pkl":
        if os.environ.get(
            "FEEDBACK_ALLOW_UNSAFE_CHECKPOINT_LOAD", ""
        ).strip().lower() not in {
            "1",
            "true",
            "yes",
        }:
            raise RuntimeError(
                f"Refusing raw pickle.load() for {path}. Convert the checkpoint to a "
                "state_dict (.pt) or set FEEDBACK_ALLOW_UNSAFE_CHECKPOINT_LOAD=1 only "
                "for verified trusted Sony MAESTRO .pkl files."
            )
        added_path = False
        if upstream_dir.is_dir() and str(upstream_dir) not in sys.path:
            sys.path.insert(0, str(upstream_dir))
            added_path = True
        try:
            with path.open("rb") as fh:
                obj = pickle.load(fh)
        finally:
            if added_path and str(upstream_dir) in sys.path:
                sys.path.remove(str(upstream_dir))
        if isinstance(obj, nn.Module):
            return {k: v.detach().cpu() for k, v in obj.state_dict().items()}
        if isinstance(obj, dict):
            raw = obj.get("model", obj)
            return {k: v.detach().cpu() for k, v in raw.items()}
        raise TypeError(f"Unsupported hFT pickle object type: {type(obj)}")

    payload = safe_torch_load(path, map_location="cpu")
    if isinstance(payload, dict):
        state = payload.get("model", payload)
        if isinstance(state, dict):
            return state
    raise TypeError(f"Unsupported hFT checkpoint structure in {path}")


def load_hft_stage1_weights(
    model: HFTStage1Model,
    state_or_path: dict[str, torch.Tensor] | Path | str,
    *,
    strict: bool = True,
) -> dict[str, torch.Tensor]:
    """Load pretrained Sony or fine-tuned `HFTStage1Model` weights strictly.

    Args:
        model: Target Stage-1 model.
        state_or_path: State dict or checkpoint path.
        strict: When False, tolerate missing tone-adapter keys (they stay at
            their zero-initialized identity) while still requiring the Sony
            hFT core keys.

    Returns:
        The normalized full `HFTStage1Model` state_dict for WiSE-FT anchoring.
    """
    raw_sd = (
        extract_hft_state_dict(state_or_path)
        if isinstance(state_or_path, (Path, str))
        else state_or_path
    )

    def _is_tone_key(key: str) -> bool:
        return key.startswith("tone_encoder.") or ".tone_adapters." in key

    missing_tone_keys: set[str] = set()
    if any(k.startswith("hft.encoder_spec2midi.") for k in raw_sd):
        incompatible = model.load_state_dict(raw_sd, strict=strict)
        if not strict:
            bad_missing = [k for k in incompatible.missing_keys if not _is_tone_key(k)]
            if bad_missing or incompatible.unexpected_keys:
                raise RuntimeError(
                    f"Non-tone hFT key mismatch: missing={bad_missing[:8]}, "
                    f"unexpected={incompatible.unexpected_keys[:8]}"
                )
            missing_tone_keys = set(incompatible.missing_keys)
    elif any(k.startswith("encoder_spec2midi.") for k in raw_sd):
        incompatible = model.hft.load_state_dict(raw_sd, strict=strict)
        if not strict:
            bad_missing = [k for k in incompatible.missing_keys if not _is_tone_key(k)]
            if bad_missing or incompatible.unexpected_keys:
                raise RuntimeError(
                    f"Non-tone hFT key mismatch: missing={bad_missing[:8]}, "
                    f"unexpected={incompatible.unexpected_keys[:8]}"
                )
            missing_tone_keys = {f"hft.{k}" for k in incompatible.missing_keys}
            if model.tone_encoder is not None:
                missing_tone_keys.update(
                    k for k in model.state_dict() if k.startswith("tone_encoder.")
                )
    else:
        raise KeyError(
            "Checkpoint state_dict does not contain Sony hFT-Transformer keys "
            "(`encoder_spec2midi.*` or `hft.encoder_spec2midi.*`)."
        )
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k not in missing_tone_keys
    }
