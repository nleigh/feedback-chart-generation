from __future__ import annotations

import os
from pathlib import Path

from src.models.checkpoint_state import load_checkpoint_state

from src.models.checkpoints import (
    resolve_default_crnn_checkpoint as resolve_default_crnn_checkpoint,
)

import numpy as np
import torch
import torch.nn as nn
from librosa.core import audio as _librosa_audio

from src.audio.crnn_features import (
    SAMPLE_RATE as SAMPLE_RATE,
    HOP_LENGTH as HOP_LENGTH,
    N_BINS_CQT as N_BINS_CQT,
    BINS_PER_OCTAVE_CQT as BINS_PER_OCTAVE_CQT,
    FMIN_CQT as FMIN_CQT,
    compute_crnn_cqt,
)

del _librosa_audio

# CNN parameters (exact defaults from config.py)
CNN_OUTPUT_CHANNELS_LIST_DEFAULT = [32, 64, 128, 128, 128]
CNN_KERNEL_SIZES_DEFAULT = [(3, 3), (3, 3), (3, 3), (3, 3), (3, 3)]
CNN_STRIDES_DEFAULT = [(1, 1), (1, 1), (1, 1), (1, 1), (1, 1)]
CNN_PADDINGS_DEFAULT = [(1, 1), (1, 1), (1, 1), (1, 1), (1, 1)]
CNN_POOLING_KERNELS_DEFAULT = [(2, 1), (2, 1), (2, 1), (2, 1), (1, 1)]
CNN_POOLING_STRIDES_DEFAULT = [(2, 1), (2, 1), (2, 1), (2, 1), (1, 1)]

# Transformer parameters (Scale-Up for 76k tracks dataset)
TRANSFORMER_D_MODEL = 768
TRANSFORMER_NHEAD = 8
TRANSFORMER_LAYERS = 4
TRANSFORMER_DIM_FEEDFORWARD = 3072
TRANSFORMER_DROPOUT = 0.1

# Guitar parameters
DEFAULT_NUM_STRINGS = 6
MAX_FRETS = 20
FRET_SILENCE_CLASS_OFFSET = 1


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for Transformer architecture."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 30000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe: torch.Tensor

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(batch_size, seq_len, d_model)``

        Returns
        -------
        torch.Tensor
            Shape ``(batch_size, seq_len, d_model)``
        """
        if x.size(1) > self.pe.size(1):
            new_max_len = x.size(1) + 5000
            device = x.device
            dtype = x.dtype
            d_model = self.pe.size(2)
            position = torch.arange(
                new_max_len, device=device, dtype=torch.float32
            ).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
                * (-np.log(10000.0) / d_model)
            )
            pe = torch.zeros(1, new_max_len, d_model, device=device, dtype=dtype)
            pe[0, :, 0::2] = torch.sin(position * div_term).to(dtype)
            pe[0, :, 1::2] = torch.cos(position * div_term).to(dtype)
            self.pe = pe

        pe_slice = self.pe[:, : x.size(1), :].to(dtype=x.dtype, device=x.device)
        x = x + pe_slice
        return self.dropout(x)


_DEFAULT_CONV_STAGES: tuple[tuple[int, tuple[int, int]], ...] = (
    (32, (2, 1)),
    (64, (2, 1)),
    (128, (2, 1)),
    (128, (2, 1)),
    (128, (1, 1)),
)


class SpectrogramConvFrontend(nn.Module):
    """Clean-room 5-stage 2D convolutional encoder for CQT spectrograms.

    Each stage applies a 3x3 same-padded convolution, 2D batch normalization,
    ReLU activation, and frequency-axis max pooling while preserving frame count.
    """

    def __init__(
        self,
        in_channels: int = 1,
        stages: tuple[tuple[int, tuple[int, int]], ...] = _DEFAULT_CONV_STAGES,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        channels = in_channels
        for out_channels, pool_size in stages:
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(
                        channels,
                        out_channels,
                        kernel_size=(3, 3),
                        stride=(1, 1),
                        padding=(1, 1),
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(),
                    nn.MaxPool2d(kernel_size=pool_size, stride=pool_size),
                )
            )
            channels = out_channels
        self.conv_layers = nn.ModuleList(blocks)
        self.output_channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``(batch, 1, freq_bins, frames)`` into convolutional feature maps."""
        for block in self.conv_layers:
            x = block(x)
        return x


TabCNN = SpectrogramConvFrontend


class GuitarTabCRNN(nn.Module):
    """Transformer CRNN for guitar tablature transcription.


    Implements the modernized ``GuitarTabCRNN`` architecture, using a
    ``TabCNN`` encoder followed by a Transformer encoder and dual FC
    heads for onset and fret classification.

    Parameters
    ----------
    rnn_input_dim : int
        Feature dimension after CNN (channels x reduced freq bins).
    """

    def __init__(
        self,
        rnn_input_dim: int,
        *,
        release_head_enabled: bool = False,
        attack_head_enabled: bool = False,
    ) -> None:
        super().__init__()

        if not isinstance(release_head_enabled, bool):
            raise ValueError("release_head_enabled must be a boolean")
        self.release_head_enabled = release_head_enabled
        if not isinstance(attack_head_enabled, bool):
            raise ValueError("attack_head_enabled must be a boolean")
        self.attack_head_enabled = attack_head_enabled
        self.num_strings = DEFAULT_NUM_STRINGS
        self.num_fret_classes = MAX_FRETS + FRET_SILENCE_CLASS_OFFSET + 1

        self.cnn = TabCNN()

        self.rnn_input_dim = rnn_input_dim

        # Project CNN output to Transformer d_model if they differ
        self.input_projection = (
            nn.Linear(rnn_input_dim, TRANSFORMER_D_MODEL)
            if rnn_input_dim != TRANSFORMER_D_MODEL
            else nn.Identity()
        )

        self.pos_encoder = PositionalEncoding(
            TRANSFORMER_D_MODEL, dropout=TRANSFORMER_DROPOUT
        )

        encoder_layers = nn.TransformerEncoderLayer(
            d_model=TRANSFORMER_D_MODEL,
            nhead=TRANSFORMER_NHEAD,
            dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD,
            dropout=TRANSFORMER_DROPOUT,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layers, num_layers=TRANSFORMER_LAYERS
        )

        self.onset_fc = nn.Linear(TRANSFORMER_D_MODEL, self.num_strings)
        self.fret_fc = nn.Linear(
            TRANSFORMER_D_MODEL, self.num_strings * self.num_fret_classes
        )

        if self.release_head_enabled:
            self.release_fc = nn.Linear(TRANSFORMER_D_MODEL, self.num_strings)
        if self.attack_head_enabled:
            with torch.random.fork_rng(devices=[]):
                self.attack_fc = nn.Linear(
                    TRANSFORMER_D_MODEL, self.num_strings * MAX_FRETS
                )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return onset/fret logits, then optional release and optional attack logits.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(batch, n_bins_cqt, time)``.

        Returns
        -------
        onset_logits : torch.Tensor
            Shape ``(batch, frames, num_strings)``.
        fret_logits : torch.Tensor
            Shape ``(batch, frames, num_strings, num_fret_classes)``.
        """
        x = x.unsqueeze(1)
        x_cnn = self.cnn(x)

        batch_size, channels_out, reduced_n_mels, reduced_n_frames = x_cnn.shape

        x_rnn_input = x_cnn.permute(0, 3, 1, 2).reshape(
            batch_size, reduced_n_frames, channels_out * reduced_n_mels
        )

        if x_rnn_input.shape[2] != self.rnn_input_dim:
            raise ValueError(
                f"CNN output dim ({x_rnn_input.shape[2]}) != "
                f"expected rnn_input_dim ({self.rnn_input_dim})"
            )

        x_projected = self.input_projection(x_rnn_input)
        x_pe = self.pos_encoder(x_projected)
        x_transformer = self.transformer(x_pe)

        onset_logits = self.onset_fc(x_transformer)
        fret_logits_flat = self.fret_fc(x_transformer)

        fret_logits = fret_logits_flat.reshape(
            batch_size, reduced_n_frames, self.num_strings, self.num_fret_classes
        )

        outputs = (onset_logits, fret_logits)
        if self.release_head_enabled:
            outputs += (self.release_fc(x_transformer),)
        if self.attack_head_enabled:
            outputs += (
                self.attack_fc(x_transformer).reshape(
                    batch_size, reduced_n_frames, self.num_strings, MAX_FRETS
                ),
            )
        return outputs


def _compute_cqt(stem_path: str) -> np.ndarray:
    """Compute log-magnitude CQT spectrogram from audio file.

    Parameters
    ----------
    stem_path:
        Path to the audio file.

    Returns
    -------
    np.ndarray
        Shape ``(n_bins_cqt, frames)``.
    """
    return compute_crnn_cqt(stem_path)


def _compute_rnn_input_dim(n_bins: int) -> int:
    """Calculate the RNN input dimension after CNN pooling.

    With the default 5-layer CNN and pooling kernels
    ``[(2,1), (2,1), (2,1), (2,1), (1,1)]``, the frequency
    dimension is reduced by a factor of 16.
    """
    reduced_freq = n_bins
    for pk in CNN_POOLING_KERNELS_DEFAULT:
        reduced_freq = max(1, reduced_freq // pk[0])
    return CNN_OUTPUT_CHANNELS_LIST_DEFAULT[-1] * reduced_freq


def _load_model_state(model: GuitarTabCRNN, checkpoint_path: str) -> None:
    """Admit a complete compatible checkpoint through the shared strict loader."""
    load_checkpoint_state(model, checkpoint_path)


def transcribe_guitar_logits_chunked(
    cqt: np.ndarray,
    model: nn.Module,
    chunk_size: int = 1000,
    overlap: int = 100,
) -> np.ndarray:
    """Process long CQT representation in bounded overlapping windows with smooth stitching.

    Parameters
    ----------
    cqt : np.ndarray
        2D CQT spectrogram array of shape ``(n_bins, total_frames)``.
    model : nn.Module
        Evaluated CRNN model.
    chunk_size : int, optional
        Maximum window size in frames, by default 1000.
    overlap : int, optional
        Overlap between consecutive windows in frames, by default 100.

    Returns
    -------
    np.ndarray
        Probabilities array of shape ``(total_frames, 6, 20)``.
    """
    device = (
        next(model.parameters()).device
        if hasattr(model, "parameters") and list(model.parameters())
        else torch.device("cpu")
    )
    total_frames = cqt.shape[1]
    if total_frames <= chunk_size:
        cqt_tensor = torch.from_numpy(cqt).float().unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(cqt_tensor)
            fret_logits = outputs[1]
        fret_start = FRET_SILENCE_CLASS_OFFSET
        fret_end = fret_start + MAX_FRETS
        sliced = fret_logits[:, :, :DEFAULT_NUM_STRINGS, fret_start:fret_end]
        return torch.sigmoid(sliced).squeeze(0).cpu().numpy()

    step = max(1, chunk_size - overlap)
    output_accum = np.zeros(
        (total_frames, DEFAULT_NUM_STRINGS, MAX_FRETS), dtype=np.float32
    )
    weight_accum = np.zeros((total_frames, 1, 1), dtype=np.float32)

    fret_start = FRET_SILENCE_CLASS_OFFSET
    fret_end = fret_start + MAX_FRETS

    for start_idx in range(0, total_frames, step):
        end_idx = min(start_idx + chunk_size, total_frames)
        chunk_cqt = cqt[:, start_idx:end_idx]
        actual_len = end_idx - start_idx

        cqt_tensor = torch.from_numpy(chunk_cqt).float().unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(cqt_tensor)
            fret_logits = outputs[1]

        sliced = fret_logits[:, :, :DEFAULT_NUM_STRINGS, fret_start:fret_end]
        chunk_probs = torch.sigmoid(sliced).squeeze(0).cpu().numpy()

        window_weight = np.ones((actual_len, 1, 1), dtype=np.float32)
        if start_idx > 0 and overlap > 0:
            fade_in_len = min(overlap, actual_len)
            window_weight[:fade_in_len, 0, 0] = np.linspace(0.0, 1.0, fade_in_len)
        if end_idx < total_frames and overlap > 0:
            fade_out_len = min(overlap, actual_len)
            window_weight[-fade_out_len:, 0, 0] = np.linspace(1.0, 0.0, fade_out_len)

        output_accum[start_idx:end_idx] += chunk_probs * window_weight
        weight_accum[start_idx:end_idx] += window_weight

    nonzero_mask = weight_accum[:, 0, 0] > 0
    output_accum[nonzero_mask] /= weight_accum[nonzero_mask]
    return output_accum


def transcribe_guitar_logits(
    stem_path: str,
    model: GuitarTabCRNN | None = None,
    checkpoint_path: str | None = None,
    allow_random_init_for_testing: bool = False,
    chunk_size: int = 1000,
    overlap: int = 100,
    *,
    contract_path: str | None = None,
    allow_unqualified_for_diagnostics: bool = False,
) -> np.ndarray:
    """Transcribe guitar audio into frame-wise string/fret probabilities.

    Loads the audio stem, computes its CQT representation using the
    exact parameters from ``trimplexx/music-transcription``, and
    passes it through a ``GuitarTabCRNN`` (TabCNN + Transformer) to produce
    per-frame, per-string, per-fret probabilities.

    Parameters
    ----------
    stem_path:
        Path to the isolated guitar stem WAV file.
    model:
        Pre-instantiated model instance.
    checkpoint_path:
        Path to checkpoint weights file.
    allow_random_init_for_testing:
        Allow randomized weights when no checkpoint is supplied.
    chunk_size:
        Window size for chunked inference.
    overlap:
        Overlap size for chunked inference.
    contract_path:
        Versioned artifact contract; defaults to CRNN_MODEL_CONTRACT when set.
    allow_unqualified_for_diagnostics:
        Explicitly allow structurally admitted but unqualified artifact weights.

    Returns
    -------
    np.ndarray
        3D array of shape ``(frames, 6, 20)`` containing sigmoid
        probabilities over 20 frets for each of the 6 strings at
        every time frame.
    """
    contract_path = contract_path or os.environ.get("CRNN_MODEL_CONTRACT")
    if not contract_path and model is None and not allow_random_init_for_testing:
        raise ValueError("CRNN_MODEL_CONTRACT is required for production inference")
    if contract_path:
        from src.models.crnn_contract import admit_crnn_contract

        artifact = admit_crnn_contract(
            contract_path,
            require_qualified=not (
                allow_unqualified_for_diagnostics
                or os.environ.get("CRNN_ALLOW_UNQUALIFIED_DIAGNOSTICS") == "1"
            ),
        )
        if (
            checkpoint_path is not None
            and Path(checkpoint_path).resolve() != artifact.checkpoint_path
        ):
            raise ValueError("Selected checkpoint differs from artifact contract")
        if model is not None or allow_random_init_for_testing:
            raise ValueError("Artifact inference cannot use injected or random models")
        policy = artifact.document["runtime"]["inference"]
        if chunk_size != policy["chunk_size"] or overlap != policy["overlap"]:
            raise ValueError("Inference window differs from artifact contract")
        checkpoint_path = str(artifact.checkpoint_path)
    if model is None and checkpoint_path is None and not allow_random_init_for_testing:
        raise ValueError(
            "A pretrained model or checkpoint_path is required for guitar transcription."
        )

    if model is None and checkpoint_path is None and allow_random_init_for_testing:
        import logging

        logger = logging.getLogger(__name__)
        logger.warning(
            "No pretrained model or checkpoint provided. Using randomly initialized weights for testing."
        )

    cqt = _compute_cqt(stem_path)

    if model is None:
        rnn_input_dim = _compute_rnn_input_dim(N_BINS_CQT)
        model = GuitarTabCRNN(rnn_input_dim=rnn_input_dim)

    if checkpoint_path is not None:
        _load_model_state(model, checkpoint_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(model, nn.Module):
        model = model.to(device)
        model.eval()

    return transcribe_guitar_logits_chunked(
        cqt, model, chunk_size=chunk_size, overlap=overlap
    )
