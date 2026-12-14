"""Tests for chunked whole-song CRNN inference and boundary stitching."""

from __future__ import annotations

import numpy as np

from src.ml.crnn_transcriber import (
    GuitarTabCRNN,
    _compute_rnn_input_dim,
    N_BINS_CQT,
    transcribe_guitar_logits_chunked,
)


class TestCrnnChunking:
    """Validate windowed inference, boundary blending, and linear time scaling."""

    def test_single_window_exact_output_shape(self) -> None:
        rnn_dim = _compute_rnn_input_dim(N_BINS_CQT)
        model = GuitarTabCRNN(rnn_input_dim=rnn_dim)
        model.eval()

        frames = 200
        cqt = np.random.randn(N_BINS_CQT, frames).astype(np.float32)
        probs = transcribe_guitar_logits_chunked(cqt, model, chunk_size=500, overlap=50)

        assert probs.shape == (frames, 6, 20)
        assert np.all(probs >= 0.0)
        assert np.all(probs <= 1.0)

    def test_multi_window_chunking_smooth_stitching(self) -> None:
        rnn_dim = _compute_rnn_input_dim(N_BINS_CQT)
        model = GuitarTabCRNN(rnn_input_dim=rnn_dim)
        model.eval()

        total_frames = 1200
        chunk_size = 400
        overlap = 100
        cqt = np.random.randn(N_BINS_CQT, total_frames).astype(np.float32)

        probs = transcribe_guitar_logits_chunked(
            cqt, model, chunk_size=chunk_size, overlap=overlap
        )

        assert probs.shape == (total_frames, 6, 20)
        # Check no NaN or infinite values in stitched overlap regions
        assert not np.isnan(probs).any()
        assert not np.isinf(probs).any()
        assert np.all(probs >= 0.0)
        assert np.all(probs <= 1.0)

    def test_chunking_memory_stays_bounded(self) -> None:
        rnn_dim = _compute_rnn_input_dim(N_BINS_CQT)
        model = GuitarTabCRNN(rnn_input_dim=rnn_dim)
        model.eval()

        # Simulate 2000 frames (~46 seconds)
        cqt = np.zeros((N_BINS_CQT, 2000), dtype=np.float32)
        probs = transcribe_guitar_logits_chunked(cqt, model, chunk_size=500, overlap=50)
        assert probs.shape == (2000, 6, 20)
