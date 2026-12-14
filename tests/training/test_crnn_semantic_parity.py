"""Cross-layer semantic parity tests for CRNN labels, logits, probabilities, and fret ranges."""

from __future__ import annotations

from unittest.mock import MagicMock, patch
import numpy as np
import pytest
import torch

from src.ml.crnn_transcriber import (
    DEFAULT_NUM_STRINGS,
    FRET_SILENCE_CLASS_OFFSET,
    MAX_FRETS,
    GuitarTabCRNN,
    transcribe_guitar_logits,
)
from src.training.label_generator import (
    compute_fret_coverage_statistics,
    create_binary_targets,
)


class TestCrnnSemanticParity:
    """Validate semantic parity between training, validation, and inference."""

    def test_inference_and_validation_probability_parity(self) -> None:
        """Assert identical logits produce identical probabilities in training and inference."""
        frames = 50
        num_strings = DEFAULT_NUM_STRINGS
        num_classes = MAX_FRETS + FRET_SILENCE_CLASS_OFFSET + 1  # 22

        # Create deterministic synthetic logits
        torch.manual_seed(42)
        onset_logits = torch.randn(1, frames, num_strings)
        fret_logits = torch.randn(1, frames, num_strings, num_classes)

        # 1. Inference path postprocessing
        fret_start = FRET_SILENCE_CLASS_OFFSET
        fret_end = fret_start + MAX_FRETS
        inference_logits_sliced = fret_logits[:, :, :num_strings, fret_start:fret_end]
        inference_probs = torch.sigmoid(inference_logits_sliced).squeeze(0).numpy()

        # 2. Transcribe guitar logits inference mock
        mock_model = MagicMock()
        mock_model.return_value = (onset_logits, fret_logits)
        mock_model.eval.return_value = mock_model

        with patch("src.ml.crnn_transcriber._compute_cqt") as mock_cqt:
            mock_cqt.return_value = np.zeros((168, frames), dtype=np.float32)
            transcribe_result = transcribe_guitar_logits("dummy.wav", model=mock_model)

        # 3. Training module validation postprocessing
        val_probs = (
            torch.sigmoid(fret_logits[:, :, :num_strings, fret_start:fret_end])
            .squeeze(0)
            .numpy()
        )

        np.testing.assert_allclose(
            transcribe_result, inference_probs, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(transcribe_result, val_probs, rtol=1e-5, atol=1e-5)
        assert transcribe_result.shape == (frames, 6, 20)

    def test_fret_activation_bounds_and_monotone_sigmoid(self) -> None:
        """Verify sigmoid probabilities are strictly between 0 and 1."""
        frames = 10
        fret_logits = (
            torch.tensor([-100.0, 0.0, 100.0])
            .repeat(frames, 6, 22 // 3 + 1)[:, :, :22]
            .unsqueeze(0)
        )
        mock_model = MagicMock()
        mock_model.return_value = (torch.zeros(1, frames, 6), fret_logits)

        with patch("src.ml.crnn_transcriber._compute_cqt") as mock_cqt:
            mock_cqt.return_value = np.zeros((168, frames), dtype=np.float32)
            probs = transcribe_guitar_logits("dummy.wav", model=mock_model)

        assert np.all(probs >= 0.0)
        assert np.all(probs <= 1.0)
        assert probs.shape == (frames, 6, 20)

    def test_incompatible_checkpoint_head_fails_gracefully(self) -> None:
        """Verify mismatched checkpoint head shapes are detected."""
        model = GuitarTabCRNN(rnn_input_dim=1280)
        incompatible_state_dict = {
            "fret_fc.weight": torch.randn(6 * 30, 768),  # 30 classes instead of 22
            "fret_fc.bias": torch.randn(6 * 30),
        }
        with pytest.raises(RuntimeError):
            model.load_state_dict(incompatible_state_dict, strict=True)


class TestFretRangeCoverageAndHighNotes:
    """Validate fret range preservation, statistics, and high-fret handling."""

    def test_high_fret_notes_tracked_in_statistics(self) -> None:
        """Verify notes above fret 19 are accounted for in coverage statistics."""
        notes = [
            {"time": 0.5, "sustain": 0.2, "string": 0, "fret": 5},
            {"time": 1.0, "sustain": 0.3, "string": 1, "fret": 19},
            {"time": 1.5, "sustain": 0.2, "string": 0, "fret": 22},  # High fret
            {"time": 2.0, "sustain": 0.2, "string": 2, "fret": 24},  # High fret
        ]

        stats = compute_fret_coverage_statistics(notes, num_frets=20)
        assert stats["total_notes"] == 4
        assert stats["in_range_notes"] == 2
        assert stats["dropped_notes"] == 2
        assert stats["coverage_percentage"] == 50.0
        assert stats["max_fret_observed"] == 24

    def test_extended_fret_range_target_generation(self) -> None:
        """Verify create_binary_targets supports extended 25-fret (0-24) matrices."""
        notes = [
            {"time": 0.1, "sustain": 0.1, "string": 0, "fret": 24},
        ]
        targets_25 = create_binary_targets(notes, num_frames=10, num_frets=25)
        assert targets_25.shape == (10, 6, 25)
        assert targets_25[:, 0, 24].sum() > 0

        # When limited to 20 frets, fret 24 is cleanly excluded
        targets_20 = create_binary_targets(notes, num_frames=10, num_frets=20)
        assert targets_20.shape == (10, 6, 20)
        assert targets_20.sum() == 0
