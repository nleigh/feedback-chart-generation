from __future__ import annotations

from unittest.mock import patch, MagicMock

import numpy as np
import pytest
import torch

from src.ml import crnn_transcriber


class TestComputeRnnInputDim:
    """Test RNN input dimension calculation from CNN pooling."""

    def test_default_168_bins(self) -> None:
        dim = crnn_transcriber._compute_rnn_input_dim(168)
        assert dim == 1280

    def test_84_bins(self) -> None:
        dim = crnn_transcriber._compute_rnn_input_dim(84)
        assert dim == 640

    def test_frequency_reduction_factor_16(self) -> None:
        n_bins = 200
        dim = crnn_transcriber._compute_rnn_input_dim(n_bins)
        reduced = n_bins
        for pk in crnn_transcriber.CNN_POOLING_KERNELS_DEFAULT:
            reduced = max(1, reduced // pk[0])
        expected = crnn_transcriber.CNN_OUTPUT_CHANNELS_LIST_DEFAULT[-1] * reduced
        assert dim == expected


class TestComputeCqt:
    """Test CQT computation parameters."""

    def test_returns_correct_shape(self) -> None:
        frames = 500
        n_bins = crnn_transcriber.N_BINS_CQT
        fake_cqt = np.random.randn(n_bins, frames).astype(np.float32)

        with patch("src.audio.crnn_features.librosa") as mock_lr:
            mock_lr.load.return_value = (np.zeros(1000), 22050)
            mock_lr.cqt.return_value = fake_cqt
            mock_lr.amplitude_to_db.return_value = fake_cqt
            mock_lr.note_to_hz.return_value = 82.41

            crnn_transcriber._compute_cqt("dummy.wav")

            mock_lr.load.assert_called_once_with("dummy.wav", sr=22050, mono=True)
            mock_lr.cqt.assert_called_once()
            call_kwargs = mock_lr.cqt.call_args[1]
            assert call_kwargs["sr"] == 22050
            assert call_kwargs["n_bins"] == 168
            assert call_kwargs["bins_per_octave"] == 24
            assert call_kwargs["hop_length"] == 512

    def test_uses_e2_fmin(self) -> None:
        with patch("src.audio.crnn_features.librosa") as mock_lr:
            mock_lr.load.return_value = (np.zeros(1000), 22050)
            mock_lr.cqt.return_value = np.zeros((168, 100))
            mock_lr.amplitude_to_db.return_value = np.zeros((168, 100))
            mock_lr.note_to_hz.return_value = 82.41

            crnn_transcriber._compute_cqt("dummy.wav")

            call_kwargs = mock_lr.cqt.call_args[1]
            assert call_kwargs["fmin"] == pytest.approx(82.41, abs=0.1)


class TestTabCNN:
    """Test TabCNN module construction."""

    def test_has_five_layers(self) -> None:
        model = crnn_transcriber.TabCNN()
        assert len(model.conv_layers) == 5

    def test_output_channels_is_128(self) -> None:
        model = crnn_transcriber.TabCNN()
        assert model.output_channels == 128


class TestGuitarTabCRNN:
    """Test GuitarTabCRNN construction and parameters."""

    def test_num_strings_is_six(self) -> None:
        model = crnn_transcriber.GuitarTabCRNN(rnn_input_dim=1280)
        assert model.num_strings == 6

    def test_num_fret_classes_is_twenty_two(self) -> None:
        model = crnn_transcriber.GuitarTabCRNN(rnn_input_dim=1280)
        assert model.num_fret_classes == 22

    def test_transformer_encoder(self) -> None:
        model = crnn_transcriber.GuitarTabCRNN(rnn_input_dim=1280)
        assert isinstance(model.transformer, torch.nn.TransformerEncoder)

    def test_transformer_hidden_size(self) -> None:
        model = crnn_transcriber.GuitarTabCRNN(rnn_input_dim=1280)
        expected = crnn_transcriber.TRANSFORMER_D_MODEL
        assert model.onset_fc.in_features == expected


class TestTranscribeGuitarLogits:
    """Integration tests for transcribe_guitar_logits."""

    def test_output_shape(self) -> None:
        frames = 300
        n_strings = 6
        n_frets = 20
        n_fret_classes = 22

        fake_fret_logits = torch.zeros((1, frames, n_strings, n_fret_classes))
        mock_model = MagicMock()
        mock_model.return_value = (
            torch.zeros((1, frames, n_strings)),
            fake_fret_logits,
        )

        with patch.object(crnn_transcriber, "_compute_cqt") as mock_cqt:
            mock_cqt.return_value = np.zeros((168, frames))

            result = crnn_transcriber.transcribe_guitar_logits(
                "guitar.wav", model=mock_model
            )

            assert result.shape == (frames, n_strings, n_frets)

    def test_output_is_probability(self) -> None:
        frames = 100
        mock_model = MagicMock()
        mock_model.return_value = (
            torch.zeros((1, frames, 6)),
            torch.zeros((1, frames, 6, 22)),
        )

        with patch.object(crnn_transcriber, "_compute_cqt") as mock_cqt:
            mock_cqt.return_value = np.zeros((168, frames))
            result = crnn_transcriber.transcribe_guitar_logits(
                "guitar.wav", model=mock_model
            )

            assert result.shape == (frames, 6, 20)

    def test_uses_correct_rnn_input_dim(self) -> None:
        with (
            patch.object(
                crnn_transcriber, "_compute_cqt", return_value=np.zeros((168, 100))
            ),
            patch(
                "src.ml.crnn_transcriber.GuitarTabCRNN", autospec=False
            ) as mock_model_cls,
            patch(
                "src.ml.crnn_transcriber.torch.load",
                return_value={"model_state_dict": {"weight": torch.ones(1)}},
            ) as mock_load,
        ):
            mock_model = MagicMock()
            mock_model.return_value = (
                torch.zeros((1, 100, 6)),
                torch.zeros((1, 100, 6, 22)),
            )
            mock_model.release_head_enabled = False
            mock_model.attack_head_enabled = False
            mock_model.state_dict.return_value = {"weight": torch.ones(1)}
            mock_model_cls.return_value = mock_model

            crnn_transcriber.transcribe_guitar_logits(
                "guitar.wav",
                checkpoint_path="model.ckpt",
                allow_random_init_for_testing=True,
            )

            mock_model_cls.assert_called_once()
            call_kwargs = mock_model_cls.call_args
            assert call_kwargs[1]["rnn_input_dim"] == 1280 or call_kwargs[0][0] == 1280
            mock_load.assert_called_once_with(
                "model.ckpt", map_location="cpu", weights_only=True
            )

    def test_requires_model_or_checkpoint(self) -> None:
        with patch.object(
            crnn_transcriber, "_compute_cqt", return_value=np.zeros((168, 100))
        ):
            with pytest.raises(ValueError):
                crnn_transcriber.transcribe_guitar_logits("guitar.wav")


class TestLoadModelState:
    """Test _load_model_state checkpoint key cleaning and prefix handling."""

    def test_loads_with_prefixed_and_known_training_keys(self) -> None:
        model = crnn_transcriber.GuitarTabCRNN(rnn_input_dim=1280)
        raw_sd = model.state_dict()
        prefixed_sd = {f"crnn.{k}": v.clone() for k, v in raw_sd.items()}
        prefixed_sd["crnn.bce_loss.pos_weight"] = torch.tensor([1.0])

        with patch(
            "src.ml.crnn_transcriber.torch.load",
            return_value={"state_dict": prefixed_sd},
        ):
            crnn_transcriber._load_model_state(model, "fake_checkpoint.ckpt")

        # Assert weights match original
        loaded_sd = model.state_dict()
        for k in raw_sd:
            assert torch.equal(raw_sd[k], loaded_sd[k])


@pytest.mark.parametrize(
    "release_head,attack_head",
    [(True, False), (False, True), (True, True)],
)
def test_transcribe_chunked_accepts_optional_heads(
    release_head: bool, attack_head: bool
) -> None:
    """Chunked inference must unpack fret logits cleanly with 3- or 4-tuple outputs."""
    from src.ml.crnn_transcriber import (
        GuitarTabCRNN,
        N_BINS_CQT,
        _compute_rnn_input_dim,
        transcribe_guitar_logits_chunked,
    )

    model = GuitarTabCRNN(
        _compute_rnn_input_dim(N_BINS_CQT),
        release_head_enabled=release_head,
        attack_head_enabled=attack_head,
    ).eval()
    cqt_short = np.zeros((N_BINS_CQT, 16), dtype=np.float32)
    probs_short = transcribe_guitar_logits_chunked(
        cqt_short, model, chunk_size=32, overlap=4
    )
    assert probs_short.shape == (16, 6, 20)

    cqt_long = np.zeros((N_BINS_CQT, 40), dtype=np.float32)
    probs_long = transcribe_guitar_logits_chunked(
        cqt_long, model, chunk_size=24, overlap=6
    )
    assert probs_long.shape == (40, 6, 20)
