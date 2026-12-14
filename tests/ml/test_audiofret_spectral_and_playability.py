"""T-R26-2 spectral-cue conditioning, playability priors, and note-event decoding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from src.ml.tart_audiofret import (
    DEFAULT_TOKENIZER_PATH,
    STANDARD_TUNING,
    AudioFeatureConfig,
    AudioFeatureExtractor,
    ExplicitNoteEventConstrainedProcessor,
    MidiTabTokenizerV3,
)
from src.training.audiofret_decoder_context import (
    EXPLICIT_DECODER_NOTE_EVENTS,
    build_explicit_note_event_plan,
)
from src.training.playability_losses import (
    build_tab_token_table,
    playability_aux_loss,
    tab_subspace_probabilities,
)
from src.training.trainers.audiofret import (
    CachedAudioFretDataset,
    _audiofret_playability_aux_loss,
    _collate_audiofret,
    expand_pretrained_first_conv_to_spectral_cues,
    train_audiofret,
)

SAMPLE_RATE = 22050
TAB_INFO = {10: (1, 3), 11: (2, 7), 12: (3, 12)}
VOCAB_SIZE = 14
SPIKE = 30.0


def _deterministic_mel() -> torch.Tensor:
    generator = torch.Generator().manual_seed(7)
    return torch.rand(64, 18, generator=generator, dtype=torch.float32)


def _legacy_first_conv_cnn() -> nn.Sequential:
    layers: list[nn.Module] = []
    in_ch = 1
    for out_ch in (32, 64, 128):
        layers.extend(
            [
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
            ]
        )
        in_ch = out_ch
    return nn.Sequential(*layers)


class TestSpectralCueConditioning:
    def test_default_config_preserves_single_channel_architecture(self) -> None:
        config = AudioFeatureConfig()
        assert config.use_spectral_cues is False
        assert config.brightness_cutoff_hz == 1500.0
        extractor = AudioFeatureExtractor(config)
        assert tuple(extractor.cnn[0].weight.shape) == (32, 1, 3, 3)

    def test_one_channel_forward_matches_legacy_cnn_bitwise(self) -> None:
        torch.manual_seed(3)
        extractor = AudioFeatureExtractor(AudioFeatureConfig()).eval()
        legacy = _legacy_first_conv_cnn()
        legacy.load_state_dict(
            {
                k.removeprefix("cnn."): v
                for k, v in extractor.state_dict().items()
                if k.startswith("cnn.")
            }
        )
        legacy.eval()
        mel = _deterministic_mel().unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            first = extractor.cnn(mel)
            second = extractor.cnn(mel)
            reference = legacy(mel)
        assert torch.equal(first, second)
        assert torch.equal(first, reference)

    def test_zero_cue_warm_start_matches_one_channel_output(self) -> None:
        torch.manual_seed(11)
        one_channel = AudioFeatureExtractor(AudioFeatureConfig()).eval()
        three_channel = AudioFeatureExtractor(
            AudioFeatureConfig(use_spectral_cues=True)
        )
        expanded = expand_pretrained_first_conv_to_spectral_cues(
            one_channel.state_dict()
        )
        three_channel.load_state_dict(expanded)
        three_channel.eval()
        mel = _deterministic_mel()
        pitches = torch.tensor([64])
        with torch.no_grad():
            legacy_out = one_channel(mel.unsqueeze(0).unsqueeze(0), pitches)
            cue_zeros = torch.zeros_like(mel)
            spectral_out = three_channel(
                torch.stack([mel, cue_zeros, cue_zeros], dim=0).unsqueeze(0), pitches
            )
        assert torch.allclose(legacy_out, spectral_out, atol=1e-6)

    def test_expand_helper_slices_and_zero_initializes(self) -> None:
        weight = torch.randn(8, 1, 3, 3)
        state = {
            "cnn.0.weight": weight,
            "cnn.4.weight": torch.randn(16, 8, 3, 3),
            "audio_extractor.cnn.0.weight": weight.clone(),
        }
        expanded = expand_pretrained_first_conv_to_spectral_cues(state)
        first = expanded["cnn.0.weight"]
        assert tuple(first.shape) == (8, 3, 3, 3)
        assert torch.equal(first[:, 0:1, :, :], weight)
        assert torch.count_nonzero(first[:, 1:3, :, :]) == 0
        assert torch.equal(expanded["audio_extractor.cnn.0.weight"][:, 0:1], weight)
        assert torch.equal(expanded["cnn.4.weight"], state["cnn.4.weight"])
        again = expand_pretrained_first_conv_to_spectral_cues(expanded)
        assert torch.equal(again["cnn.0.weight"], first)
        with pytest.raises(ValueError):
            expand_pretrained_first_conv_to_spectral_cues({"other": weight})
        with pytest.raises(ValueError):
            expand_pretrained_first_conv_to_spectral_cues(
                {"cnn.0.weight": torch.randn(8, 2, 3, 3)}
            )

    def test_spectral_channels_follow_noise2fret_definitions(self) -> None:
        extractor = AudioFeatureExtractor(AudioFeatureConfig(use_spectral_cues=True))
        time = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
        high = (0.5 * np.sin(2 * np.pi * 4000.0 * time)).astype(np.float32)
        low = (0.5 * np.sin(2 * np.pi * 200.0 * time)).astype(np.float32)
        high_patch = extractor.extract_spectral_segment(high, SAMPLE_RATE, 0.5, 0.2)
        low_patch = extractor.extract_spectral_segment(low, SAMPLE_RATE, 0.5, 0.2)
        assert high_patch.shape == (3, 64, extractor.n_frames)
        mel_ref = extractor.extract_mel_segment(high, SAMPLE_RATE, 0.5, 0.2)
        assert np.array_equal(high_patch[0], mel_ref)
        assert float(high_patch[1].mean()) > 0.9
        assert float(low_patch[1].mean()) < 0.1
        flux = high_patch[2]
        assert float(flux.min()) >= 0.0
        assert float(flux.max()) <= 1.0 + 1e-6
        assert np.allclose(flux[:, 0], 0.0)

    def test_flux_channel_rewards_transient_bursts(self) -> None:
        extractor = AudioFeatureExtractor(AudioFeatureConfig(use_spectral_cues=True))
        rng = np.random.default_rng(5)
        time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
        burst = (rng.standard_normal(SAMPLE_RATE) * np.exp(-time / 0.05)).astype(
            np.float32
        )
        patch = extractor.extract_spectral_segment(burst, SAMPLE_RATE, 0.0, 0.2)
        flux = patch[2]
        assert float(flux.max()) > 0.0
        assert int(flux.argmax(axis=1).min()) <= 3

    def test_batch_spectral_patches_and_guard(self) -> None:
        notes = [
            {"start": 0.0, "duration": 0.2, "pitch": 64},
            {"start": 0.3, "duration": 0.15, "pitch": 45},
        ]
        audio = np.random.default_rng(1).standard_normal(SAMPLE_RATE).astype(np.float32)
        spectral = AudioFeatureExtractor(AudioFeatureConfig(use_spectral_cues=True))
        patches, pitches = spectral.extract_batch_spectral_patches(
            audio, SAMPLE_RATE, notes
        )
        assert tuple(patches.shape) == (2, 3, 64, spectral.n_frames)
        assert pitches.tolist() == [64, 45]
        plain = AudioFeatureExtractor(AudioFeatureConfig())
        with pytest.raises(ValueError):
            plain.extract_spectral_segment(audio, SAMPLE_RATE, 0.0)
        with pytest.raises(ValueError):
            plain.extract_batch_spectral_patches(audio, SAMPLE_RATE, notes)


def _spike_logits(targets: list[tuple[int, int]]) -> torch.Tensor:
    logits = torch.zeros(1, len(targets), VOCAB_SIZE)
    for position, token_id in targets:
        logits[0, position, token_id] = SPIKE
    return logits


class TestPlayabilityAuxLoss:
    def test_terms_finite_with_flow_gradients(self) -> None:
        torch.manual_seed(2)
        logits = torch.randn(1, 3, VOCAB_SIZE).requires_grad_(True)
        labels = torch.tensor([[10, 11, -100]])
        total, components = playability_aux_loss(
            logits, tab_token_info=TAB_INFO, labels=labels
        )
        assert components.keys() == {
            "expected_active_fret_error",
            "soft_string_activity",
            "chord_span_hinge",
        }
        assert torch.isfinite(total) and total.item() > 0.0
        for value in components.values():
            assert torch.isfinite(value)
        total.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()
        assert float(logits.grad.abs().sum()) > 0.0

    def test_span_hinge_zero_within_budget_and_positive_at_nine_frets(self) -> None:
        within = playability_aux_loss(
            _spike_logits([(0, 10), (1, 11)]),
            tab_token_info=TAB_INFO,
            labels=torch.tensor([[10, 11]]),
            chord_cluster_ids=torch.tensor([[0, 0]]),
        )[1]["chord_span_hinge"]
        assert within.item() == 0.0
        stretch = playability_aux_loss(
            _spike_logits([(0, 10), (1, 12)]),
            tab_token_info=TAB_INFO,
            labels=torch.tensor([[10, 12]]),
            chord_cluster_ids=torch.tensor([[0, 0]]),
        )[1]["chord_span_hinge"]
        assert stretch.item() > 0.0
        assert abs(stretch.item() - 0.8) < 1e-3

    def test_single_member_clusters_and_open_frets_stay_zero(self) -> None:
        single = playability_aux_loss(
            _spike_logits([(0, 10), (1, 11)]),
            tab_token_info=TAB_INFO,
            labels=torch.tensor([[10, 11]]),
            chord_cluster_ids=torch.tensor([[0, -1]]),
        )[1]["chord_span_hinge"]
        assert single.item() == 0.0
        open_chord = playability_aux_loss(
            _spike_logits([(0, 10), (1, 10)]),
            tab_token_info=TAB_INFO,
            labels=torch.tensor([[10, 10]]),
            chord_cluster_ids=torch.tensor([[0, 0]]),
        )[1]["chord_span_hinge"]
        assert open_chord.item() == 0.0

    def test_string_activity_prefers_correct_string(self) -> None:
        correct = playability_aux_loss(
            _spike_logits([(0, 10)]),
            tab_token_info=TAB_INFO,
            labels=torch.tensor([[10]]),
        )[1]["soft_string_activity"]
        wrong = playability_aux_loss(
            _spike_logits([(0, 12)]),
            tab_token_info=TAB_INFO,
            labels=torch.tensor([[10]]),
        )[1]["soft_string_activity"]
        assert correct.item() < 1e-3
        assert wrong.item() > correct.item() + 0.5

    def test_no_supervised_positions_returns_graph_connected_zero(self) -> None:
        logits = torch.randn(1, 2, VOCAB_SIZE, requires_grad=True)
        total, _ = playability_aux_loss(
            logits,
            tab_token_info=TAB_INFO,
            labels=torch.full((1, 2), -100),
        )
        assert total.item() == 0.0
        total.backward()
        assert torch.isfinite(logits.grad).all()
        assert float(logits.grad.abs().sum()) == 0.0

    def test_bf16_logits_produce_finite_fp32_terms(self) -> None:
        logits = torch.randn(1, 2, VOCAB_SIZE).bfloat16()
        total, components = playability_aux_loss(
            logits,
            tab_token_info=TAB_INFO,
            labels=torch.tensor([[10, 11]]),
        )
        assert total.dtype == torch.float32
        assert torch.isfinite(total)
        assert all(torch.isfinite(value) for value in components.values())

    def test_invalid_inputs_raise(self) -> None:
        logits = torch.randn(1, 2, VOCAB_SIZE)
        labels = torch.tensor([[10, 11]])
        with pytest.raises(ValueError):
            playability_aux_loss(
                logits, tab_token_info=TAB_INFO, labels=torch.tensor([[10]])
            )
        with pytest.raises(ValueError):
            playability_aux_loss(logits, tab_token_info={}, labels=labels)
        with pytest.raises(ValueError):
            playability_aux_loss(
                logits,
                tab_token_info=TAB_INFO,
                labels=labels,
                temperature=0.0,
            )
        with pytest.raises(ValueError):
            playability_aux_loss(
                logits,
                tab_token_info=TAB_INFO,
                labels=labels,
                max_fret_span=-1.0,
            )
        with pytest.raises(ValueError):
            playability_aux_loss(
                logits,
                tab_token_info=TAB_INFO,
                labels=labels,
                chord_cluster_ids=torch.tensor([[0, 0, 0]]),
            )
        with pytest.raises(ValueError):
            tab_subspace_probabilities(logits, [999])

    def test_build_tab_token_table_parses_and_rejects(self) -> None:
        table = build_tab_token_table(
            {"TAB<1,0>": 5, "TAB<6,24>": 99, "NOTE_ON<52>": 3, "TAB<bad>": 7}
        )
        assert table == {5: (1, 0), 99: (6, 24)}
        with pytest.raises(ValueError):
            build_tab_token_table({"NOTE_ON<52>": 3})


def _explicit_tokenizer() -> MidiTabTokenizerV3:
    decoder: dict[str, int] = {"TIME_SHIFT<0>": 0}
    for string in range(1, 7):
        for fret in range(25):
            decoder[f"TAB<{string},{fret}>"] = len(decoder)
    for pitch in range(128):
        decoder[f"NOTE_ON_PITCH<{pitch}>"] = len(decoder)
    for pitch in range(128):
        decoder[f"NOTE_OFF_PITCH<{pitch}>"] = len(decoder)
    return MidiTabTokenizerV3({"CAPO<0>": 0, "TUNING<64,59,55,50,45,40>": 1}, decoder)


class TestExplicitNoteEventDecoding:
    def test_default_mode_is_opt_in(self) -> None:
        assert EXPLICIT_DECODER_NOTE_EVENTS is False

    def test_state_machine_enforces_on_tab_off_order(self) -> None:
        tokenizer = _explicit_tokenizer()
        processor = ExplicitNoteEventConstrainedProcessor(tokenizer)
        vocab = len(tokenizer.shared_token_to_id)
        on_ids = set(processor.all_note_on_ids)
        assert tokenizer.shared_token_to_id["NOTE_ON_PITCH<10>"] not in on_ids
        eos = tokenizer.shared_token_to_id["<eos>"]

        def allowed(tokens: list[str]) -> set[int]:
            ids = [tokenizer.shared_token_to_id[t] for t in tokens]
            masked = processor(torch.tensor([ids]), torch.zeros((1, vocab)))
            return set((masked[0] > float("-inf")).nonzero(as_tuple=True)[0].tolist())

        assert allowed(["<pad>"]) == on_ids | {eos}
        after_on = allowed(["<pad>", "NOTE_ON_PITCH<64>"])
        assert after_on == {
            tid for tid, pitch in processor.tab_token_pitch.items() if pitch == 64
        }
        off64 = tokenizer.shared_token_to_id["NOTE_OFF_PITCH<64>"]
        off52 = tokenizer.shared_token_to_id["NOTE_OFF_PITCH<52>"]
        after_tab = allowed(["<pad>", "NOTE_ON_PITCH<64>", "TAB<1,0>"])
        assert off64 in after_tab
        assert off52 not in after_tab
        assert on_ids <= after_tab
        after_off = allowed(
            ["<pad>", "NOTE_ON_PITCH<64>", "TAB<1,0>", "NOTE_OFF_PITCH<64>"]
        )
        assert after_off == on_ids | {eos}

    def test_chord_second_on_masks_until_matching_tab(self) -> None:
        tokenizer = _explicit_tokenizer()
        processor = ExplicitNoteEventConstrainedProcessor(tokenizer)
        vocab = len(tokenizer.shared_token_to_id)
        prefix = ["<pad>", "NOTE_ON_PITCH<64>", "TAB<1,0>", "NOTE_ON_PITCH<59>"]
        ids = [tokenizer.shared_token_to_id[t] for t in prefix]
        masked = processor(torch.tensor([ids]), torch.zeros((1, vocab)))
        finite = set((masked[0] > float("-inf")).nonzero(as_tuple=True)[0].tolist())
        expected = {
            tid for tid, pitch in processor.tab_token_pitch.items() if pitch == 59
        }
        assert finite == expected

    def test_standard_vocabulary_without_pitch_events_rejected(self) -> None:
        tokenizer = MidiTabTokenizerV3.load(DEFAULT_TOKENIZER_PATH)
        with pytest.raises(ValueError):
            ExplicitNoteEventConstrainedProcessor(tokenizer)
        decoder = {"TAB<1,0>": 0, "NOTE_ON_PITCH<64>": 1}
        partial = MidiTabTokenizerV3({}, decoder)
        with pytest.raises(ValueError):
            ExplicitNoteEventConstrainedProcessor(partial)

    def test_plan_builder_orders_and_validates_pitch(self) -> None:
        notes = [
            {"start": 0.5, "pitch": 59, "string": 2, "fret": 0},
            {"start": 0.0, "pitch": 64, "string": 1, "fret": 0},
        ]
        plan = build_explicit_note_event_plan(notes)
        assert plan == [
            ("note_on", 64),
            ("tab", 1, 0),
            ("note_off", 64),
            ("note_on", 59),
            ("tab", 2, 0),
            ("note_off", 59),
        ]
        with pytest.raises(ValueError):
            build_explicit_note_event_plan(
                [{"start": 0.0, "pitch": 64, "string": 1, "fret": 5}]
            )
        with pytest.raises(ValueError):
            build_explicit_note_event_plan(
                [{"start": 0.0, "pitch": 64, "string": 7, "fret": 0}]
            )


class TestTrainerWiring:
    def test_helper_scales_components_by_weight(self) -> None:
        torch.manual_seed(4)
        logits = torch.randn(1, 3, VOCAB_SIZE).requires_grad_(True)
        labels = torch.tensor([[10, 11, 12]])
        chord = torch.tensor([[0, 0, -1]])
        total, components = _audiofret_playability_aux_loss(
            logits, labels, chord, TAB_INFO, 0.15
        )
        expected = 0.15 * sum(components.values())
        assert abs(total.item() - expected) < 1e-6
        total.backward()
        assert torch.isfinite(logits.grad).all()
        assert float(logits.grad.abs().sum()) > 0.0

    def test_negative_weight_rejected_before_training(self) -> None:
        with pytest.raises(ValueError):
            train_audiofret(
                Path("corpus"),
                Path("pretrained.pt"),
                Path("out"),
                playability_aux_weight=-0.5,
            )
        with pytest.raises(ValueError):
            train_audiofret(
                Path("corpus"),
                Path("pretrained.pt"),
                Path("out"),
                playability_aux_weight=float("nan"),
            )

    def test_dataset_tags_chord_clusters_at_tab_positions(self) -> None:
        notes = [
            {"start": 0.0, "duration": 0.1, "pitch": 64, "string": 1, "fret": 0},
            {"start": 0.0, "duration": 0.1, "pitch": 67, "string": 2, "fret": 0},
            {"start": 0.3, "duration": 0.1, "pitch": 60, "string": 3, "fret": 0},
            {"start": 0.5, "duration": 0.1, "pitch": 62, "string": 4, "fret": 0},
            {"start": 0.51, "duration": 0.1, "pitch": 66, "string": 5, "fret": 0},
        ]
        mels = np.stack([np.full((4, 3), i, dtype=np.float16) for i in range(5)])
        song = {
            "gt_notes": notes,
            "mels_gt": mels,
            "capo": 0,
            "cond_tuning": STANDARD_TUNING,
            "effective_open_hl": STANDARD_TUNING,
        }
        dataset = CachedAudioFretDataset(
            [song],
            _PositionTokenizer(),
            augment=False,
            sources=("gt",),
            include_noisy=False,
        )
        item = dataset[0]
        assert item["chord_ids"] == [0, -1, 0, -1, -1, -1, 1, -1, 1, -1, -1]
        assert len(item["chord_ids"]) == len(item["labels"])

    def test_unlabeled_chord_members_stay_untagged(self) -> None:
        notes = [
            {"start": 0.0, "duration": 0.1, "pitch": 64, "string": 1, "fret": 0},
            {"start": 0.0, "duration": 0.1, "pitch": 67, "string": None, "fret": None},
            {"start": 0.0, "duration": 0.1, "pitch": 71, "string": 3, "fret": 0},
            {"start": 0.3, "duration": 0.1, "pitch": 60, "string": 4, "fret": 0},
        ]
        mels = np.stack([np.full((4, 3), i, dtype=np.float16) for i in range(4)])
        song = {
            "gt_notes": notes,
            "mels_gt": mels,
            "capo": 0,
            "cond_tuning": STANDARD_TUNING,
            "effective_open_hl": STANDARD_TUNING,
        }
        dataset = CachedAudioFretDataset(
            [song],
            _PositionTokenizer(),
            augment=False,
            sources=("gt",),
            include_noisy=False,
        )
        item = dataset[0]
        assert item["chord_ids"][0] == 0
        assert item["chord_ids"][2] == -1
        assert item["chord_ids"][4] == 0

    def test_collate_pads_chord_ids_with_minus_one(self) -> None:
        long_item = {
            "input_ids": [1, 2, 3],
            "labels": [10, 11, 12, 1],
            "chord_ids": [0, -1, 0, -1],
            "mels": torch.zeros((2, 1, 4, 3)),
            "pitches": torch.tensor([64, 67]),
            "num_notes": 2,
        }
        short_item = {
            "input_ids": [1, 2],
            "labels": [10, 1],
            "chord_ids": [0, -1],
            "mels": torch.zeros((1, 1, 4, 3)),
            "pitches": torch.tensor([64]),
            "num_notes": 1,
        }
        batch = _collate_audiofret([long_item, short_item], 0)
        assert batch["chord_ids"].shape == (2, 4)
        assert batch["chord_ids"][0].tolist() == [0, -1, 0, -1]
        assert batch["chord_ids"][1].tolist() == [0, -1, -1, -1]

    def test_audiofret_preset_loads_through_training_config(self) -> None:
        from src.training.training_cli import load_config

        cfg = load_config("audiofret", None)
        assert cfg.playability_aux_weight == pytest.approx(0.15)

    def test_playability_loss_isolates_chord_clusters_across_batch_rows(self) -> None:
        tab_info = {
            10: (1, 2),
            11: (2, 3),
            12: (1, 12),
            13: (2, 13),
        }
        logits = torch.full((2, 2, 20), -20.0)
        logits[0, 0, 10] = 20.0
        logits[0, 1, 11] = 20.0
        logits[1, 0, 12] = 20.0
        logits[1, 1, 13] = 20.0
        labels = torch.tensor([[10, 11], [12, 13]])
        chord_ids = torch.tensor([[0, 0], [0, 0]])
        _, components = playability_aux_loss(
            logits,
            labels=labels,
            tab_token_info=tab_info,
            chord_cluster_ids=chord_ids,
            max_fret_span=5.0,
        )
        assert float(components["chord_span_hinge"].item()) == pytest.approx(
            0.0, abs=1e-6
        )


class _PositionTokenizer:
    """Minimal tokenizer stub exposing only dataset-contract methods."""

    shared_token_to_id = {"<pad>": 0, "<eos>": 1}

    def build_conditioning_prefix(self, capo: int, tuning: tuple) -> list[str]:
        return ["CAPO", "TUNING"]

    def encode_encoder_tokens_shared(self, tokens: list[str]) -> list[int]:
        return list(range(2, len(tokens) + 2))

    def encode_decoder_tokens_shared(self, tokens: list[str]) -> list[int]:
        return [0 if token == "<pad>" else 2 for token in tokens]
