from __future__ import annotations

import pytest
import torch

from src.ml.fretboard_decoder import FretboardViterbiDecoder, decode_fretboard


class TestFretboardDecoder:
    """Tests for deterministic constrained decoding and Viterbi smoothing."""

    def test_selects_at_most_one_fret_per_string(self) -> None:
        probabilities = torch.zeros(3, 6, 20)
        probabilities[:, 0, 3] = 0.8
        probabilities[:, 0, 10] = 0.7

        decoded = decode_fretboard(probabilities)

        assert torch.all(decoded.sum(dim=-1) <= 1)
        assert torch.all(decoded[:, 0, 3])
        assert not torch.any(decoded[:, 0, 10])

    def test_rejects_wrong_shape(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            decode_fretboard(torch.zeros(6, 20))

    def test_empty_tensor_returns_empty(self) -> None:
        empty = torch.zeros(0, 6, 20)
        decoded = decode_fretboard(empty)
        assert decoded.shape == (0, 6, 20)
        assert decoded.dtype == torch.bool

    def test_pitch_map_structure_and_unisons(self) -> None:
        decoder = FretboardViterbiDecoder(num_strings=6, num_frets=20)
        pitch_map = decoder.get_pitch_map()

        assert 40 in pitch_map
        assert (0, 0) in pitch_map[40]

        assert 45 in pitch_map
        coords_45 = pitch_map[45]
        assert (0, 5) in coords_45
        assert (1, 0) in coords_45

        assert 50 in pitch_map
        coords_50 = pitch_map[50]
        assert (0, 10) in coords_50
        assert (1, 5) in coords_50
        assert (2, 0) in coords_50

        assert decoder.pitch_for_string_fret(0, 5) == 45
        assert decoder.pitch_for_string_fret(1, 0) == 45
        with pytest.raises(ValueError, match="Invalid string_idx"):
            decoder.pitch_for_string_fret(7, 0)

    def test_resolves_unison_ambiguity_open_a_vs_low_e_5th_fret(self) -> None:
        decoder = FretboardViterbiDecoder(num_strings=6, num_frets=20)
        probabilities = torch.zeros(5, 6, 20)
        probabilities[:, 0, 5] = 0.9
        probabilities[:, 1, 0] = 0.6

        resolved = decoder.resolve_unisons(probabilities, threshold=0.5)
        assert torch.all(resolved[:, 0, 5] == 0.9)
        assert torch.all(resolved[:, 1, 0] == 0.0)

        decoded = decoder.decode(probabilities)
        assert torch.all(decoded[:, 0, 5])
        assert not torch.any(decoded[:, 1, 0])

    def test_resolves_unison_in_high_position_context(self) -> None:
        decoder = FretboardViterbiDecoder(num_strings=6, num_frets=20)
        probabilities = torch.zeros(4, 6, 20)
        probabilities[:, 1, 7] = 0.85
        probabilities[:, 2, 7] = 0.85

        probabilities[:, 0, 5] = 0.8
        probabilities[:, 1, 0] = 0.75

        decoded = decoder.decode(probabilities)
        assert torch.all(decoded[:, 0, 5])
        assert not torch.any(decoded[:, 1, 0])

    def test_fast_scale_hand_position_continuity(self) -> None:
        decoder = FretboardViterbiDecoder(num_strings=6, num_frets=20)
        frames = 6
        probabilities = torch.zeros(frames, 6, 20)

        probabilities[0, 0, 12] = 0.9
        probabilities[1, 0, 15] = 0.9
        probabilities[2, 1, 12] = 0.9
        probabilities[3, 1, 14] = 0.9
        probabilities[4, 2, 12] = 0.9
        probabilities[5, 2, 14] = 0.9

        decoded = decoder.decode(probabilities)

        for t in range(frames):
            assert decoded[t].sum() == 1
        assert decoded[0, 0, 12]
        assert decoded[1, 0, 15]
        assert decoded[2, 1, 12]
        assert decoded[3, 1, 14]
        assert decoded[4, 2, 12]
        assert decoded[5, 2, 14]

        violations = decoder.compute_playability_violations(decoded)
        assert violations == 0.0

    def test_multi_string_chord_span_constraint(self) -> None:
        decoder = FretboardViterbiDecoder(num_strings=6, num_frets=20, max_hand_span=4)
        probabilities = torch.zeros(3, 6, 20)
        probabilities[:, 1, 3] = 0.9
        probabilities[:, 2, 2] = 0.9
        probabilities[:, 3, 0] = 0.9
        probabilities[:, 4, 1] = 0.9
        probabilities[:, 5, 0] = 0.9

        decoded = decoder.decode(probabilities)
        assert torch.all(decoded[:, 1, 3])
        assert torch.all(decoded[:, 2, 2])
        assert torch.all(decoded[:, 3, 0])
        assert torch.all(decoded[:, 4, 1])
        assert torch.all(decoded[:, 5, 0])

        violations = decoder.compute_playability_violations(decoded)
        assert violations == 0.0

    def test_open_string_transition_shift(self) -> None:
        decoder = FretboardViterbiDecoder(
            num_strings=6, num_frets=20, open_transition_damping=0.1
        )
        frames = 8
        probabilities = torch.zeros(frames, 6, 20)

        probabilities[0:3, 1, 12] = 0.9
        probabilities[0:3, 2, 14] = 0.9

        probabilities[3:5, 0, 0] = 0.95

        probabilities[5:8, 1, 2] = 0.9
        probabilities[5:8, 2, 4] = 0.9

        decoded = decoder.decode(probabilities)

        assert torch.all(decoded[0:3, 1, 12])
        assert torch.all(decoded[0:3, 2, 14])
        assert torch.all(decoded[3:5, 0, 0])
        assert torch.all(decoded[5:8, 1, 2])
        assert torch.all(decoded[5:8, 2, 4])

        violations = decoder.compute_playability_violations(decoded)
        assert violations == 0.0

    def test_decode_to_notes_structure(self) -> None:
        decoder = FretboardViterbiDecoder(num_strings=6, num_frets=20)
        probabilities = torch.zeros(10, 6, 20)
        probabilities[2:6, 1, 5] = 0.85

        notes = decoder.decode_to_notes(probabilities)
        assert len(notes) == 1
        note = notes[0]
        assert note["string"] == 1
        assert note["fret"] == 5
        assert note["confidence"] == 0.85
        assert note["time"] > 0
        assert note["sus"] > 0

    def test_custom_tuning_validation(self) -> None:
        drop_d_midi = [38, 45, 50, 55, 59, 64]
        decoder = FretboardViterbiDecoder(
            num_strings=6, num_frets=20, open_string_midi=drop_d_midi
        )
        assert decoder.pitch_for_string_fret(0, 0) == 38
        assert decoder.pitch_for_string_fret(0, 2) == 40

        with pytest.raises(ValueError, match="length"):
            FretboardViterbiDecoder(num_strings=6, open_string_midi=[40, 45])

    def test_invalid_initialization_parameters(self) -> None:
        with pytest.raises(ValueError, match="num_strings"):
            FretboardViterbiDecoder(num_strings=0)
        with pytest.raises(ValueError, match="num_frets"):
            FretboardViterbiDecoder(num_frets=-1)
        with pytest.raises(ValueError, match="max_hand_span"):
            FretboardViterbiDecoder(max_hand_span=0)

    def test_all_silence_input(self) -> None:
        probabilities = torch.zeros(10, 6, 20)
        decoded = decode_fretboard(probabilities, threshold=0.5)
        assert not decoded.any()

    def test_playability_violations_detection(self) -> None:
        decoder = FretboardViterbiDecoder(num_strings=6, num_frets=20, max_hand_span=4)

        assert decoder.compute_playability_violations(torch.zeros(0, 6, 20)) == 0.0
        assert decoder.compute_playability_violations(torch.zeros(6, 20)) == 0.0

        valid = torch.zeros(5, 6, 20, dtype=torch.bool)
        valid[:, 0, 3] = True
        valid[:, 1, 5] = True
        assert decoder.compute_playability_violations(valid) == 0.0

        invalid_span = torch.zeros(5, 6, 20, dtype=torch.bool)
        invalid_span[:, 0, 1] = True
        invalid_span[:, 1, 10] = True
        assert decoder.compute_playability_violations(invalid_span) == 1.0

        invalid_multi_fret = torch.zeros(5, 6, 20, dtype=torch.bool)
        invalid_multi_fret[:, 0, 3] = True
        invalid_multi_fret[:, 0, 5] = True
        assert decoder.compute_playability_violations(invalid_multi_fret) == 1.0

    def test_resolve_unisons_edge_cases(self) -> None:
        decoder = FretboardViterbiDecoder(num_strings=6, num_frets=20)
        with pytest.raises(ValueError, match="shape"):
            decoder.resolve_unisons(torch.zeros(6, 20))

        empty = torch.zeros(0, 6, 20)
        assert decoder.resolve_unisons(empty).shape == (0, 6, 20)

    def test_decode_edge_cases(self) -> None:
        decoder = FretboardViterbiDecoder(num_strings=6, num_frets=20)
        with pytest.raises(ValueError, match="shape"):
            decoder.decode(torch.zeros(6, 20))

        empty = torch.zeros(0, 6, 20)
        assert decoder.decode(empty).shape == (0, 6, 20)

    def test_decode_fretboard_empty(self) -> None:
        empty = torch.zeros(0, 6, 20)
        assert decode_fretboard(empty).shape == (0, 6, 20)
