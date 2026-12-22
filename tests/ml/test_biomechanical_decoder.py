"""Tests for biomechanical Viterbi and hand-position beam search decoder."""

from __future__ import annotations

import time

from src.ml.biomechanical_decoder import (
    BiomechanicalDecoder,
    FingeringPosition,
    compute_chord_span_cost,
    compute_hand_span_cost,
    get_candidate_fingerings_for_midi,
)


class TestBiomechanicalDecoder:
    """Validate hand span cost, beam decoding, and fret jump penalties."""

    def test_open_string_transition_has_zero_span_cost(self) -> None:
        pos_open = FingeringPosition(string=0, fret=0)
        pos_high = FingeringPosition(string=1, fret=12)

        cost = compute_hand_span_cost(pos_open, pos_high)
        assert cost == 0.0

    def test_large_fret_jump_penalized(self) -> None:
        pos1 = FingeringPosition(string=0, fret=3)
        pos2_near = FingeringPosition(string=1, fret=5)
        pos2_far = FingeringPosition(string=1, fret=15)

        cost_near = compute_hand_span_cost(pos1, pos2_near)
        cost_far = compute_hand_span_cost(pos1, pos2_far)

        assert cost_far > cost_near * 3

    def test_velocity_shift_penalty(self) -> None:
        pos1 = FingeringPosition(string=0, fret=3, time=0.0)
        pos2 = FingeringPosition(
            string=0, fret=15, time=0.05
        )  # 12 frets in 50ms (fast)
        pos3 = FingeringPosition(string=0, fret=15, time=2.0)  # 12 frets in 2s (slow)

        cost_fast = compute_hand_span_cost(pos1, pos2, dt=0.05)
        cost_slow = compute_hand_span_cost(pos1, pos3, dt=2.0)

        assert cost_fast > cost_slow

    def test_viterbi_decoding_selects_ergonomic_path(self) -> None:
        decoder = BiomechanicalDecoder(beam_width=5)

        # Candidate notes where high fret is slightly higher prob, but low fret is ergonomic
        candidates = [
            [
                (FingeringPosition(string=0, fret=5, time=0.0), 0.8),
                (FingeringPosition(string=1, fret=12, time=0.0), 0.9),
            ],
            [
                (FingeringPosition(string=0, fret=7, time=0.2), 0.8),
                (FingeringPosition(string=1, fret=14, time=0.2), 0.9),
            ],
            [
                (FingeringPosition(string=0, fret=8, time=0.4), 0.8),
                (FingeringPosition(string=1, fret=15, time=0.4), 0.9),
            ],
        ]

        path = decoder.decode_sequence(candidates)
        assert len(path) == 3
        strings = [p.string for p in path]
        assert len(set(strings)) == 1

    def test_candidate_fingerings_for_midi(self) -> None:
        # Middle C (MIDI 60) can be played on String 1 Fret 15, String 2 Fret 10, String 3 Fret 5, String 4 Fret 1
        candidates = get_candidate_fingerings_for_midi(60)
        assert len(candidates) >= 3
        for c in candidates:
            # Check pitch formula: tuning[string] + fret == 60
            from src.ml.biomechanical_decoder import STANDARD_TUNING

            assert STANDARD_TUNING[c.string] + c.fret == 60

    def test_chord_span_and_collision_cost(self) -> None:
        # Valid playable chord: C major open chord (x 3 2 0 1 0)
        valid_chord = [
            FingeringPosition(string=1, fret=3),
            FingeringPosition(string=2, fret=2),
            FingeringPosition(string=3, fret=0),
            FingeringPosition(string=4, fret=1),
            FingeringPosition(string=5, fret=0),
        ]
        assert compute_chord_span_cost(valid_chord, hand_box_limit=4) == 0.0

        # Impossible span: Fret 2 and Fret 12 simultaneously
        impossible_span = [
            FingeringPosition(string=0, fret=2),
            FingeringPosition(string=1, fret=12),
        ]
        assert compute_chord_span_cost(impossible_span, hand_box_limit=4) > 0.0

        # Impossible collision: Two notes on string 0 simultaneously
        collision_chord = [
            FingeringPosition(string=0, fret=3),
            FingeringPosition(string=0, fret=5),
        ]
        assert compute_chord_span_cost(collision_chord) >= 100.0

    def test_optimize_note_sequence_and_playability_accuracy(self) -> None:
        decoder = BiomechanicalDecoder()

        raw_notes = [
            {"time": 0.0, "string": 0, "fret": 5, "sus": 0.2, "confidence": 0.9},
            {
                "time": 0.2,
                "string": 1,
                "fret": 14,
                "sus": 0.2,
                "confidence": 0.9,
            },  # Awkward jump
            {"time": 0.4, "string": 0, "fret": 7, "sus": 0.2, "confidence": 0.9},
            {"time": 0.6, "string": 0, "fret": 8, "sus": 0.2, "confidence": 0.9},
        ]

        optimized = decoder.optimize_note_sequence(raw_notes)
        assert len(optimized) == len(raw_notes)

        metrics = decoder.compute_playability_metrics(optimized)
        assert metrics["playability_accuracy"] >= 0.95

    def test_optimize_note_sequence_preserves_every_chord_note(self) -> None:
        decoder = BiomechanicalDecoder()
        raw_notes = [
            {"time": 0.0, "string": 0, "fret": 3, "sus": 0.5, "confidence": 0.9},
            {"time": 0.0, "string": 1, "fret": 2, "sus": 0.5, "confidence": 0.9},
            {"time": 0.0, "string": 2, "fret": 0, "sus": 0.5, "confidence": 0.9},
            {"time": 0.5, "string": 0, "fret": 5, "sus": 0.2, "confidence": 0.8},
        ]

        optimized = decoder.optimize_note_sequence(raw_notes)

        assert len(optimized) == len(raw_notes)
        chord = [note for note in optimized if note["time"] == 0.0]
        assert len(chord) == 3
        assert len({note["string"] for note in chord}) == 3
        assert sorted(note["expectedMidi"] for note in chord) == [43, 47, 50]

    def test_decoding_latency_budget(self) -> None:
        decoder = BiomechanicalDecoder(beam_width=5)
        sequence = [
            [
                (FingeringPosition(string=s, fret=f, time=0.01 * step_idx), 0.2)
                for s in range(6)
                for f in range(5)
            ]
            for step_idx in range(100)
        ]

        start = time.perf_counter()
        decoder.decode_sequence(sequence)
        duration_ms = (time.perf_counter() - start) * 1000

        # Must be well under 50.0ms per frame in CI environments
        assert duration_ms / 100 < 50.0


def test_default_preserves_physical_shift_cost() -> None:
    """The alternative distance model is opt-in."""
    a, b = FingeringPosition(string=0, fret=5), FingeringPosition(string=1, fret=15)
    cost = compute_hand_span_cost(a, b)
    assert cost == compute_hand_span_cost(a, b, use_physical_fret_distance=True)
    assert cost != compute_hand_span_cost(a, b, use_physical_fret_distance=False)
