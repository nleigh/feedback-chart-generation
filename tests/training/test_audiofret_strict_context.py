"""Experimental context constraints never trade pitch for duration/chord legality."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from src.training.audiofret_strict_context import StrictDetectorContext

OPEN = (64, 59, 55, 50, 45, 40)


def tokenizer() -> SimpleNamespace:
    """Build a full physical TAB vocabulary without loading an ML model."""
    tokens = ["<pad>", "<eos>", "<sos>"]
    tokens += [f"TAB<{s},{f}>" for s in range(1, 7) for f in range(25)]
    tokens += [f"TIME_SHIFT<{d}>" for d in range(0, 5001, 100)]
    return SimpleNamespace(shared_token_to_id={t: i for i, t in enumerate(tokens)})


class TestStrictDetectorContext:
    def test_retain_feasible_prefers_cardinality_before_detector_order(self):
        tok = tokenizer()
        notes = [dict(start=0, pitch=p, duration=0.2) for p in (41, 39, 77, 81)]
        proc = StrictDetectorContext(
            notes, tok, OPEN, infeasible_policy="retain_feasible"
        )
        assert proc.abstentions == {1: "out_of_range", 0: "no_joint_assignment"}
        prefix = [proc.pad]
        for _ in range(2 * len(notes) + 1):
            prefix.append(min(proc.allowed(prefix)))
        proc.validate(prefix[1:])
        assert prefix[1:4:2] == [proc.pad, proc.pad]
        assert all(t != proc.pad for t in prefix[5:8:2])

    def test_retain_feasible_handles_oversubscribed_open_unisons(self):
        tok = tokenizer()
        notes = [dict(start=0, pitch=64, duration=0.2)] * 7
        proc = StrictDetectorContext(
            notes, tok, OPEN, infeasible_policy="retain_feasible"
        )
        assert list(proc.abstentions) == [3, 4, 5, 6]
        assert set(proc.abstentions.values()) == {"polyphony_exceeds_strings"}

    def test_abstention_preserves_slots_and_valid_pitches(self):
        tok = tokenizer()
        ids = tok.shared_token_to_id
        proc = StrictDetectorContext(
            [dict(start=0, pitch=p, duration=0.2) for p in (39, 60, 64)],
            tok,
            OPEN,
            infeasible_policy="abstain",
        )
        assert proc.abstentions == {0: "out_of_range"}
        prefix = [ids["<sos>"]]
        for _ in range(7):
            prefix.append(min(proc.allowed(prefix)))
        proc.validate(prefix[1:])
        assert prefix[1] == ids["<pad>"]
        assert prefix[2] == ids["TIME_SHIFT<0>"]
        assert len(prefix[1:]) == 7
        bad = prefix[1:]
        bad[0] = ids["TAB<6,0>"]
        with pytest.raises(ValueError, match="contract"):
            proc.validate(bad)

    def test_infeasible_chord_is_explicitly_unvoiced_not_dropped(self):
        tok = tokenizer()
        proc = StrictDetectorContext(
            [dict(start=0, pitch=p, duration=0.2) for p in (41, 77)],
            tok,
            OPEN,
            infeasible_policy="abstain",
        )
        assert proc.abstentions == {0: "no_joint_assignment", 1: "no_joint_assignment"}
        prefix = [0]
        for _ in range(5):
            prefix.append(min(proc.allowed(prefix)))
        proc.validate(prefix[1:])
        assert prefix[1:-1:2] == [0, 0]

    def test_excess_polyphony_and_undeclared_pad_fail_honestly(self):
        tok = tokenizer()
        notes = [dict(start=0, pitch=64, duration=0.2)] * 7
        proc = StrictDetectorContext(notes, tok, OPEN, infeasible_policy="abstain")
        assert set(proc.abstentions.values()) == {"polyphony_exceeds_strings"}
        proc = StrictDetectorContext(notes[:1], tok, OPEN, infeasible_policy="abstain")
        with pytest.raises(ValueError, match="contract"):
            proc.validate([0, tok.shared_token_to_id["TIME_SHIFT<200>"], 1])

    def test_preserves_unison_multiplicity_and_forces_chord_boundary(self):
        tok = tokenizer()
        ids = tok.shared_token_to_id
        proc = StrictDetectorContext(
            [dict(start=0, pitch=64, duration=0.3)] * 2, tok, OPEN
        )
        prefix = [ids["<sos>"], ids["TAB<1,0>"]]
        assert proc.allowed(prefix) == [ids["TIME_SHIFT<0>"]]
        prefix.append(ids["TIME_SHIFT<0>"])
        choices = proc.allowed(prefix)
        assert ids["TAB<1,0>"] not in choices
        assert ids["TAB<2,5>"] in choices
        prefix.append(ids["TAB<2,5>"])
        assert proc.allowed(prefix) == [ids["TIME_SHIFT<300>"]]

    def test_prefix_lookahead_avoids_string_dead_end(self):
        tok = tokenizer()
        proc = StrictDetectorContext(
            [dict(start=0, pitch=p, duration=0.2) for p in (64, 88)],
            tok,
            OPEN,
            max_span=24,
        )
        assert tok.shared_token_to_id["TAB<1,0>"] not in proc.allowed([2])

    def test_neighbor_chain_does_not_merge_distinct_onset_groups(self):
        tok = tokenizer()
        proc = StrictDetectorContext(
            [
                dict(start=t, pitch=p, duration=0.2)
                for t, p in ((0, 60), (0.015, 64), (0.030, 67))
            ],
            tok,
            OPEN,
        )
        assert proc.groups == [(0, 2), (2, 3)]
        assert proc.durations == [
            tok.shared_token_to_id[f"TIME_SHIFT<{d}>"] for d in (0, 200, 200)
        ]

    def test_out_of_range_fails_before_generation(self):
        with pytest.raises(ValueError, match="No exact-pitch"):
            StrictDetectorContext(
                [dict(start=0, pitch=39, duration=0.2)], tokenizer(), OPEN
            )

    def test_hostile_logits_cannot_select_wrong_pitch(self):
        tok = tokenizer()
        ids = tok.shared_token_to_id
        proc = StrictDetectorContext([dict(start=0, pitch=60, duration=0.2)], tok, OPEN)
        scores = torch.zeros(1, len(ids))
        scores[0, ids["TAB<1,24>"]] = 1e6
        prefix = [ids["<sos>"]]
        for _ in range(3):
            prefix.append(int(proc(torch.tensor([prefix]), scores).argmax()))
        inverse = {v: k for k, v in ids.items()}
        tab = inverse[prefix[1]]
        s, f = map(int, tab[4:-1].split(","))
        assert OPEN[s - 1] + f == 60
        assert prefix[-1] == ids["<eos>"]

    def test_no_finite_allowed_score_fails_closed(self):
        tok = tokenizer()
        proc = StrictDetectorContext([dict(start=0, pitch=60, duration=0.2)], tok, OPEN)
        with pytest.raises(ValueError, match="No finite score"):
            proc(
                torch.tensor([[2]]),
                torch.full((1, len(tok.shared_token_to_id)), float("-inf")),
            )
