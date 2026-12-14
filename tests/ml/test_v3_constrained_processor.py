"""Unit tests for exact-pitch prefix-lookahead constraints in V3ConstrainedProcessor."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

_FRET_T5_SRC = (
    Path(__file__).resolve().parents[2]
    / "scratch"
    / "tart-trial"
    / "upstream"
    / "t5_fretting_transformer"
    / "src"
)

if _FRET_T5_SRC.is_dir() and str(_FRET_T5_SRC) not in sys.path:
    sys.path.insert(0, str(_FRET_T5_SRC))

if not (_FRET_T5_SRC / "fret_t5" / "constrained_generation.py").is_file():
    pytest.skip(
        "Local scratch/tart-trial upstream checkout not present",
        allow_module_level=True,
    )

from fret_t5.constrained_generation import V3ConstrainedProcessor  # noqa: E402

from src.training.audiofret_generated_history import align_or_mask_unplayable  # noqa: E402

STANDARD_OPEN = (64, 59, 55, 50, 45, 40)
EB_OPEN = (63, 58, 54, 49, 44, 39)


class _StubTokenizer:
    """Minimal MidiTabTokenizerV3 stand-in with full 6x25 TAB vocabulary."""

    def __init__(self) -> None:
        tokens = ["<pad>", "<eos>", "<sos>"]
        tokens += [f"TAB<{s},{f}>" for s in range(1, 7) for f in range(25)]
        tokens += [f"TIME_SHIFT<{d}>" for d in range(0, 5001, 100)]
        self.shared_token_to_id = {tok: idx for idx, tok in enumerate(tokens)}
        self.shared_id_to_token = {
            idx: tok for tok, idx in self.shared_token_to_id.items()
        }

    def get_tab_token_ids(self) -> list[int]:
        return [
            idx
            for tok, idx in self.shared_token_to_id.items()
            if tok.startswith("TAB<")
        ]

    def get_time_shift_token_ids(self) -> list[int]:
        return [
            idx
            for tok, idx in self.shared_token_to_id.items()
            if tok.startswith("TIME_SHIFT<")
        ]

    def shared_to_decoder_tokens(self, ids: list[int]) -> list[str]:
        return [self.shared_id_to_token[i] for i in ids]


def _greedy_decode(
    processor: V3ConstrainedProcessor,
    tokenizer: _StubTokenizer,
    n_notes: int,
    *,
    hostile_boost: dict[str, float] | None = None,
) -> list[str]:
    """Decode deterministically under processor constraints."""
    ids = tokenizer.shared_token_to_id
    prefix = [ids["<sos>"]]
    vocab = len(ids)
    for _ in range(2 * n_notes + 1):
        scores = torch.zeros((1, vocab), dtype=torch.float32)
        for tok, val in (hostile_boost or {}).items():
            scores[0, ids[tok]] = val
        masked = processor(torch.tensor([prefix], dtype=torch.long), scores)
        next_id = int(torch.argmax(masked[0]).item())
        prefix.append(next_id)
    return [tokenizer.shared_id_to_token[i] for i in prefix[1:]]


class TestV3ConstrainedProcessor:
    """Verify exact-pitch, chord-boundary, and prefix-lookahead guarantees."""

    def test_forces_zero_time_shift_mid_chord_and_prevents_duplicate_pitch(
        self,
    ) -> None:
        tok = _StubTokenizer()
        ids = tok.shared_token_to_id
        proc = V3ConstrainedProcessor(
            tok,
            target_pitches=[60, 64],
            chord_pitch_groups=[{60, 64}, {60, 64}],
            open_string_pitches=STANDARD_OPEN,
        )
        prefix = [ids["<sos>"], ids["TAB<3,5>"]]
        state = proc._track_chord_state(torch.tensor([prefix]))[0]
        allowed_shift = proc._get_allowed_tokens(prefix[-1], state)
        assert allowed_shift == [ids["TIME_SHIFT<0>"]]

        prefix.append(ids["TIME_SHIFT<0>"])
        state2 = proc._track_chord_state(torch.tensor([prefix]))[0]
        allowed_tabs = proc._get_allowed_tokens(prefix[-1], state2)
        assert ids["TAB<3,5>"] not in allowed_tabs
        assert all(proc.tab_token_pitch[t] == 64 for t in allowed_tabs)

    def test_preserves_unison_duplicate_pitch_multiset(self) -> None:
        tok = _StubTokenizer()
        proc = V3ConstrainedProcessor(
            tok,
            target_pitches=[64, 64],
            chord_pitch_groups=[[64, 64], [64, 64]],
            open_string_pitches=STANDARD_OPEN,
            chord_group_spans=[(0, 2), (0, 2)],
        )
        decoded = _greedy_decode(
            proc, tok, 2, hostile_boost={"TAB<1,0>": 10.0, "TIME_SHIFT<100>": 50.0}
        )
        assert decoded[0] == "TAB<1,0>"
        assert decoded[1] == "TIME_SHIFT<0>"
        assert decoded[2].startswith("TAB<")
        s2, f2 = map(int, decoded[2][4:-1].split(","))
        assert s2 != 1
        assert STANDARD_OPEN[s2 - 1] + f2 == 64
        assert decoded[3] != "TIME_SHIFT<0>"
        assert decoded[4] == "<eos>"

    def test_prefix_lookahead_prevents_string_dead_end(self) -> None:
        tok = _StubTokenizer()
        ids = tok.shared_token_to_id
        proc = V3ConstrainedProcessor(
            tok,
            target_pitches=[64, 88],
            chord_pitch_groups=[[64, 88], [64, 88]],
            open_string_pitches=STANDARD_OPEN,
            chord_group_spans=[(0, 2), (0, 2)],
            max_fret_span=24,
        )
        allowed = proc._get_allowed_tokens(ids["<sos>"])
        assert ids["TAB<1,0>"] not in allowed

        proc_eb = V3ConstrainedProcessor(
            tok,
            target_pitches=[44, 39],
            chord_pitch_groups=[[44, 39], [44, 39]],
            open_string_pitches=EB_OPEN,
            chord_group_spans=[(0, 2), (0, 2)],
        )
        allowed_eb = proc_eb._get_allowed_tokens(ids["<sos>"])
        assert ids["TAB<6,5>"] not in allowed_eb
        assert ids["TAB<5,0>"] in allowed_eb

    def test_wide_chord_relaxes_span_before_sacrificing_pitch(self) -> None:
        tok = _StubTokenizer()
        proc = V3ConstrainedProcessor(
            tok,
            target_pitches=[41, 77],
            chord_pitch_groups=[[41, 77], [41, 77]],
            open_string_pitches=STANDARD_OPEN,
            chord_group_spans=[(0, 2), (0, 2)],
            max_fret_span=5,
        )
        decoded = _greedy_decode(proc, tok, 2, hostile_boost={"TAB<6,1>": 20.0})
        s1, f1 = map(int, decoded[0][4:-1].split(","))
        s2, f2 = map(int, decoded[2][4:-1].split(","))
        assert s1 != s2
        assert {STANDARD_OPEN[s1 - 1] + f1, STANDARD_OPEN[s2 - 1] + f2} == {41, 77}
        assert not proc.pitch_fallback_events

    def test_out_of_range_pitch_uses_nearest_playable_and_logs_event(self) -> None:
        tok = _StubTokenizer()
        ids = tok.shared_token_to_id
        proc = V3ConstrainedProcessor(
            tok,
            target_pitches=[38],
            open_string_pitches=STANDARD_OPEN,
        )
        allowed = proc._get_allowed_tokens(ids["<sos>"])
        assert allowed == [ids["TAB<6,0>"]]
        assert len(proc.pitch_fallback_events) == 1
        assert proc.pitch_fallback_events[0]["reason"] == "out_of_range"

    def test_consecutive_identical_single_notes_do_not_merge_into_chord(self) -> None:
        tok = _StubTokenizer()
        ids = tok.shared_token_to_id
        proc = V3ConstrainedProcessor(
            tok,
            target_pitches=[60, 60],
            chord_pitch_groups=[{60}, {60}],
            open_string_pitches=STANDARD_OPEN,
        )
        assert proc.group_span_by_note[0] == (0, 1)
        assert proc.group_span_by_note[1] == (1, 2)
        prefix = [ids["<sos>"], ids["TAB<3,5>"]]
        state = proc._track_chord_state(torch.tensor([prefix]))[0]
        allowed = proc._get_allowed_tokens(prefix[-1], state)
        assert ids["TIME_SHIFT<0>"] not in allowed

    def test_hostile_logits_cannot_corrupt_playable_chord_pitches(self) -> None:
        tok = _StubTokenizer()
        pitches = [52, 57, 60]
        proc = V3ConstrainedProcessor(
            tok,
            target_pitches=pitches,
            chord_pitch_groups=[pitches] * 3,
            open_string_pitches=(64, 59, 55, 50, 45, 38),
            chord_group_spans=[(0, 3)] * 3,
        )
        decoded = _greedy_decode(
            proc,
            tok,
            3,
            hostile_boost={"TAB<1,20>": 1e5, "TAB<6,12>": 1e5, "TIME_SHIFT<100>": 1e5},
        )
        emitted_pitches = []
        strings = set()
        for tok_str in (decoded[0], decoded[2], decoded[4]):
            s, f = map(int, tok_str[4:-1].split(","))
            strings.add(s)
            emitted_pitches.append((64, 59, 55, 50, 45, 38)[s - 1] + f)
        assert len(strings) == 3
        assert sorted(emitted_pitches) == sorted(pitches)
        assert decoded[1] == "TIME_SHIFT<0>"
        assert decoded[3] == "TIME_SHIFT<0>"
        assert decoded[5] != "TIME_SHIFT<0>"
        assert decoded[6] == "<eos>"

    def test_impossible_drop_d_chord_cannot_hide_a_playable_decoder_error(self) -> None:
        tok = _StubTokenizer()
        ids = tok.shared_token_to_id
        opened = (64, 59, 55, 50, 45, 38)
        pitches = [38, 45, 50, 52, 64]
        notes = [
            dict(start=0.0 if i < 4 else 0.5, pitch=p) for i, p in enumerate(pitches)
        ]
        proc = V3ConstrainedProcessor(
            tok,
            target_pitches=pitches,
            chord_pitch_groups=[pitches[:4]] * 4 + [pitches[4:]],
            open_string_pitches=opened,
            chord_group_spans=[(0, 4)] * 4 + [(4, 5)],
        )
        generated = [ids[token] for token in _greedy_decode(proc, tok, len(notes))]
        aligned, strict = align_or_mask_unplayable(
            notes, generated, tok, opened, proc.pitch_fallback_events
        )
        assert not strict
        assert aligned[:-1:2].count(ids["<pad>"]) == 1
        generated[8] = ids["TAB<1,1>"]
        with pytest.raises(ValueError, match="one-to-one pitch assignment"):
            align_or_mask_unplayable(
                notes, generated, tok, opened, proc.pitch_fallback_events
            )
        with pytest.raises(ValueError, match="fallback in a playable chord"):
            align_or_mask_unplayable(
                notes,
                generated,
                tok,
                opened,
                [
                    dict(
                        note_idx=4,
                        reason="all_matching_strings_used_reused_exact_pitch",
                    )
                ],
            )
