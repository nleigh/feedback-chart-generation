"""Generated training history must be bound, masked and batch-aligned."""

from __future__ import annotations

import pytest

from src.training.audiofret_generated_history import (
    align_generated_tabs,
    attach_generated_history,
    collate_generated_history,
)


class Tokenizer:
    """Expose a tiny token mapping for hand-computable chord cases."""

    def shared_to_decoder_tokens(self, ids: list[int]) -> list[str]:
        """Decode only the generated fingering IDs used by these fixtures."""
        return [{10: "TAB<1,0>", 11: "TAB<2,0>", 12: "TAB<2,5>"}[i] for i in ids]


class TestGeneratedHistory:
    """Verify stale-context rejection and mixed-length training batches."""

    def test_reordered_chord_uses_pitch_not_reference_fingering(self) -> None:
        notes = [
            {"start": 1.0, "pitch": 59, "string": 6, "fret": 19},
            {"start": 1.0, "pitch": 64, "string": None, "fret": None},
        ]
        assert align_generated_tabs(
            notes, [10, 20, 11, 21, 1], Tokenizer(), (64, 59)
        ) == [11, 20, 10, 21, 1]

    def test_unison_preserves_two_generated_assignments(self) -> None:
        notes = [{"start": 1.0, "pitch": 64}, {"start": 1.0, "pitch": 64}]
        assert align_generated_tabs(
            notes, [10, 20, 12, 21, 1], Tokenizer(), (64, 59)
        ) == [10, 20, 12, 21, 1]

    @pytest.mark.parametrize(
        "notes,generated",
        [
            (
                [{"start": 1.0, "pitch": 59}, {"start": 2.0, "pitch": 64}],
                [10, 20, 11, 21, 1],
            ),
            ([{"start": 1.0, "pitch": 59}], [10, 20, 1]),
            (
                [{"start": 1.0, "pitch": 64}, {"start": 1.0, "pitch": 64}],
                [10, 20, 10, 21, 1],
            ),
            ([{"start": 1.0, "pitch": 64}], [10, 20]),
        ],
    )
    def test_never_invents_fingering_or_borrows_other_onsets(
        self, notes: list, generated: list
    ) -> None:
        with pytest.raises(ValueError):
            align_generated_tabs(notes, generated, Tokenizer(), (64, 59))

    def test_generated_tokens_never_become_loss_targets(self) -> None:
        item = {"input_ids": [10, 11], "labels": [5, 6, -100, -100, 1]}
        frozen = dict(item, generated=[9, 9, 12, 13, 1])
        result = attach_generated_history(item, frozen, [20, 21], start_id=2, pad_id=0)
        assert result["labels"] == item["labels"] == [5, 6, -100, -100, 1]
        assert result["decoder_input_ids"] == [2, 5, 6, 12, 21]
        assert "decoder_input_ids" not in item
        shorter = {"labels": [5, 6, 1], "decoder_input_ids": [2, 5, 6]}
        assert collate_generated_history([result, shorter], pad_id=0).tolist() == [
            [2, 5, 6, 12, 21],
            [2, 5, 6, 0, 0],
        ]

    @pytest.mark.parametrize("key", ["input_ids", "labels"])
    def test_stale_context_rejected(self, key: str) -> None:
        item = {"input_ids": [10, 11], "labels": [5, 6, 1]}
        frozen = dict(item, generated=[5, 6, 1])
        frozen[key] = [99, *frozen[key][1:]]
        with pytest.raises(ValueError, match="exact"):
            attach_generated_history(item, frozen, [20], start_id=2, pad_id=0)

    def test_history_length_rejected(self) -> None:
        with pytest.raises(ValueError, match="align"):
            collate_generated_history(
                [{"labels": [5, 6, 1], "decoder_input_ids": [2, 5]}], pad_id=0
            )
