"""Evidence for explicit string/fret event alignment and accounting."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from src.models.chart import CanonicalNote
from src.training.note_attack_targets import create_note_attack_targets


class TestNoteAttackTargets:
    """Check annotation identity independently of sustained occupancy."""

    def test_repeats_legato_unisons_and_collisions(self) -> None:
        notes = [
            {"t": 0, "d": 1, "string": 0, "fret": 5},
            {"t": 0.25, "d": 0.5, "string": 0, "fret": 5},
            {"t": 0.5, "string": 0, "fret": 7, "techniques": ["hammer_on"]},
            {"t": 0.51, "string": 0, "fret": 9},
            {"t": 0.52, "string": 0, "fret": 9},
            {"t": 0.5, "string": 1, "fret": 2},
        ]
        original = deepcopy(notes)
        stats = {}
        targets = create_note_attack_targets(notes, 8, 0.125, report=stats)
        assert targets.dtype == np.int8
        assert np.argwhere(targets).tolist() == [
            [0, 0, 5],
            [2, 0, 5],
            [4, 0, 7],
            [4, 0, 9],
            [4, 1, 2],
        ]
        assert stats["admitted_events"] == 6
        assert stats["positive_cells"] == 5
        assert stats["duplicate_cell_events"] == 1
        assert stats["different_fret_collision_groups"] == 1
        assert stats["collision_groups"] == [
            {
                "frame": 4,
                "string": 0,
                "events": [
                    {"input_index": 2, "fret": 7},
                    {"input_index": 3, "fret": 9},
                    {"input_index": 4, "fret": 9},
                ],
            }
        ]
        assert [row["input_index"] for row in stats["events"]] == list(range(6))
        assert stats["events"][2]["note"]["techniques"] == ["hammer_on"]
        assert stats["events"][4]["duplicate_cell"] is True
        assert notes == original
        assert np.array_equal(
            targets, create_note_attack_targets(list(reversed(notes)), 8, 0.125)
        )

    def test_global_window_alignment_never_broadcasts_occupancy(self) -> None:
        notes = [
            {"t": 0, "d": 1, "string": 0, "fret": 5},
            {"t": 0.49, "d": 0.25, "string": 0, "fret": 7},
        ]
        full = create_note_attack_targets(notes, 8, 0.125)
        assert np.argwhere(full[4:]).tolist() == [[0, 0, 7]]
        assert not full[4:, 0, 5].any()
        assert not full[5:].any()

    def test_boundaries_aliases_and_exclusion_receipts(self) -> None:
        notes = [
            {"t": t, "d": 0.5, "string": 0, "fret": 0}
            for t in [-0.1, 0, 0.0625, 0.999, 1]
        ]
        notes += [
            {"time_seconds": "0.1", "s": "2", "f": "19"},
            {"t": 0, "string": 0, "fret": 20},
            CanonicalNote(t=0.25, string=5, fret=3),
        ]
        stats = {}
        target = create_note_attack_targets(notes, 8, 0.125, report=stats)
        assert np.argwhere(target).tolist() == [
            [0, 0, 0],
            [1, 0, 0],
            [1, 2, 19],
            [2, 5, 3],
            [7, 0, 0],
        ]
        assert stats["input_events"] == 8
        assert stats["admitted_events"] == 5
        assert stats["excluded_events"] == 3
        assert stats["tail_clamped_events"] == 1
        assert stats["exclusions"] == {
            "invalid_note": 0,
            "unsupported_fret": 1,
            "outside_recording": 2,
        }
        assert stats["events"][0]["note"]["t"] == -0.1
        assert stats["events"][3]["frame"] == 7
        assert stats["events"][3]["tail_clamped"] is True

    @pytest.mark.parametrize(
        "raw",
        [
            None,
            [],
            "bad",
            {},
            {"t": True, "string": 0, "fret": 0},
            {"t": float("nan"), "string": 0, "fret": 0},
            {"t": float("inf"), "string": 0, "fret": 0},
            {"t": 0, "d": -1, "string": 0, "fret": 0},
            {"t": 0, "string": 6, "fret": 0},
            {"t": 0, "string": 0.5, "fret": 0},
            {"t": 0, "string": 0, "fret": -1},
            {"t": 0, "time": 1, "string": 0, "fret": 0},
        ],
    )
    def test_malformed_events_reconciled(self, raw) -> None:
        stats = {}
        target = create_note_attack_targets([raw], 5, 0.1, report=stats)
        assert not target.any()
        assert stats["input_events"] == stats["excluded_events"] == 1
        assert stats["exclusions"]["invalid_note"] == 1
        assert stats["events"] == [
            {"input_index": 0, "status": "excluded", "reason": "invalid_note"}
        ]

    @pytest.mark.parametrize(
        "frames,hop",
        [
            (0, 0.1),
            (True, 0.1),
            (1.5, 0.1),
            (5, True),
            (5, 0),
            (5, float("inf")),
            (5, float("nan")),
            (5, 1e308),
        ],
    )
    def test_invalid_grid(self, frames, hop) -> None:
        with pytest.raises(ValueError):
            create_note_attack_targets([], frames, hop)

    def test_empty_annotation_and_invalid_container(self) -> None:
        stats = {"stale": True}
        assert not create_note_attack_targets([], 8, 0.125, report=stats).any()
        assert stats["input_events"] == stats["positive_cells"] == 0
        assert stats["events"] == []
        assert "stale" not in stats
        with pytest.raises(ValueError, match="list"):
            create_note_attack_targets({}, 8, 0.125)
