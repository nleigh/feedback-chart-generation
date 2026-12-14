"""Final segments have distinct evidence even when seed metadata is inherited."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from src.ml.crnn_postprocessor import FRAME_DURATION as DT
from src.ml.exclusive_decoder import decode_exclusive
from src.ml.onset_segmentation import split_at_onsets
from src.ml.segment_evidence import describe_segments


class TestSegmentEvidence:
    """Evidence is frame-bound and separate from inherited confidence."""

    def describe(self, notes, frets, onsets):
        return describe_segments(
            notes,
            frets,
            onsets,
            inherited_confidence_semantics="exclusive_attack_probability",
        )

    def test_split_child_uses_own_frames_without_mutating_metadata(self):
        frets = np.zeros((9, 6, 20))
        frets[:, 0, 3] = [0.6, 0.7, 0.8, 0.9, 0.95, 0.8, 0.7, 0.6, 0.55]
        onsets = np.zeros((9, 6))
        onsets[4, 0] = 0.99
        notes = split_at_onsets(
            decode_exclusive(frets, 0.5), onsets, threshold=0.9, min_segment_frames=3
        )
        original = copy.deepcopy(notes)
        rows = self.describe(notes, frets, onsets)
        assert len(rows) == 2
        assert rows[1]["inherited_confidence"]["value"] == 0.6
        assert rows[1]["final_attack_fret_probability"] == 0.95
        assert rows[1]["frame_range"]["start"] == 4
        assert rows[1]["frame_range"]["end_exclusive"] == 9
        assert rows[1]["segment_fret_probability"]["mean"] == pytest.approx(0.72)
        assert rows[1]["onset_evidence"]["peak_probability"] == 0.99
        assert notes == original

    def test_recording_edges_clip_onset_window_only(self):
        frets = np.zeros((2, 6, 20))
        onsets = np.array([[0.2] * 6, [0.8] * 6])
        notes = [
            {
                "time": round(DT, 4),
                "sus": round(2 * DT, 4) - round(DT, 4),
                "string": 0,
                "fret": 0,
            }
        ]
        row = self.describe(notes, frets, onsets)[0]
        assert row["frame_range"]["end_exclusive"] == 2
        assert row["onset_evidence"]["window_start"] == 0
        assert row["onset_evidence"]["window_end_exclusive"] == 2
        assert row["inherited_confidence"]["value"] is None

    @pytest.mark.parametrize(
        "note",
        [
            {"time": 0, "sus": 0, "string": 0, "fret": 0},
            {"time": 0, "sus": 1, "string": 0, "fret": 0},
            {"time": 2 * DT, "sus": 0.00001, "string": 0, "fret": 0},
            {"time": 0, "sus": DT, "string": 0, "fret": 20},
        ],
    )
    def test_rejects_out_of_scope_notes(self, note):
        with pytest.raises(ValueError, match="bounds"):
            self.describe([note], np.zeros((2, 6, 20)), np.zeros((2, 6)))

    def test_rejects_misaligned_heads(self):
        with pytest.raises(ValueError, match="aligned"):
            self.describe([], np.zeros((2, 6, 20)), np.zeros((3, 6)))

    @pytest.mark.parametrize("value", [np.nan, np.inf, -0.1, 1.1])
    def test_rejects_invalid_probabilities(self, value):
        with pytest.raises(ValueError, match="aligned"):
            self.describe([], np.full((2, 6, 20), value), np.zeros((2, 6)))

    def test_subframe_note_samples_one_frame(self):
        row = self.describe(
            [{"time": 0, "sus": 0.001, "string": 0, "fret": 0}],
            np.zeros((2, 6, 20)),
            np.zeros((2, 6)),
        )[0]
        assert row["segment_fret_probability"]["sample_count"] == 1
