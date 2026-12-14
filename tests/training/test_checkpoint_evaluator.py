"""Check full-sequence, one-to-one scoring across all metric families."""

from __future__ import annotations

import pytest

from src.training.checkpoint_evaluator import score_complete_sequence
from src.training.corpus_schema import CorpusNote


def test_unmatched_and_bends() -> None:
    """Count false attacks, missed attacks and wrong bends at the song tail."""
    first = CorpusNote(start=0.5, duration=0.3, pitch=60, string=4, fret=1)
    last = CorpusNote(
        start=8.5,
        duration=0.4,
        pitch=66,
        string=5,
        fret=2,
        bend_points=[
            {"t": 8.5, "v": 0},
            {"t": 8.7, "v": 1},
            {"t": 8.9, "v": 0},
        ],
    )
    wrong = last.model_copy(
        update={
            "duration": 0.1,
            "bend_points": [
                {"t": 8.5, "v": 0},
                {"t": 8.6, "v": 2},
            ],
        }
    )
    extra = first.model_copy(update={"start": 14.0})
    scores = score_complete_sequence([first, wrong, extra], [first, last])
    assert scores["onset_f1_50ms"]["f1"] == pytest.approx(0.8)
    assert scores["string_fret_f1_50ms"]["tp"] == 2
    assert scores["sustain_f1"]["tp"] == 1
    assert scores["bend_f1"]["tp"] == 0
