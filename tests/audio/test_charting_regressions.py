from __future__ import annotations

import numpy as np
import pytest
from src.audio.beat_meter_tracker import track_beats_and_meter, repair_beat_times
from src.training.corpus_schema import validate_source_groups


@pytest.mark.parametrize("bpm,floor", [(70, 70), (58, 58), (185, 70)])
def test_pulse_translation(bpm: int, floor: int) -> None:
    for phase in range(24):
        times = [phase * 0.031 + 60 * i / bpm for i in range(17)]
        assert repair_beat_times(times, min_bpm=floor) == pytest.approx(
            times, abs=0.000051
        )


@pytest.mark.parametrize("bpm", [48, 65, 200])
def test_confirmed_grid_survives(bpm: int) -> None:
    times = [60 * i / bpm for i in range(17)]
    beats, meta = track_beats_and_meter(
        np.zeros(1), 22050, raw_beat_times=times, lock_pulse=True, duration=30
    )
    assert [b["time"] for b in beats] == pytest.approx(times, abs=0.000051)
    assert meta["pulse_origin"] == ["confirmed"] * 17
    with pytest.raises(ValueError, match="Locked pulse"):
        track_beats_and_meter(
            np.zeros(1), 22050, raw_beat_times=times[::-1], lock_pulse=True
        )


def test_source_isolation() -> None:
    with pytest.raises(ValueError, match="partitions"):
        validate_source_groups(
            [
                dict(split="train", source_family="Take 1"),
                dict(split="val", source_family=" take 1 "),
            ]
        )
    for key, value in (
        ("dataset", "IDMT-SMT-Chords"),
        ("dataset_id", "7544213"),
        ("evaluation_only", True),
    ):
        with pytest.raises(ValueError, match="evaluation only"):
            validate_source_groups([{"split": "train", key: value}])
        validate_source_groups([{"split": "test", key: value}])
