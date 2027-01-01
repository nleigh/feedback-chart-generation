"""Check padding and clipped labels against synthetic recording boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.training.stem_window_dataset import LazyGuitarStemChunkDataset


@pytest.mark.parametrize("shift", [-0.003, 0.0, 0.003])
def test_independent_targets_across_both_sides_of_seams(shift: float) -> None:
    from src.training.trainers.stage1 import (
        BEGIN_NOTE,
        build_stage1_segment_targets,
    )

    attacks = np.array([0.91, 1.019, 1.092, 1.941, 2.024, 2.083])
    ends = np.array([0.981, 1.074, 1.155, 2.018, 2.076, 2.159])
    notes = [
        dict(start=float(t), duration=float(end - t), string_0idx=1, pitch=60)
        for t, end in zip(attacks, ends, strict=True)
    ]

    def render(start: float, length: float) -> dict[str, np.ndarray]:
        kwargs = dict(segment_seconds=length, timing_shift_sec=shift)
        velocities = [90.0] * len(notes)
        return build_stage1_segment_targets(notes, velocities, [], start, **kwargs)

    full = render(0, 3)
    pitch = 60 - BEGIN_NOTE
    for start in (0, 1, 2):
        chunk = render(start, 1)
        grid = np.arange(101) / 100 + start
        for key, times in (("reg_onset_roll", attacks), ("reg_offset_roll", ends)):
            distances = np.abs(grid[:, None] - (times + shift))
            expected = np.maximum(0, 1 - distances.min(axis=1) / 0.05)
            actual = chunk[key][:, pitch]
            np.testing.assert_allclose(actual, expected, atol=1e-6)
            np.testing.assert_allclose(
                actual, full[key][100 * start : 100 * start + 101, pitch], atol=1e-6
            )


@pytest.mark.parametrize("preload", [True, False])
def test_stage1_masks_missing_audio(tmp_path: Path, preload: bool) -> None:
    from src.training.trainers.stage1 import GuitarCorpusStage1Dataset

    audio = tmp_path / "guitar.wav"
    sf.write(audio, np.zeros(8000), 16000)
    notes = tmp_path / "notes.json"
    notes.write_text(
        json.dumps(
            dict(
                lead_notes=[],
                rhythm_only_notes=[dict(start=0.1, duration=0.1, pitch=60)],
            )
        )
    )
    row = dict(song_id="fixture", guitar_16k=str(audio), annotations=str(notes))
    sample = GuitarCorpusStage1Dataset(
        [row], window_sec=1, augment=False, preload_audio=preload
    )[0]
    mask = sample["mask_roll"]
    assert mask[15, 39] == 0 and mask[15, 40] == 1
    assert mask[50:].count_nonzero() == 0


def test_truncated_notes_do_not_become_attacks(tmp_path: Path) -> None:
    audio = tmp_path / "window.wav"
    sf.write(audio, np.zeros(24000), 16000)
    dataset = LazyGuitarStemChunkDataset([], window_sec=1)
    lead = [
        dict(start=0.4, duration=0.4, pitch=60),
        dict(start=0.9, duration=0.2, pitch=61),
    ]
    rhythm = [dict(start=0.6, duration=0.6, pitch=61)]
    dataset.songs = [(audio, 1.5, lead, rhythm)]
    dataset.windows = [(0, 8000)]
    sample = dataset[0]
    mask = sample["mask_roll"]
    assert mask[0, 39] == 0 and mask[35, 39] == 1
    assert mask[20, 40] == 0 and mask[45, 40] == 1 and mask[65, 40] == 0
    assert sample["lead_notes"][1]["start"] == pytest.approx(0.4)
