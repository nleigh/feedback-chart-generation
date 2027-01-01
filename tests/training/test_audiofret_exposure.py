"""Paired views must have identical targets and balanced source exposure."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from scripts.finetune_tart_audiofret import CachedAudioFretDataset, _build_note_tokens
from src.training.trainers.audiofret import audiofret_labels
from src.training.audiofret_exposure import (
    balance_training_chunks,
    exposure_summary,
    fixed_target_window,
    require_unmatched_training_windows,
    validate_detector_context_cache,
)
from tests.training.test_audiofret_context import Tokenizer, make_song


def test_audiofret_string_conventions() -> None:
    """Match versioned low-to-high strings to legacy one-based targets."""
    note = dict(start=0.0, duration=0.1, pitch=54, string=0, fret=12)
    effective = [42, 47, 52, 57, 61, 66]
    modern = dict(version=1, lead_notes=[note], effective_open_midi=effective, capo=2)
    legacy = dict(
        lead_notes=[dict(note, string=6)],
        capo=2,
        tuning_high_to_low=[64, 59, 55, 50, 45, 40],
    )
    targets, tuning, opens = audiofret_labels(modern)
    assert (targets, tuning, opens) == audiofret_labels(legacy)
    assert note["string"] == 0
    assert _build_note_tokens(targets)[1] == ["TAB<6,12>", "TIME_SHIFT<100>"]
    with pytest.raises(ValueError, match="string or fret"):
        audiofret_labels(dict(legacy, lead_notes=[note]))
    with pytest.raises(ValueError, match="pitch disagrees"):
        audiofret_labels(dict(modern, lead_notes=[dict(note, string=1)]))
    with pytest.raises(ValueError, match="tuning and capo"):
        audiofret_labels(dict(modern, tuning_high_to_low=effective))


@pytest.mark.parametrize(
    "string,fret", [(0, 0), (7, 0), (1, -1), (1, 25), (True, 0), (2, 1.5)]
)
def test_no_clipping_audiofret_supervision(string: int, fret: float) -> None:
    """Reject impossible supervised positions instead of changing the label."""
    with pytest.raises(ValueError, match="string or fret"):
        _build_note_tokens(
            [dict(start=0.0, duration=0.1, pitch=52, string=string, fret=fret)]
        )


class TestDetectorCacheAdmission:
    """Exercise stale policy, dropped context and matched-only selections."""

    def test_requires_full_detector_context_and_sixty_ms(self) -> None:
        songs = [
            dict(make_song(), song_id=split, split=split, muscriptor_generated_events=5)
            for split in ("train", "val")
        ]
        validate_detector_context_cache(songs, analysis_min_duration=0.06)
        with pytest.raises(ValueError, match="0.06 s"):
            validate_detector_context_cache(songs, analysis_min_duration=0.03)
        songs[0]["ext_notes"] = songs[0]["gt_notes"]
        with pytest.raises(ValueError, match="context dropped"):
            validate_detector_context_cache(songs, analysis_min_duration=0.06)
        songs[0]["muscriptor_generated_events"] = 4
        with pytest.raises(ValueError, match="unmatched detector notes"):
            validate_detector_context_cache(songs, analysis_min_duration=0.06)

    def test_checks_the_selected_training_windows(self) -> None:
        chunk = dict(source="ext", song=make_song(), start=0, end=5)
        require_unmatched_training_windows([chunk])
        with pytest.raises(ValueError, match="Selected training windows"):
            require_unmatched_training_windows([dict(chunk, start=2)])


class TestBalancedExposure:
    """Verify the causal comparison survives sampling and augmentation."""

    def test_paired_views_share_exact_targets_and_mels(self) -> None:
        song = make_song()
        song["song_id"] = "one"
        views = [
            CachedAudioFretDataset(
                [song],
                Tokenizer(),
                augment=False,
                require_targets=True,
                supervised_notes_per_chunk=2,
                matched_only=matched,
            )
            for matched in (False, True)
        ]
        for view in views:
            view.chunks = balance_training_chunks(view.chunks, 3, 42)
            counts = exposure_summary(view.chunks)
            assert {v["known_notes"] for v in counts.values()} == {2}
            assert {v["target_free"] for v in counts.values()} == {0}
        for full, matched in zip(views[0], views[1]):
            expected = [n for n in full["notes"] if n["string"] is not None]
            actual = [
                {k: v for k, v in n.items() if k != "context_duration_token"}
                for n in matched["notes"]
            ]
            assert expected == actual
            assert [t for t in full["labels"] if t != -100] == matched["labels"]
            known = [i for i, n in enumerate(full["notes"]) if n["string"] is not None]
            assert np.array_equal(full["mels"][known], matched["mels"])
        assert len(song["noisy_notes"]) == 5

    def test_empty_training_windows_excluded_but_validation_kept(self) -> None:
        song = make_song()
        for note in song["noisy_notes"]:
            note.update(string=None, fret=None)
        options = dict(augment=False, sources=("noisy",))
        assert len(CachedAudioFretDataset([song], Tokenizer(), **options)) == 1
        assert (
            len(
                CachedAudioFretDataset(
                    [song], Tokenizer(), require_targets=True, **options
                )
            )
            == 0
        )

    def test_augmentation_preserves_fixed_budget(self) -> None:
        ds = CachedAudioFretDataset(
            [make_song()],
            Tokenizer(),
            augment=True,
            sources=("ext",),
            require_targets=True,
            supervised_notes_per_chunk=2,
        )
        for _ in range(50):
            assert ds[0]["supervised_notes"] == 2

    def test_random_crop_cannot_remove_only_target(self) -> None:
        song = make_song()
        song["noisy_notes"] = [
            dict(
                song["noisy_notes"][0],
                start=i * 0.1,
                string=1 if i == 0 else None,
                fret=0 if i == 0 else None,
            )
            for i in range(30)
        ]
        song["mels_noisy"] = np.zeros((30, 4, 3), dtype=np.float16)
        ds = CachedAudioFretDataset(
            [song], Tokenizer(), sources=("noisy",), require_targets=True
        )
        for _ in range(50):
            assert ds[0]["supervised_notes"] == 1

    def test_source_shortfalls_and_bad_budgets_fail(self) -> None:
        song = make_song()
        song["song_id"] = "one"
        ds = CachedAudioFretDataset([song], Tokenizer(), augment=False)
        for total in (0, 2, 4, 6):
            with pytest.raises(ValueError):
                balance_training_chunks(ds.chunks, total, 42)

    def test_does_not_split_chord_at_target_boundary(self) -> None:
        notes = copy.deepcopy(make_song()["gt_notes"])
        notes[2]["start"] = notes[1]["start"]
        assert fixed_target_window(notes, 0, len(notes), 2) is None

    def test_matched_view_preserves_known_chord_duration_targets(self) -> None:
        song = make_song()
        song["noisy_notes"][1]["start"] = 0.0
        views = [
            CachedAudioFretDataset(
                [song],
                Tokenizer(),
                augment=False,
                sources=("noisy",),
                supervised_notes_per_chunk=2,
                matched_only=m,
            )[0]
            for m in (False, True)
        ]
        full = _build_note_tokens(views[0]["notes"])[1]
        matched = _build_note_tokens(views[1]["notes"])[1]
        assert full[:2] == matched[:2] == ["TAB<1,0>", "TIME_SHIFT<0>"]
