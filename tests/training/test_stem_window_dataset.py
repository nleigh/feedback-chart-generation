"""Exercise the lazy stem-window dataset without loading whole stems."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.training.corpus_schema import (
    CorpusAnnotations,
    CorpusNote,
    CorpusSongRecord,
    sha256,
)
from src.training.stem_window_dataset import (
    LazyGuitarStemChunkDataset,
    load_song_labels,
    read_mono_window,
)

_OPEN_MIDI = [40, 45, 50, 55, 59, 64]
_DURATION_SEC = 2.0


def _write_take(
    root: Path,
    *,
    lead: CorpusNote,
    rhythm: CorpusNote,
) -> CorpusSongRecord:
    """Write one synthetic take and return its versioned corpus record."""
    song = root / "unit-song"
    song.mkdir()
    for rate, name in ((16000, "guitar_16k.wav"), (22050, "guitar_22k.wav")):
        t = np.arange(int(rate * _DURATION_SEC)) / rate
        tone = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        sf.write(song / name, tone, rate, subtype="FLOAT")
    annotations = CorpusAnnotations(
        song_id="unit-song",
        duration_sec=_DURATION_SEC,
        effective_open_midi=_OPEN_MIDI,
        lead_notes=[lead],
        rhythm_only_notes=[rhythm],
        lag_audit={"best_lag_ms": 0.0, "z_score": 3.5},
    )
    (song / "annotations.json").write_text(
        annotations.model_dump_json(), encoding="utf-8"
    )
    return CorpusSongRecord(
        song_id="unit-song",
        artist="Unit Artist",
        artist_key="unitartist",
        title="Unit Take",
        split="train",
        guitar_16k=song / "guitar_16k.wav",
        guitar_22k=song / "guitar_22k.wav",
        annotations=song / "annotations.json",
        audio_sha256=sha256(song / "guitar_22k.wav"),
        source_sha256=sha256(song / "guitar_22k.wav"),
        annotation_sha256=sha256(song / "annotations.json"),
        guitar_16k_sha256=sha256(song / "guitar_16k.wav"),
        lag_audit={"best_lag_ms": 0.0, "z_score": 3.5},
    )


@pytest.fixture
def lead_note() -> CorpusNote:
    """A sustained lead note with two bend anchors inside its span."""
    return CorpusNote(
        start=0.25,
        duration=0.5,
        pitch=_OPEN_MIDI[5] + 4,
        string=5,
        fret=4,
        bend_points=[{"t": 0.4, "p": 69.0}, {"t": 0.6, "p": 70.0}],
    )


@pytest.fixture
def rhythm_note() -> CorpusNote:
    """A rhythm-only note overlapping the lead note's tail."""
    return CorpusNote(
        start=0.6,
        duration=0.4,
        pitch=_OPEN_MIDI[4] + 2,
        string=4,
        fret=2,
    )


@pytest.fixture
def record(tmp_path: Path, lead_note: CorpusNote, rhythm_note: CorpusNote):
    """One admitted take on disk with real artifact digests."""
    return _write_take(tmp_path, lead=lead_note, rhythm=rhythm_note)


def test_window_grid_covers_the_tail(record: CorpusSongRecord) -> None:
    """Emit one window per hop plus a clamped final tail window."""
    dataset = LazyGuitarStemChunkDataset([record], window_sec=0.5, hop_sec=0.5)
    assert len(dataset) == 4
    assert dataset[0]["start_sec"] == 0.0
    assert dataset[3]["start_sec"] == pytest.approx(1.5)
    assert dataset[0]["waveform"].shape == (8000,)
    non_divisible = LazyGuitarStemChunkDataset([record], window_sec=0.6, hop_sec=0.6)
    assert len(non_divisible) == 4
    assert non_divisible[-1]["start_sec"] == pytest.approx(1.4)


def test_overlapping_windows_keep_hop_order(record: CorpusSongRecord) -> None:
    """A hop smaller than the window repeats coverage deterministically."""
    dataset = LazyGuitarStemChunkDataset([record], window_sec=1.0, hop_sec=0.5)
    assert len(dataset) == 3
    starts = [dataset[index]["start_sec"] for index in range(len(dataset))]
    assert starts == pytest.approx([0.0, 0.5, 1.0])
    assert dataset[0]["waveform"].shape == (16000,)


def test_sample_rate_selects_the_matching_stem(record: CorpusSongRecord) -> None:
    """Switching sample rates windows the matching stem at its own rate."""
    dataset = LazyGuitarStemChunkDataset(
        [record], sample_rate=22050, window_sec=0.5, hop_sec=0.5
    )
    assert len(dataset) == 4
    assert dataset[0]["waveform"].shape == (11025,)
    assert dataset[0]["waveform"].dtype == np.float32


@pytest.mark.parametrize(
    "options",
    [
        {"sample_rate": 44100},
        {"window_sec": 0},
        {"hop_sec": -1},
        {"frames_per_second": 0},
    ],
)
def test_invalid_window_settings_are_rejected(
    record: CorpusSongRecord, options: dict[str, float]
) -> None:
    """Refuse corpus settings that cannot address audio frames."""
    with pytest.raises(ValueError, match="Invalid corpus window settings"):
        LazyGuitarStemChunkDataset([record], **options)


def test_rhythm_only_frames_are_masked_out(record: CorpusSongRecord) -> None:
    """Zero rhythm pitch frames while lead frames stay supervised."""
    dataset = LazyGuitarStemChunkDataset([record], window_sec=2.0, hop_sec=2.0)
    sample = dataset[0]
    mask = sample["mask_roll"]
    assert mask.shape == (201, 88)
    assert mask[25, 68 - 21] == 1
    assert mask[74, 68 - 21] == 1
    assert mask[75, 68 - 21] == 1
    assert mask[60, 61 - 21] == 0
    assert mask[99, 61 - 21] == 0
    assert mask[100, 61 - 21] == 1
    assert mask[25, 61 - 21] == 1
    assert [note["pitch"] for note in sample["lead_notes"]] == [68]
    assert [note["pitch"] for note in sample["rhythm_only_notes"]] == [61]


def test_notes_clip_to_windows_and_bends_shift(
    record: CorpusSongRecord,
) -> None:
    """Clip crossing notes to the window and rebase bend anchors."""
    dataset = LazyGuitarStemChunkDataset([record], window_sec=0.5, hop_sec=0.5)
    first = dataset[0]
    assert first["lead_notes"][0]["start"] == pytest.approx(0.25)
    assert first["lead_notes"][0]["duration"] == pytest.approx(0.25)
    assert first["lead_notes"][0]["bend_points"] == [
        {"t": pytest.approx(0.4), "p": pytest.approx(69.0)}
    ]
    assert first["rhythm_only_notes"] == []
    second = dataset[1]
    assert second["lead_notes"][0]["start"] == pytest.approx(0.0)
    assert second["lead_notes"][0]["duration"] == pytest.approx(0.25)
    assert second["lead_notes"][0]["bend_points"] == [
        {"t": pytest.approx(0.1), "p": pytest.approx(70.0)}
    ]
    assert second["rhythm_only_notes"][0]["start"] == pytest.approx(0.1)
    assert second["rhythm_only_notes"][0]["duration"] == pytest.approx(0.4)


def test_augment_hook_transforms_every_window(record: CorpusSongRecord) -> None:
    """Apply the caller's augmentation to each window exactly once."""
    calls: list[int] = []

    def fill_half(waveform: np.ndarray) -> np.ndarray:
        calls.append(len(waveform))
        return np.full_like(waveform, 0.5)

    dataset = LazyGuitarStemChunkDataset(
        [record], window_sec=0.5, hop_sec=0.5, augment=fill_half
    )
    sample = dataset[0]
    assert calls == [8000]
    assert np.all(sample["waveform"] == 0.5)
    for index in range(1, len(dataset)):
        dataset[index]
    assert calls == [8000] * len(dataset)


def test_read_mono_window_pads_and_mixes(tmp_path: Path) -> None:
    """Zero-pad past end-of-file and average stereo channels to mono."""
    mono = tmp_path / "mono.wav"
    sf.write(mono, np.full(4000, 0.25, dtype=np.float32), 16000, subtype="FLOAT")
    window = read_mono_window(mono, 3000, 8000)
    assert window.shape == (8000,)
    assert np.all(window[:1000] == pytest.approx(0.25))
    assert np.all(window[1000:] == 0)
    stereo = tmp_path / "stereo.wav"
    channels = np.stack(
        [np.full(640, 0.2, dtype=np.float32), np.full(640, 0.4, dtype=np.float32)],
        axis=-1,
    )
    sf.write(stereo, channels, 16000, subtype="FLOAT")
    mixed = read_mono_window(stereo, 0, 640)
    assert mixed.shape == (640,)
    assert np.all(mixed == pytest.approx(0.3))


def test_load_song_labels_guards_the_sample_rate(record: CorpusSongRecord) -> None:
    """Require the stem rate to match the dataset's requested rate."""
    path, duration, lead, rhythm = load_song_labels(record.model_dump(), 16000)
    assert path == record.guitar_16k
    assert duration == pytest.approx(_DURATION_SEC)
    assert len(lead) == 1 and len(rhythm) == 1
    wrong_rate = record.model_copy(update={"guitar_22k": record.guitar_16k})
    with pytest.raises(ValueError, match="22050"):
        load_song_labels(wrong_rate.model_dump(), 22050)
