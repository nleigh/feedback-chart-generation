"""Read corpus windows without retaining entire stems in memory."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import soundfile as sf

from src.training.corpus_schema import CorpusSongRecord


@contextmanager
def _stem_stream(path: Path | str, expected: str | None) -> Iterator[BinaryIO]:
    with Path(path).open("rb") as stream:
        before = os.fstat(stream.fileno())
        yield stream
        if expected is None:
            return
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = Path(path).stat()
        if (
            digest != expected
            or not os.path.samestat(before, after)
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
        ):
            raise ValueError(f"Changed training stem: {path}")


def read_stem(
    path: Path | str, expected: str | None, *, start: int = 0, frames: int = -1
) -> tuple[np.ndarray, int]:
    """Decode and verify the same open file before releasing samples to a loader."""
    with _stem_stream(path, expected) as stream:
        data, rate = sf.read(stream, start=start, frames=frames, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=-1, dtype=np.float32)
    return np.asarray(data, dtype=np.float32), int(rate)


def read_mono_window(
    path: Path | str,
    start_sample: int,
    num_samples: int,
    *,
    expected: str | None = None,
) -> np.ndarray:
    """Read and zero-pad a float32 mono window from disk."""
    frames = max(1, int(num_samples))
    data, _ = read_stem(
        path,
        expected,
        start=max(0, int(start_sample)),
        frames=frames,
    )
    if len(data) < frames:
        data = np.pad(data, (0, frames - len(data)))
    return np.asarray(data[:frames], dtype=np.float32)


def load_song_labels(
    record: dict[str, Any], sample_rate: int
) -> tuple[Path, float, list[dict[str, Any]], list[dict[str, Any]]]:
    """Read waveform metadata and the common lead/rhythm role annotations."""
    path = Path(record["guitar_16k" if sample_rate == 16000 else "guitar_22k"])
    expected = record.get(
        "guitar_16k_sha256" if sample_rate == 16000 else "audio_sha256"
    )
    with _stem_stream(path, expected) as stream:
        info = sf.info(stream)
        if info.samplerate != sample_rate:
            raise ValueError(f"Expected {sample_rate} Hz audio in {path}")
    labels = Path(record["annotations"]).read_bytes()
    if (
        "annotation_sha256" in record
        and hashlib.sha256(labels).hexdigest() != record["annotation_sha256"]
    ):
        raise ValueError(f"Changed training annotations: {record['annotations']}")
    payload = json.loads(labels)
    return (
        path,
        info.frames / sample_rate,
        payload["lead_notes"],
        payload.get("rhythm_only_notes", []),
    )


class LazyGuitarStemChunkDataset:
    """Index deterministic corpus windows and return local notes plus rhythm masks."""

    def __init__(
        self,
        records: Sequence[CorpusSongRecord],
        *,
        sample_rate: int = 16000,
        window_sec: float = 10,
        hop_sec: float = 5,
        frames_per_second: int = 100,
        augment: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        if (
            sample_rate not in {16000, 22050}
            or min(window_sec, hop_sec, frames_per_second) <= 0
        ):
            raise ValueError("Invalid corpus window settings")
        self.sample_rate = sample_rate
        self.window_samples = round(window_sec * sample_rate)
        self.frames_per_second = frames_per_second
        self.augment = augment
        self.stem_digests = {
            index: record.guitar_16k_sha256
            if sample_rate == 16000
            else record.audio_sha256
            for index, record in enumerate(records)
        }
        self.songs = [
            load_song_labels(record.model_dump(), sample_rate) for record in records
        ]
        self.windows: list[tuple[int, int]] = []
        for index, (_, duration, _, _) in enumerate(self.songs):
            tail = max(0, round(duration * sample_rate) - self.window_samples)
            step = max(1, round(hop_sec * sample_rate))
            starts = list(range(0, tail, step)) + [tail]
            self.windows.extend((index, offset) for offset in starts)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        song, offset = self.windows[index]
        path, song_duration, lead, rhythm = self.songs[song]
        start = offset / self.sample_rate
        stop = min(song_duration, (offset + self.window_samples) / self.sample_rate)
        waveform = read_mono_window(
            path, offset, self.window_samples, expected=self.stem_digests.get(song)
        )
        frame_count = (
            round(self.window_samples / self.sample_rate * self.frames_per_second) + 1
        )
        mask = np.ones((frame_count, 88), dtype=np.float32)
        truncated = np.zeros_like(mask, dtype=bool)
        role_notes: list[list[dict[str, Any]]] = []
        for notes, weight in ((rhythm, 0.0), (lead, 1.0)):
            local = []
            for note in notes:
                onset, duration = float(note["start"]), float(note["duration"])
                low, high = max(onset, start), min(onset + duration, stop)
                if high <= low:
                    continue
                clipped_bends = [
                    {**point, "t": point["t"] - start}
                    for point in note.get("bend_points", [])
                    if low <= point["t"] <= high
                ]
                carried_in = onset < start
                local.append(
                    {
                        **note,
                        "start": low - start,
                        "duration": high - low,
                        "bend_points": clipped_bends,
                        **({"carried_in": True} if carried_in else {}),
                    }
                )
                pitch = int(note["pitch"]) - 21
                if 0 <= pitch < 88:
                    first = int((low - start) * self.frames_per_second)
                    last = min(
                        frame_count,
                        int(np.ceil((high - start) * self.frames_per_second)),
                    )
                    mask[first:last, pitch] = weight
                    if weight and carried_in:
                        onset_guard = min(
                            frame_count,
                            max(last, int(np.ceil(0.05 * self.frames_per_second))),
                        )
                        truncated[first:onset_guard, pitch] = True
            role_notes.append(local)
        mask[truncated] = 0
        mask[int(np.ceil((stop - start) * self.frames_per_second)) :] = 0
        return {
            "waveform": waveform if self.augment is None else self.augment(waveform),
            "start_sec": start,
            "lead_notes": role_notes[1],
            "rhythm_only_notes": role_notes[0],
            "mask_roll": mask,
        }
