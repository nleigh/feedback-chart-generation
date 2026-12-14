from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.models.tab_prediction import TabNote, TabWindowPrediction
from src.training.gemma_dataset import (
    GemmaExample,
    LazyGemmaMultimodalDataset,
    load_gemma_jsonl,
    sha256_file,
    write_gemma_jsonl,
)


def _example(path: Path, identifier: str = "one", split: str = "train") -> GemmaExample:
    return GemmaExample(
        example_id=identifier,
        song_id=identifier,
        split=split,
        audio_path=str(path),
        audio_sha256=sha256_file(path),
        prompt="Transcribe.",
        target=TabWindowPrediction(),
        license="CC0-1.0",
        source="unit fixture",
    )


class TestGemmaWindowAdmission:
    """Exercise admission through memory, JSONL and the training audio boundary."""

    @pytest.mark.parametrize("route", ["memory", "jsonl", "writer"])
    @pytest.mark.parametrize("identity", ["song", "hash", "path", "duplicate"])
    def test_split_and_duplicate_admission(
        self, tmp_path: Path, route: str, identity: str
    ) -> None:
        first_path, second_path = tmp_path / "one.wav", tmp_path / "two.wav"
        sf.write(first_path, np.zeros(16000), 16000)
        sf.write(second_path, np.ones(16000) * 0.1, 16000)
        first, second = _example(first_path), _example(second_path, "two", "test")
        updates = {
            "song": {"song_id": first.song_id},
            "hash": {"audio_sha256": first.audio_sha256.upper()},
            "path": {"audio_path": str(first_path)},
            "duplicate": {"example_id": first.example_id},
        }
        examples = [first, second.model_copy(update=updates[identity])]
        manifest = tmp_path / "examples.jsonl"
        manifest.write_text("\n".join(item.model_dump_json() for item in examples))
        before = manifest.read_bytes()
        with pytest.raises(ValueError, match="multiple splits|Duplicate example_id"):
            if route == "memory":
                LazyGemmaMultimodalDataset(examples, verify_checksums=False)
            elif route == "jsonl":
                load_gemma_jsonl(manifest, verify_audio=False)
            else:
                write_gemma_jsonl(examples, manifest)
        assert manifest.read_bytes() == before

    def test_input_objects_are_snapshotted(self, tmp_path: Path) -> None:
        path = tmp_path / "audio.wav"
        sf.write(path, np.zeros(16000), 16000)
        example = _example(path)
        dataset = LazyGemmaMultimodalDataset([example])
        example.target.notes.append(TabNote(time_seconds=10, string=0, fret=1))
        example.audio_sha256 = "0" * 64
        assert dataset[0]["reasoning"] is None
        assert dataset[0]["audio_evidence"]["checksum_verified"] is True

    @pytest.mark.parametrize("time,duration", [(1, 0), (0.5, 0.6), (2, 0)])
    def test_outside_targets_are_rejected(
        self, tmp_path: Path, time: float, duration: float
    ) -> None:
        path = tmp_path / "audio.wav"
        sf.write(path, np.zeros(16000), 16000)
        example = _example(path)
        example.target.notes = [
            TabNote(time_seconds=time, duration_seconds=duration, string=0, fret=1)
        ]
        with pytest.raises(ValueError, match="outside supplied training audio"):
            LazyGemmaMultimodalDataset([example])[0]

    def test_boundary_sustain_and_empty_chart_are_supported(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "audio.wav"
        sf.write(path, np.zeros(16000), 16000)
        example = _example(path)
        example.target.notes = [
            TabNote(time_seconds=0.5, duration_seconds=0.5, string=0, fret=1)
        ]
        result = LazyGemmaMultimodalDataset([example])[0]
        assert result["audio_evidence"]["source_duration_seconds"] == 1
        assert result["target_json"] == example.target.model_dump_json(indent=2)

    def test_long_audio_is_not_silently_truncated(self, tmp_path: Path) -> None:
        path = tmp_path / "audio.wav"
        sf.write(path, np.zeros(16000), 16000)
        with pytest.raises(ValueError, match="aligned crop"):
            LazyGemmaMultimodalDataset([_example(path)], max_seconds=0.5)[0]

    def test_resampling_padding_does_not_extend_target_window(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "audio.wav"
        sf.write(path, np.zeros(1103), 11025)
        example = _example(path)
        example.target.notes = [TabNote(time_seconds=0.10005, string=0, fret=1)]
        with pytest.raises(ValueError, match="outside supplied training audio"):
            LazyGemmaMultimodalDataset([example])[0]

    @pytest.mark.parametrize(
        "field,value",
        [("audio_sha256", "bad"), ("song_id", " "), ("license", ""), ("source", "")],
    )
    def test_model_copy_cannot_bypass_validation(
        self, tmp_path: Path, field: str, value: str
    ) -> None:
        path = tmp_path / "audio.wav"
        sf.write(path, np.zeros(16000), 16000)
        example = _example(path).model_copy(update={field: value})
        with pytest.raises(ValueError):
            LazyGemmaMultimodalDataset([example])
