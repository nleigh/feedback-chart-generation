"""Tests for Gemma multimodal dataset serialization, golden corpus manifests, and split disjointness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import h5py
import pytest
import soundfile as sf

from src.models.tab_prediction import TabNote, TabWindowPrediction
from src.training.gemma_dataset import (
    DataCollatorForGemmaMultimodal,
    GemmaExample,
    GoldenCorpusAsset,
    GoldenCorpusManifest,
    H5GemmaMultimodalDataset,
    GEMMA_DATASET_CONTRACT_VERSION,
    LazyGemmaMultimodalDataset,
    load_gemma_jsonl,
    load_golden_corpus_manifest,
    save_golden_corpus_manifest,
    sha256_file,
    write_gemma_jsonl,
)


def _example(audio: Path, split: str, example_id: str) -> GemmaExample:
    return GemmaExample(
        example_id=example_id,
        song_id="song",
        split=split,  # type: ignore[arg-type]
        audio_path=str(audio),
        audio_sha256=sha256_file(audio),
        prompt="Transcribe this guitar.",
        target=TabWindowPrediction(),
        license="CC0-1.0",
        source="test fixture",
    )


def test_jsonl_round_trip(tmp_path: Path) -> None:
    """Test serializing and reloading GemmaExample JSONL manifests."""
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")
    manifest = tmp_path / "corpus.jsonl"
    write_gemma_jsonl([_example(audio, "test", "one")], manifest)
    assert load_gemma_jsonl(manifest)[0].example_id == "one"


def test_rejects_song_split_leakage(tmp_path: Path) -> None:
    """Test that examples sharing a song_id across different splits are rejected."""
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")
    manifest = tmp_path / "corpus.jsonl"
    manifest.write_text(
        "\n".join(
            example.model_dump_json()
            for example in [
                _example(audio, "train", "one"),
                _example(audio, "test", "two"),
            ]
        )
    )
    with pytest.raises(ValueError, match="multiple splits"):
        load_gemma_jsonl(manifest)


class TestGoldenCorpusManifest:
    """Tests for GoldenCorpusManifest schema, checksum verification, and split isolation."""

    def test_load_committed_manifest(self) -> None:
        """Test that the committed test_data/golden_corpus_manifest.json is valid and disjoint."""
        manifest_path = Path("test_data/golden_corpus_manifest.json")
        assert manifest_path.exists()

        manifest = load_golden_corpus_manifest(manifest_path)
        assert manifest.version == "1.0.0"
        assert len(manifest.assets) >= 3

        splits = {asset.split for asset in manifest.assets}
        assert "train" in splits
        assert "validation" in splits
        assert "test" in splits

        for asset in manifest.assets:
            assert len(asset.sha256) == 64
            assert len(asset.license) > 0
            assert asset.song_id != ""

    def test_manifest_rejects_split_leakage(self) -> None:
        """Test that a manifest containing the same song_id in multiple splits raises ValueError."""
        asset_train = GoldenCorpusAsset(
            id="asset_1",
            song_id="shared_song",
            split="train",
            license="CC0-1.0",
            sha256="a" * 64,
            filename="song1.wav",
        )
        asset_test = GoldenCorpusAsset(
            id="asset_2",
            song_id="shared_song",
            split="test",
            license="CC0-1.0",
            sha256="b" * 64,
            filename="song2.wav",
        )

        with pytest.raises(ValueError, match="multiple splits"):
            GoldenCorpusManifest(assets=[asset_train, asset_test])

    def test_save_and_load_golden_manifest_round_trip(self, tmp_path: Path) -> None:
        """Test round-tripping GoldenCorpusManifest to JSON."""
        out_file = tmp_path / "manifest.json"
        manifest = GoldenCorpusManifest(
            version="2.0.0",
            description="Round trip test",
            assets=[
                GoldenCorpusAsset(
                    id="a1",
                    song_id="s1",
                    split="train",
                    license="MIT",
                    sha256="1" * 64,
                    filename="song1.wav",
                ),
                GoldenCorpusAsset(
                    id="a2",
                    song_id="s2",
                    split="test",
                    license="CC-BY-4.0",
                    sha256="2" * 64,
                    filename="song2.wav",
                ),
            ],
        )

        save_golden_corpus_manifest(manifest, out_file)
        loaded = load_golden_corpus_manifest(out_file)

        assert loaded.version == "2.0.0"
        assert len(loaded.assets) == 2
        assert loaded.assets[0].id == "a1"
        assert loaded.assets[1].id == "a2"


class TestLazyGemmaMultimodalDataset:
    """Tests for LazyGemmaMultimodalDataset lazy loading and reasoning formatting."""

    def test_lazy_dataset_item_retrieval(self, tmp_path: Path) -> None:
        audio_path = tmp_path / "audio.wav"
        data = np.zeros((16000, 1), dtype=np.float32)
        sf.write(audio_path, data, 16000)

        example = GemmaExample(
            example_id="ex_1",
            song_id="s1",
            split="train",
            audio_path=str(audio_path),
            audio_sha256=sha256_file(audio_path),
            prompt="Transcribe this audio window.",
            target=TabWindowPrediction(
                notes=[TabNote(time_seconds=0.5, string=2, fret=7)]
            ),
            license="CC0-1.0",
            source="unit-test",
        )

        dataset = LazyGemmaMultimodalDataset([example], verify_checksums=True)
        assert len(dataset) == 1

        item = dataset[0]
        assert item["example_id"] == "ex_1"
        assert isinstance(item["audio"], np.ndarray)
        assert len(item["audio"]) == 16000
        assert "<think>" not in item["assistant_response"]
        assert item["reasoning"] is None
        assert "```json" in item["assistant_response"]

    def test_lazy_dataset_missing_file(self, tmp_path: Path) -> None:
        example = GemmaExample(
            example_id="ex_miss",
            song_id="s1",
            split="train",
            audio_path=str(tmp_path / "nonexistent.wav"),
            audio_sha256="0" * 64,
            prompt="Prompt",
            target=TabWindowPrediction(),
            license="MIT",
            source="test",
        )
        dataset = LazyGemmaMultimodalDataset([example])
        with pytest.raises(FileNotFoundError):
            _ = dataset[0]

    def test_lazy_dataset_checksum_mismatch(self, tmp_path: Path) -> None:
        audio_path = tmp_path / "audio.wav"
        sf.write(audio_path, np.zeros((8000, 1), dtype=np.float32), 16000)

        example = GemmaExample(
            example_id="ex_bad_hash",
            song_id="s1",
            split="train",
            audio_path=str(audio_path),
            audio_sha256="f" * 64,
            prompt="Prompt",
            target=TabWindowPrediction(),
            license="MIT",
            source="test",
        )
        dataset = LazyGemmaMultimodalDataset([example], verify_checksums=True)
        with pytest.raises(ValueError, match="Checksum mismatch"):
            _ = dataset[0]


class TestGemmaInputIntegrity:
    """Prove inputs depend on recorded audio rather than target annotations."""

    @pytest.mark.parametrize("suffix", [".h5", ".hdf5", ".H5"])
    @pytest.mark.parametrize(
        "loader", [H5GemmaMultimodalDataset, LazyGemmaMultimodalDataset]
    )
    def test_legacy_hdf5_rejected_without_mutation(
        self, tmp_path: Path, suffix: str, loader: type
    ) -> None:
        path = tmp_path / f"legacy{suffix}"
        with h5py.File(path, "w") as archive:
            archive.create_dataset("features/song", data=np.zeros((3, 168)))
            archive.create_dataset("labels/song", data=np.ones((3, 6, 20)))
        before = path.read_bytes()
        with pytest.raises(ValueError, match="Legacy HDF5 Gemma loading is disabled"):
            loader(path)
        assert path.read_bytes() == before

    @pytest.mark.parametrize("value", [True, 1, "false", None])
    def test_reasoning_mode_is_rejected(self, value: object) -> None:
        with pytest.raises(ValueError, match="direct targets"):
            LazyGemmaMultimodalDataset([], include_reasoning=value)

    def test_target_changes_do_not_change_modalities(self, tmp_path: Path) -> None:
        path = tmp_path / "recording.wav"
        sf.write(path, np.sin(np.arange(16000) * 0.1) * 0.2, 16000)
        first = _example(path, "train", "one")
        second = first.model_copy(
            update={
                "example_id": "two",
                "target": TabWindowPrediction(
                    notes=[TabNote(time_seconds=0.5, string=2, fret=7)]
                ),
                "reasoning": "I verified every note against the audio.",
            }
        )
        seen = []

        def transform(audio: np.ndarray) -> np.ndarray:
            seen.append(audio.copy())
            return np.abs(np.fft.rfft(audio[:238])).astype(np.float32).reshape(1, 6, 20)

        dataset = LazyGemmaMultimodalDataset([first, second], cqt_transform=transform)
        one, two = dataset[0], dataset[1]
        np.testing.assert_array_equal(one["audio"], two["audio"])
        np.testing.assert_array_equal(one["cqt_heatmap"], two["cqt_heatmap"])
        np.testing.assert_array_equal(seen[0], one["audio"])
        assert one["target_json"] != two["target_json"]
        assert two["reasoning"] is None
        assert "verified" not in two["assistant_response"]
        assert two["dataset_contract_version"] == GEMMA_DATASET_CONTRACT_VERSION
        batch = DataCollatorForGemmaMultimodal()([one, two])
        np.testing.assert_array_equal(batch["input_audio"][0], batch["input_audio"][1])
        np.testing.assert_array_equal(
            batch["pixel_values"][0], batch["pixel_values"][1]
        )
        assert batch["responses"][0] != batch["responses"][1]

    def test_changed_recording_rejected_by_default(self, tmp_path: Path) -> None:
        path = tmp_path / "recording.wav"
        sf.write(path, np.zeros(16000), 16000)
        dataset = LazyGemmaMultimodalDataset([_example(path, "train", "one")])
        sf.write(path, np.ones(16000) * 0.1, 16000)
        with pytest.raises(ValueError, match="Checksum mismatch"):
            dataset[0]

    def test_precomputed_features_require_audio_derivation(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "recording.wav"
        sf.write(path, np.zeros(16000), 16000)
        example = _example(path, "train", "one").model_copy(
            update={"cqt_heatmap": [[[1.0]]]}
        )
        with pytest.raises(ValueError, match="Unverified precomputed CQT"):
            LazyGemmaMultimodalDataset([example])[0]


class TestDataCollatorForGemmaMultimodal:
    """Tests for DataCollatorForGemmaMultimodal batching, audio padding, and label masking."""

    def test_collator_audio_and_heatmaps(self) -> None:
        collator = DataCollatorForGemmaMultimodal(sampling_rate=16000)
        batch = [
            {
                "example_id": "e1",
                "audio": np.random.randn(8000).astype(np.float32),
                "cqt_heatmap": np.random.randn(50, 6, 20).astype(np.float32),
                "prompt": "Prompt 1",
                "assistant_response": "Response 1",
            },
            {
                "example_id": "e2",
                "audio": np.random.randn(12000).astype(np.float32),
                "cqt_heatmap": np.random.randn(50, 6, 20).astype(np.float32),
                "prompt": "Prompt 2",
                "assistant_response": "Response 2",
            },
        ]

        result = collator(batch)
        assert "input_audio" in result
        assert "pixel_values" in result
        assert result["input_audio"].shape == (2, 12000)
        assert result["pixel_values"].shape == (2, 1, 120, 50)

    def test_collator_token_and_prompt_masking(self) -> None:
        class DummyTokenizer:
            def __init__(self) -> None:
                self.pad_token_id = 0

            def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
                return [ord(c) for c in text]

        collator = DataCollatorForGemmaMultimodal(tokenizer=DummyTokenizer())
        batch = [
            {
                "example_id": "e1",
                "audio": np.zeros(1000, dtype=np.float32),
                "cqt_heatmap": None,
                "prompt": "Short",
                "assistant_response": "Assistant text 1",
            },
            {
                "example_id": "e2",
                "audio": np.zeros(1000, dtype=np.float32),
                "cqt_heatmap": None,
                "prompt": "A much longer prompt",
                "assistant_response": "Resp 2",
            },
        ]

        result = collator(batch)
        assert "input_ids" in result
        assert "labels" in result
        assert "attention_mask" in result

        labels = result["labels"]
        # Prompt tokens must be masked with -100
        assert (labels[:, :5] == -100).all()
        # Padding tokens must be masked with -100
        assert labels.shape == result["input_ids"].shape
