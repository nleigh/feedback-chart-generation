"""Gemma multimodal dataset loader and licensed versioned golden corpus schemas."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import torch
from torch.utils.data import Dataset

from src.audio.gemma_preprocessing import (
    GEMMA_MAX_SECONDS,
    GEMMA_SAMPLE_RATE,
    load_gemma_training_audio,
    validate_training_audio_parameters,
)
from src.models.tab_prediction import TabWindowPrediction
from src.training.multimodal_processor import (
    process_audio_tensor,
    process_heatmap_tensor,
)


GEMMA_DATASET_CONTRACT_VERSION = "recorded-audio-direct-targets-v2"


class GemmaExample(BaseModel):
    """One licensed, song-disjoint multimodal training or evaluation example."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    song_id: str
    split: Literal["train", "validation", "test"]
    audio_path: str
    audio_sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    prompt: str
    target: TabWindowPrediction
    license: str
    source: str
    reasoning: str | None = None
    cqt_heatmap: list[list[list[float]]] | None = None

    @field_validator(
        "example_id", "song_id", "audio_path", "prompt", "license", "source"
    )
    @classmethod
    def require_nonblank(cls, value: str) -> str:
        """Reject missing identity and provenance declarations."""
        if not value.strip():
            raise ValueError("Example identity and provenance must be nonblank")
        return value

    @field_validator("audio_sha256")
    @classmethod
    def normalize_digest(cls, value: str) -> str:
        """Normalize hexadecimal identity for equality checks."""
        return value.lower()


class GoldenCorpusAsset(BaseModel):
    """Metadata record for a licensed, hashed golden corpus fixture."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., description="Unique asset identifier.")
    song_id: str = Field(..., description="Stable song identifier for split isolation.")
    title: str = Field(default="", description="Song title.")
    artist: str = Field(default="", description="Artist name.")
    split: Literal["train", "validation", "test"] = Field(
        ..., description="Assigned dataset partition."
    )
    license: str = Field(
        ...,
        min_length=1,
        description="Permissive license identifier (e.g. CC0-1.0, CC-BY-4.0).",
    )
    sha256: str = Field(
        ..., pattern=r"^[0-9a-fA-F]{64}$", description="SHA256 checksum of the asset."
    )
    filename: str = Field(..., description="Relative destination filename.")
    file_size_bytes: int | None = Field(
        default=None, description="Asset file size in bytes."
    )
    url: str | None = Field(
        default=None, description="Download URL if hosted remotely."
    )
    source: str = Field(default="", description="Origin or catalog source attribution.")


class GoldenCorpusManifest(BaseModel):
    """Manifest cataloging a licensed, versioned, song-disjoint golden evaluation corpus."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(default="1.0.0", description="Corpus manifest version.")
    description: str = Field(
        default="Licensed song-disjoint evaluation corpus for chart generation.",
        description="Corpus description.",
    )
    assets: list[GoldenCorpusAsset] = Field(
        default_factory=list, description="List of declared assets."
    )

    @model_validator(mode="after")
    def validate_split_isolation(self) -> GoldenCorpusManifest:
        """Enforce strict split disjointness: no song may appear in multiple partitions."""
        song_splits: dict[str, str] = {}
        for asset in self.assets:
            existing_split = song_splits.setdefault(asset.song_id, asset.split)
            if existing_split != asset.split:
                raise ValueError(
                    f"Song '{asset.song_id}' appears in multiple splits ('{existing_split}' and '{asset.split}')"
                )
        return self


def sha256_file(path: str | Path) -> str:
    """Return the SHA256 digest for one dataset asset."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_gemma_examples(examples: list[GemmaExample]) -> list[GemmaExample]:
    """Snapshot examples and reject duplicate IDs or song/file split leakage."""
    validated = [
        GemmaExample.model_validate(example.model_dump()) for example in examples
    ]
    identifiers: set[str] = set()
    membership: dict[tuple[str, str], str] = {}
    for example in validated:
        if example.example_id in identifiers:
            raise ValueError(f"Duplicate example_id: {example.example_id}")
        identifiers.add(example.example_id)
        identities = (
            ("song", example.song_id.strip()),
            ("audio checksum", example.audio_sha256),
            ("audio path", os.path.normcase(str(Path(example.audio_path).resolve()))),
        )
        for identity in identities:
            existing = membership.setdefault(identity, example.split)
            if existing != example.split:
                raise ValueError(
                    f"{identity[0]} {identity[1]} appears in multiple splits"
                )
    return validated


def load_gemma_jsonl(path: str | Path, verify_audio: bool = True) -> list[GemmaExample]:
    """Load JSONL examples and reject split leakage or changed audio assets."""
    examples = [
        GemmaExample.model_validate_json(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    examples = validate_gemma_examples(examples)
    for example in examples:
        if verify_audio and sha256_file(example.audio_path) != example.audio_sha256:
            raise ValueError(f"Audio checksum mismatch for {example.example_id}")
    return examples


def write_gemma_jsonl(examples: list[GemmaExample], path: str | Path) -> None:
    """Write a deterministic, versionable Gemma dataset manifest."""
    content = "\n".join(
        example.model_dump_json() for example in validate_gemma_examples(examples)
    )
    Path(path).write_text(f"{content}\n" if content else "", encoding="utf-8")


def load_golden_corpus_manifest(path: str | Path) -> GoldenCorpusManifest:
    """Load and validate a GoldenCorpusManifest JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return GoldenCorpusManifest.model_validate(raw)


def save_golden_corpus_manifest(
    manifest: GoldenCorpusManifest, path: str | Path
) -> None:
    """Serialize a GoldenCorpusManifest to JSON."""
    Path(path).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")


class H5GemmaMultimodalDataset(Dataset[dict[str, Any]]):
    """Retired HDF5 adapter that rejects target-derived multimodal training."""

    def __init__(
        self,
        h5_path: str | Path,
        split_keys: list[str] | None = None,
        window_frames: int = 200,
        hop_frames: int = 100,
        max_windows_per_arrangement: int = 10,
        sample_rate: int = GEMMA_SAMPLE_RATE,
        hop_length_seconds: float = 512.0 / 22050.0,
        include_reasoning: bool = False,
    ) -> None:
        """Reject legacy feature/label archives without recorded audio provenance."""
        raise ValueError(
            "Legacy HDF5 Gemma loading is disabled: feature/label archives do not "
            "provide recorded audio. Use a JSONL GemmaExample manifest with "
            "source audio and checksums; target-derived audio/heatmaps are invalid."
        )


class LazyGemmaMultimodalDataset(Dataset[dict[str, Any]]):
    """Load recorded audio and optional audio-derived features with direct targets."""

    def __init__(
        self,
        examples: list[GemmaExample] | str | Path,
        verify_checksums: bool = True,
        include_reasoning: bool = False,
        sample_rate: int = GEMMA_SAMPLE_RATE,
        max_seconds: float = GEMMA_MAX_SECONDS,
        cqt_transform: Callable[[np.ndarray], np.ndarray | torch.Tensor] | None = None,
    ) -> None:
        """Initialize LazyGemmaMultimodalDataset.

        Args:
            examples: In-memory examples or JSONL manifest; legacy HDF5 is rejected.
            verify_checksums: Whether to verify audio sha256 on retrieval.
            include_reasoning: Retired option; must be False for direct targets.
            sample_rate: Audio sampling rate in Hz.
            max_seconds: Maximum audio duration in seconds.
            cqt_transform: Optional transform to compute CQT spectrograms.
        """
        if include_reasoning is not False:
            raise ValueError(
                "Gemma datasets require direct targets: include_reasoning must be False"
            )
        validate_training_audio_parameters(sample_rate, max_seconds)
        if not isinstance(verify_checksums, bool):
            raise ValueError("verify_checksums must be boolean")
        if isinstance(examples, (str, Path)) and Path(examples).suffix.lower() in {
            ".h5",
            ".hdf5",
        }:
            H5GemmaMultimodalDataset(
                examples,
                sample_rate=sample_rate,
                include_reasoning=include_reasoning,
            )
            self.examples = []
        elif isinstance(examples, (str, Path)):
            self.examples = load_gemma_jsonl(examples, verify_audio=verify_checksums)
        else:
            self.examples = validate_gemma_examples(examples)
        self.verify_checksums = verify_checksums
        self.include_reasoning = include_reasoning
        self.sample_rate = sample_rate
        self.max_seconds = max_seconds
        self.cqt_transform = cqt_transform

    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Load and return one multimodal training sample lazily.

        Args:
            idx: Item index.

        Returns:
            Dictionary containing audio, heatmap, prompt, target text, and metadata.
        """
        example = self.examples[idx]
        if example.cqt_heatmap is not None:
            raise ValueError(
                "Unverified precomputed CQT is not admitted; use cqt_transform "
                "to derive features from the loaded audio."
            )
        audio_p = Path(example.audio_path)
        if not audio_p.is_file():
            raise FileNotFoundError(f"Audio file missing: {audio_p}")

        audio_waveform, audio_evidence = load_gemma_training_audio(
            audio_p,
            expected_sha256=example.audio_sha256 if self.verify_checksums else None,
            sample_rate=self.sample_rate,
            max_seconds=self.max_seconds,
        )
        duration = min(
            audio_evidence["source_duration_seconds"],
            audio_evidence["prepared_duration_seconds"],
        )
        for note in example.target.notes:
            if note.time_seconds >= duration or (
                note.time_seconds + note.duration_seconds > duration + 1e-9
            ):
                raise ValueError(
                    "Target note lies outside supplied training audio window"
                )

        heatmap: np.ndarray | torch.Tensor | None = None
        if self.cqt_transform is not None:
            heatmap = self.cqt_transform(audio_waveform)

        target_json = example.target.model_dump_json(indent=2)
        assistant_response = f"```json\n{target_json}\n```"

        return {
            "example_id": example.example_id,
            "song_id": example.song_id,
            "split": example.split,
            "audio": audio_waveform,
            "audio_evidence": audio_evidence,
            "cqt_heatmap": heatmap,
            "prompt": example.prompt,
            "reasoning": None,
            "dataset_contract_version": GEMMA_DATASET_CONTRACT_VERSION,
            "target_json": target_json,
            "assistant_response": assistant_response,
        }


class DataCollatorForGemmaMultimodal:
    """Collator for batching audio waveforms, CQT heatmaps, and masked token sequences."""

    def __init__(
        self,
        tokenizer: Any = None,
        sampling_rate: int = GEMMA_SAMPLE_RATE,
        max_seq_length: int = 2048,
        target_audio_samples: int | None = None,
        vision_channels: int = 1,
    ) -> None:
        """Initialize DataCollatorForGemmaMultimodal.

        Args:
            tokenizer: Optional HF tokenizer for encoding text conversations.
            sampling_rate: Audio sampling rate Hz.
            max_seq_length: Max sequence length for padded token IDs.
            target_audio_samples: Optional fixed sample length for audio waveforms.
            vision_channels: Number of vision channels for CQT heatmaps (default: 1).
        """
        self.tokenizer = tokenizer
        self.sampling_rate = sampling_rate
        self.max_seq_length = max_seq_length
        self.target_audio_samples = target_audio_samples
        self.vision_channels = vision_channels

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        """Collate a list of sample dicts into batch tensors with masked prompt loss.

        Args:
            batch: List of individual sample dictionaries from dataset.

        Returns:
            Dictionary with batch tensors: input_ids, attention_mask, labels,
            input_audio, and optional pixel_values.
        """
        if not batch:
            raise ValueError("Cannot collate empty batch")

        audio_tensors = [
            process_audio_tensor(
                item["audio"],
                sampling_rate=self.sampling_rate,
                target_length=self.target_audio_samples,
            )
            for item in batch
        ]
        max_len = max(t.shape[-1] for t in audio_tensors)
        padded_audios = [
            torch.nn.functional.pad(t, (0, max_len - t.shape[-1]))
            if t.shape[-1] < max_len
            else t
            for t in audio_tensors
        ]
        batched_audio = torch.cat(padded_audios, dim=0)

        batched_pixels: torch.Tensor | None = None
        heatmaps = [
            item["cqt_heatmap"] for item in batch if item["cqt_heatmap"] is not None
        ]
        if len(heatmaps) == len(batch):
            pixel_tensors = [
                process_heatmap_tensor(h, target_channels=self.vision_channels)
                for h in heatmaps
            ]
            max_w = max(p.shape[-1] for p in pixel_tensors)
            padded_pixels = [
                torch.nn.functional.pad(p, (0, max_w - p.shape[-1]))
                if p.shape[-1] < max_w
                else p
                for p in pixel_tensors
            ]
            batched_pixels = torch.stack(padded_pixels, dim=0)

        collated: dict[str, Any] = {
            "example_ids": [item["example_id"] for item in batch],
            "input_audio": batched_audio,
            "sampling_rate": self.sampling_rate,
            "prompts": [item["prompt"] for item in batch],
            "responses": [item["assistant_response"] for item in batch],
        }
        if batched_pixels is not None:
            collated["pixel_values"] = batched_pixels

        if self.tokenizer is not None:
            input_ids_list: list[list[int]] = []
            labels_list: list[list[int]] = []
            attention_mask_list: list[list[int]] = []

            for item in batch:
                prompt_text = f"User: {item['prompt']}\nAssistant: "
                full_text = f"{prompt_text}{item['assistant_response']}"

                prompt_encoded = self.tokenizer.encode(
                    prompt_text, add_special_tokens=True
                )
                full_encoded = self.tokenizer.encode(full_text, add_special_tokens=True)

                if len(full_encoded) > self.max_seq_length:
                    full_encoded = full_encoded[: self.max_seq_length]

                prompt_len = min(len(prompt_encoded), len(full_encoded))
                labels = [-100] * prompt_len + full_encoded[prompt_len:]
                attn = [1] * len(full_encoded)

                input_ids_list.append(full_encoded)
                labels_list.append(labels)
                attention_mask_list.append(attn)

            max_seq = max(len(ids) for ids in input_ids_list)
            pad_token_id = getattr(self.tokenizer, "pad_token_id", 0) or 0

            final_input_ids: list[list[int]] = []
            final_labels: list[list[int]] = []
            final_attn: list[list[int]] = []

            for ids, lbl, at in zip(input_ids_list, labels_list, attention_mask_list):
                pad_len = max_seq - len(ids)
                final_input_ids.append(ids + [pad_token_id] * pad_len)
                final_labels.append(lbl + [-100] * pad_len)
                final_attn.append(at + [0] * pad_len)

            collated["input_ids"] = torch.tensor(final_input_ids, dtype=torch.long)
            collated["labels"] = torch.tensor(final_labels, dtype=torch.long)
            collated["attention_mask"] = torch.tensor(final_attn, dtype=torch.long)

        return collated
