"""Tests for Gemma model serving qualification and manifests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.models.serving_manifest import GemmaServingManifest


class TestGemmaServingQualification:
    """Validate serving manifest schema, runtime definitions, and quantization pins."""

    def test_valid_serving_manifest_serialization(self) -> None:
        manifest = GemmaServingManifest(
            base_model="google/gemma-4-12b-it",
            base_model_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            adapter_path="checkpoints/gemma_lora",
            adapter_hash="0" * 64,
            runtime="vllm",
            quantization="bf16",
        )
        assert manifest.runtime == "vllm"
        assert manifest.quantization == "bf16"
        assert manifest.context_limit == 8192

        data = manifest.model_dump()
        restored = GemmaServingManifest.model_validate(data)
        assert restored.base_model == "google/gemma-4-12b-it"

    def test_invalid_hash_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError):
            GemmaServingManifest(
                base_model="google/gemma-4-12b-it",
                base_model_hash="invalid_hash_short",
                adapter_path="checkpoints/gemma_lora",
                adapter_hash="0" * 64,
                runtime="vllm",
                quantization="bf16",
            )
