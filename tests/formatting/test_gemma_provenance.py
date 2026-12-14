"""Tests for Gemma model provenance, metadata recording, and FeedPak verification."""

from __future__ import annotations

from src.models.feedpak_manifest import FeedPakManifest, ModelProvenance


class TestGemmaProvenance:
    """Validate Gemma model and adapter provenance in chart metadata and manifests."""

    def test_gemma_provenance_in_feedpak_manifest(self) -> None:
        prov = ModelProvenance(
            model_name="google/gemma-4-12b-it",
            model_version="12b",
            checkpoint_sha256="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            runtime="vllm",
            quantization="bf16",
            adapter_sha256="a" * 64,
            prompt_version="1.0.0",
            schema_version="1.0.0",
        )

        manifest = FeedPakManifest(
            title="Test Song",
            artist="Test Artist",
            model_provenance=[prov],
        )

        assert len(manifest.model_provenance) == 1
        assert manifest.model_provenance[0].model_name == "google/gemma-4-12b-it"
        assert manifest.model_provenance[0].runtime == "vllm"
        assert manifest.model_provenance[0].adapter_sha256 == "a" * 64

        data = manifest.model_dump()
        restored = FeedPakManifest.model_validate(data)
        assert len(restored.model_provenance) == 1
        assert restored.model_provenance[0].quantization == "bf16"
