from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.models.feedpak_manifest import (
    FeedPakManifest,
    ModelProvenance,
    ArrangementManifest,
    StemManifest,
)


class TestFeedPakManifest:
    """Tests for the canonical publication contract."""

    def test_reports_missing_publication_fields(self) -> None:
        manifest = FeedPakManifest()
        errors = manifest.publication_errors()
        assert "Manifest title is required" in errors
        assert "Manifest artist is required" in errors
        assert "At least one arrangement is required" in errors
        assert "At least one stem is required" in errors

    def test_reports_negative_duration(self) -> None:
        with pytest.raises(ValidationError):
            FeedPakManifest(duration=-1.0)
        manifest = FeedPakManifest.model_construct(
            title="Test", artist="Test", duration=-1.0
        )
        assert "Manifest duration must be non-negative" in manifest.publication_errors()

    def test_reports_invalid_arrangement(self) -> None:
        # Use model_construct to bypass Pydantic validation for missing 'id'
        manifest = FeedPakManifest(
            title="Test",
            artist="Test",
            duration=100.0,
            arrangements=[
                ArrangementManifest.model_construct(
                    {"name": "Lead", "file": "file.json"}
                )
            ],
            stems=[StemManifest(id="guitar", file="guitar.ogg")],
        )
        assert (
            "All arrangements must have an 'id' and 'file' field"
            in manifest.publication_errors()
        )

    def test_reports_invalid_stem(self) -> None:
        # Use model_construct to bypass Pydantic validation for missing 'file'
        manifest = FeedPakManifest(
            title="Test",
            artist="Test",
            duration=100.0,
            arrangements=[
                ArrangementManifest(id="lead", name="Lead", file="lead.json")
            ],
            stems=[StemManifest.model_construct({"id": "guitar"})],
        )
        assert (
            "All stems must have an 'id' and 'file' field"
            in manifest.publication_errors()
        )

    def test_reports_empty_provenance(self) -> None:
        manifest = FeedPakManifest(
            title="Test",
            artist="Test",
            duration=100.0,
            arrangements=[
                ArrangementManifest(id="lead", name="Lead", file="lead.json")
            ],
            stems=[StemManifest(id="guitar", file="guitar.ogg")],
            model_provenance=[],
        )
        assert (
            "model_provenance list cannot be empty if provided"
            in manifest.publication_errors()
        )

    def test_validates_checkpoint_hash(self) -> None:
        with pytest.raises(ValidationError):
            ModelProvenance(
                model_name="crnn",
                model_version="0.1.0",
                checkpoint_sha256="invalid",
                runtime="pytorch",
            )
