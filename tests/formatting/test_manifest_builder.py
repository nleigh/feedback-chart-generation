from __future__ import annotations

import yaml

import pytest

from src.formatting.manifest_builder import build_manifest


@pytest.fixture
def sample_metadata():
    """Return sample metadata dict for manifest tests."""
    return {
        "title": "Test Song",
        "artist": "Test Artist",
        "duration": 180.5,
        "arrangements": [
            {"name": "Lead", "difficulty": "Expert"},
            {"name": "Rhythm", "difficulty": "Easy"},
        ],
        "stems": ["full.ogg", "guitar.ogg", "drums.ogg"],
    }


class TestBuildManifest:
    """Tests for build_manifest function."""

    def test_returns_string(self, sample_metadata):
        result = build_manifest(sample_metadata)
        assert isinstance(result, str)

    def test_yaml_parses(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        assert parsed is not None

    def test_has_title(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        assert parsed["title"] == "Test Song"

    def test_has_artist(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        assert parsed["artist"] == "Test Artist"

    def test_has_duration(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        assert parsed["duration"] == 180.5

    def test_has_arrangements(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        assert isinstance(parsed["arrangements"], list)
        assert len(parsed["arrangements"]) == 2

    def test_has_stems(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        assert isinstance(parsed["stems"], list)
        assert len(parsed["stems"]) == 3

    def test_has_stem_separation(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        assert "stem_separation" in parsed

    def test_stem_separation_engine(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        assert parsed["stem_separation"]["engine"] == "demucs"

    def test_stem_separation_model(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        assert parsed["stem_separation"]["model"] == "htdemucs_6s"

    def test_stem_separation_version(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        assert parsed["stem_separation"]["version"] == "1.0.0"

    def test_arrangement_first_entry(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        assert parsed["arrangements"][0]["name"] == "Lead"
        assert parsed["arrangements"][0]["difficulty"] == "Expert"

    def test_arrangement_second_entry(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        assert parsed["arrangements"][1]["name"] == "Rhythm"
        assert parsed["arrangements"][1]["difficulty"] == "Easy"

    def test_stems_list_content(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        files = {stem["file"] for stem in parsed["stems"]}
        assert "full.ogg" in files
        assert "guitar.ogg" in files
        assert "drums.ogg" in files
        for stem in parsed["stems"]:
            assert "id" in stem
            assert "file" in stem


class TestEmptyMetadata:
    """Tests for build_manifest with minimal/empty metadata."""

    def test_empty_metadata_defaults(self):
        result = build_manifest({})
        parsed = yaml.safe_load(result)
        assert parsed["title"] == ""
        assert parsed["artist"] == ""
        assert parsed["duration"] == 0.0

    def test_empty_metadata_has_provenance(self):
        result = build_manifest({})
        parsed = yaml.safe_load(result)
        assert "stem_separation" in parsed
        assert parsed["stem_separation"]["engine"] == "demucs"

    def test_empty_arrangements(self):
        result = build_manifest({})
        parsed = yaml.safe_load(result)
        assert parsed["arrangements"] == []

    def test_empty_stems(self):
        result = build_manifest({})
        parsed = yaml.safe_load(result)
        assert parsed["stems"] == []


class TestRequiredKeys:
    """Tests that all required top-level keys are present."""

    def test_all_required_keys_present(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        required_keys = {
            "format_version",
            "title",
            "artist",
            "duration",
            "arrangements",
            "stems",
            "stem_separation",
        }
        assert set(parsed.keys()) >= required_keys

    def test_no_extra_keys(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        expected_keys = {
            "format_version",
            "title",
            "artist",
            "duration",
            "arrangements",
            "stems",
            "stem_separation",
        }
        assert set(parsed.keys()) == expected_keys


class TestOutputFormat:
    """Tests for YAML output format and serialization."""

    def test_output_is_block_style(self, sample_metadata):
        result = build_manifest(sample_metadata)
        assert not result.lstrip().startswith("{")

    def test_yaml_roundtrip(self, sample_metadata):
        result = build_manifest(sample_metadata)
        reparsed = yaml.safe_load(result)
        rebuilt = yaml.dump(reparsed, default_flow_style=False, sort_keys=False)
        assert yaml.safe_load(rebuilt) == reparsed


class TestRichMetadata:
    """Tests for FeedPak v2.0 metadata fields (tuning, capo, arrangement type)."""

    def test_arrangement_tuning_default(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        assert parsed["arrangements"][0]["tuning"] == [0, 0, 0, 0, 0, 0]

    def test_arrangement_capo_default(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        assert parsed["arrangements"][0]["capo"] == 0

    def test_arrangement_type_inferred(self, sample_metadata):
        result = build_manifest(sample_metadata)
        parsed = yaml.safe_load(result)
        assert parsed["arrangements"][0]["type"] == "lead"
        assert parsed["arrangements"][1]["type"] == "rhythm"


class TestExtractToneChanges:
    """Tests for tone change timeline event extraction from XML."""

    def test_extracts_tone_changes(self):
        from src.formatting.manifest_builder import extract_tone_changes

        xml_str = """<song>
            <tonechanges>
                <tonechange time="12.4" name="Tone_Lead" />
                <tonechange time="45.0" name="Tone_Solo" />
            </tonechanges>
        </song>"""

        tc = extract_tone_changes(xml_str)
        assert len(tc) == 2
        assert tc[0] == {"time": 12.4, "tone": "Tone_Lead"}
        assert tc[1] == {"time": 45.0, "tone": "Tone_Solo"}


class TestAlbumYearPassthrough:
    """Tests that album/year reach the manifest instead of being dropped."""

    def test_album_and_year_present_when_provided(self, sample_metadata):
        sample_metadata["album"] = "Live Audio"
        sample_metadata["year"] = 2022
        parsed = yaml.safe_load(build_manifest(sample_metadata))
        assert parsed["album"] == "Live Audio"
        assert parsed["year"] == 2022

    def test_album_and_year_absent_by_default(self, sample_metadata):
        parsed = yaml.safe_load(build_manifest(sample_metadata))
        assert "album" not in parsed
        assert "year" not in parsed
