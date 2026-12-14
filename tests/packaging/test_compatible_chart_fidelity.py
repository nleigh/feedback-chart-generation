from __future__ import annotations

import copy
import json
import shutil
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from src.packaging.sloppak_compat import build_compatible_sloppak, wire_note
from src.pipeline.health_check import verify_feedpak_archive
from tests.package_fixtures import wav_bytes


class TestCompatibleChartFidelity:
    @pytest.mark.parametrize(
        "technique,key",
        [
            ("hammer_on", "ho"),
            ("pull_off", "po"),
            ("harmonic", "hm"),
            ("harmonic_pinch", "hp"),
            ("palm_mute", "pm"),
            ("mute", "mt"),
            ("tremolo", "tr"),
            ("accent", "ac"),
            ("tap", "tp"),
            ("link_next", "ln"),
            ("vibrato", "vb"),
            ("fret_hand_mute", "fhm"),
            ("pluck", "plk"),
            ("slap", "slp"),
            ("ignore", "ig"),
        ],
    )
    def test_descriptive_technique_reaches_compact_wire(
        self, technique: str, key: str
    ) -> None:
        source = {
            "t": 0.123456,
            "d": 0.345678,
            "string": 1,
            "fret": 7,
            "techniques": [technique],
            "bend_value": 1.5,
            "slide_to_fret": 9,
            "bend_points": [{"t": 0.123456, "v": 0}, {"t": 0.469134, "v": 1.5}],
            "source_metadata": {"reviewed": False},
        }
        previous = copy.deepcopy(source)
        wire = wire_note(source, open_string_midi=[39, 44, 49, 54, 58, 63])
        assert wire is not None
        assert wire[key] is True
        assert wire["techniques"] == [technique]
        assert wire["expectedMidi"] == 51
        assert wire["bn"] == 1.5
        assert wire["sl"] == 9
        assert wire["t"] == source["t"]
        assert wire["sus"] == source["d"]
        assert wire["bnv"][0] == {"t": 0.0, "v": 0.0}
        assert wire["bnv"][1]["t"] == pytest.approx(0.345678)
        assert wire["bnv"][1]["v"] == 1.5
        assert source == previous
        wire["source_metadata"]["reviewed"] = True
        assert source == previous

    def test_missing_amounts_are_not_invented(self) -> None:
        wire = wire_note(
            {"t": 0, "string": 0, "fret": 3, "techniques": ["bend", "slide"]}
        )
        assert wire is not None
        assert "bn" not in wire and "sl" not in wire and "bnv" not in wire

    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
    def test_actual_package_preserves_tuning_capo_curves_and_precision(
        self, tmp_path: Path
    ) -> None:
        source = tmp_path / "source.wav"
        source.write_bytes(wav_bytes())
        output = tmp_path / "song.sloppak"
        tuning = [-2] * 6
        note = {
            "t": 0.123456,
            "d": 0.345678,
            "string": 1,
            "fret": 7,
            "techniques": ["hammer_on", "palm_mute"],
            "bend_value": 1.5,
            "slide_to_fret": 9,
            "bend_points": [{"t": 0.123456, "v": 0}, {"t": 0.469134, "v": 1.5}],
        }
        build_compatible_sloppak(
            str(output),
            "Song",
            "Artist",
            1.0,
            [note],
            {"guitar": str(source)},
            str(source),
            tuning=tuning,
            capo=1,
        )
        assert verify_feedpak_archive(output) == []
        with zipfile.ZipFile(output) as archive:
            manifest = yaml.safe_load(archive.read("manifest.yaml"))
            chart = json.loads(archive.read("arrangements/lead.json"))
        for data in (manifest["arrangements"][0], chart):
            assert data["tuning"] == [-2] * 6
            assert data["capo"] == 1
        wire = chart["notes"][0]
        assert wire["expectedMidi"] == 51
        assert wire["ho"] is True and wire["pm"] is True
        assert wire["bn"] == 1.5 and wire["sl"] == 9
        assert wire["t"] == note["t"] and wire["sus"] == note["d"]
        assert wire["bend_points"] == note["bend_points"]
        assert wire["bnv"][-1]["t"] == pytest.approx(0.345678)
        assert tuning == [-2] * 6

    @pytest.mark.parametrize(
        "tuning,capo",
        [
            ([], 0),
            ([0] * 5, 0),
            ([False] * 6, 0),
            ([0.5] * 6, 0),
            ([25] * 6, 0),
            ([0] * 6, True),
            ([0] * 6, 1.5),
            ([0] * 6, 25),
        ],
    )
    def test_invalid_metadata_fails_before_transcode(
        self, tmp_path, monkeypatch, tuning, capo
    ) -> None:
        source = tmp_path / "source.wav"
        source.write_bytes(b"unused")
        output = tmp_path / "song.sloppak"
        output.write_bytes(b"previous")
        transcode = MagicMock()
        monkeypatch.setattr("src.packaging.sloppak_compat.transcode_to_ogg", transcode)
        with pytest.raises(ValueError, match="tuning offsets"):
            build_compatible_sloppak(
                str(output),
                "Song",
                "Artist",
                1.0,
                [],
                {},
                str(source),
                tuning=tuning,
                capo=capo,
            )
        transcode.assert_not_called()
        assert output.read_bytes() == b"previous"
