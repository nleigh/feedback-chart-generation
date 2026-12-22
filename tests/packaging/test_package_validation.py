from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
import yaml

from src.packaging.validation import read_feedpak_notes, validate_package
from src.packaging.zipper import atomic_zip_archive, create_feedpak
from src.pipeline.health_check import verify_feedpak_archive
from tests.package_fixtures import package_members


def _archive(members: dict[str, bytes]) -> io.BytesIO:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    stream.seek(0)
    return stream


class TestPackageValidation:
    @pytest.mark.parametrize("json_manifest", [True, False])
    def test_notes_follow_manifest_identity_and_expand_chords(
        self, tmp_path: Path, json_manifest: bool
    ) -> None:
        from src.formatting.chord_shapes import with_feedback_chords

        members = package_members()
        manifest = yaml.safe_load(members.pop("manifest.yaml"))
        entry = manifest["arrangements"][0]
        entry.update(id="Alternate", type="rhythm", file="parts/guitar.json")
        if json_manifest:
            members["manifest.json"] = json.dumps(manifest).encode()
        else:
            members["manifest.yaml"] = yaml.safe_dump(manifest).encode()
        chart = json.loads(members.pop("arrangements/lead.json"))
        chart["notes"].append(dict(t=0.1, d=0.3, string=1, fret=5, expectedMidi=50))
        members[entry["file"]] = json.dumps(with_feedback_chords(chart)).encode()
        path = tmp_path / "alternate.feedpak"
        path.write_bytes(_archive(members).getvalue())
        notes = read_feedpak_notes(path, "alternate")
        assert [(n["t"], n["string"], n["d"]) for n in notes] == [
            (0.1, 0, 0.2),
            (0.1, 1, 0.3),
        ]
        with zipfile.ZipFile(path) as archive:
            with pytest.raises(ValueError, match="arrangement ID"):
                read_feedpak_notes(archive)
            assert read_feedpak_notes(archive, "Alternate", validate=False) == notes
            assert archive.read(entry["file"]) == members[entry["file"]]

    def test_notes_enforce_package_and_document_checks(self) -> None:
        members = package_members()
        members["extra"] = b""
        with zipfile.ZipFile(_archive(members)) as archive:
            with pytest.raises(ValueError, match="Unreferenced"):
                read_feedpak_notes(archive)
        members["arrangements/lead.json"] = b'{"notes":[],"notes":[]}'
        with zipfile.ZipFile(_archive(members)) as archive:
            with pytest.raises(ValueError, match="Duplicate"):
                read_feedpak_notes(archive, validate=False)

    @pytest.mark.parametrize(
        ("offset", "string", "midi", "valid"),
        [
            (0, 0, 31, True),
            (-2, 0, 29, True),
            (0, 3, 46, True),
            (-12, 0, 31, False),
            (0, 0, 43, False),
            (0, 4, 50, False),
        ],
    )
    def test_four_string_bass_uses_instrument_offsets(
        self, offset: int, string: int, midi: int, valid: bool
    ) -> None:
        members = package_members()
        manifest = yaml.safe_load(members["manifest.yaml"])
        entry = manifest["arrangements"][0]
        entry.update(id="bass", name="Bass", type="bass", tuning=[offset, 0, 0, 0])
        members["manifest.yaml"] = yaml.safe_dump(manifest).encode()
        note = dict(t=0.1, d=0.2, string=string, fret=3, expectedMidi=midi)
        members[entry["file"]] = json.dumps({"notes": [note]}).encode()
        with zipfile.ZipFile(_archive(members)) as archive:
            if valid:
                assert read_feedpak_notes(archive, "bass") == [note]
            else:
                with pytest.raises(ValueError, match="pitch|String"):
                    validate_package(archive)

    def test_two_hour_limit(self) -> None:
        import numpy as np
        import soundfile as sf

        members = package_members()
        manifest = yaml.safe_load(members["manifest.yaml"])
        manifest["duration"] = 7200.0
        manifest["stems"][0]["file"] = "stems/guitar.flac"
        del members["stems/guitar.wav"]
        stream = io.BytesIO()
        minute = np.zeros(60 * 8000, dtype=np.int16)
        with sf.SoundFile(stream, "w", 8000, 1, format="FLAC") as audio:
            for _ in range(120):
                audio.write(minute)
        members["stems/guitar.flac"] = stream.getvalue()
        members["manifest.yaml"] = yaml.safe_dump(manifest).encode()
        chart = json.loads(members["arrangements/lead.json"])
        chart["notes"][0].update(t=7199.5, d=0.5)
        members["arrangements/lead.json"] = json.dumps(chart).encode()
        with zipfile.ZipFile(_archive(members)) as archive:
            validate_package(archive)

        manifest["duration"] = 7200.001
        members["manifest.yaml"] = yaml.safe_dump(manifest).encode()
        with zipfile.ZipFile(_archive(members)) as archive:
            with pytest.raises(ValueError, match="Song duration"):
                validate_package(archive)

    @pytest.mark.parametrize(
        "fault", [None, "reference", "pitch", "duration", "duplicate"]
    )
    def test_explicit_chords_obey_note_validation(self, fault: str | None) -> None:
        from src.formatting.chord_shapes import with_feedback_chords

        members = package_members()
        chart = with_feedback_chords(
            {
                "notes": [
                    {"t": 0.1, "d": 0.2, "string": 0, "fret": 3, "expectedMidi": 43},
                    {"t": 0.1, "d": 0.2, "string": 1, "fret": 5, "expectedMidi": 50},
                ]
            }
        )
        if fault == "reference":
            chart["chords"][0]["id"] = 8
        elif fault == "pitch":
            chart["chords"][0]["notes"][0]["expectedMidi"] = 44
        elif fault == "duration":
            chart["chords"][0]["notes"][0]["d"] = 2
        elif fault == "duplicate":
            chart["notes"] = [dict(chart["chords"][0]["notes"][0], t=0.1)]
        members["arrangements/lead.json"] = json.dumps(chart).encode()
        with zipfile.ZipFile(_archive(members)) as archive:
            if fault:
                with pytest.raises(ValueError):
                    validate_package(archive)
            else:
                validate_package(archive)

    def test_real_audio_and_dual_manifest_round_trip(self, tmp_path: Path) -> None:
        members = package_members()
        members["manifest.json"] = json.dumps(
            yaml.safe_load(members["manifest.yaml"])
        ).encode()
        destination = tmp_path / "valid.feedpak"
        with atomic_zip_archive(
            str(destination), validator=validate_package
        ) as archive:
            for name, data in members.items():
                archive.writestr(name, data)
        assert verify_feedpak_archive(destination) == []

    @pytest.mark.parametrize(
        "cover_case",
        ["valid_jpg", "valid_png", "missing_cover", "corrupt_cover", "bad_suffix"],
    )
    def test_cover_member_validation(self, cover_case: str) -> None:
        from PIL import Image

        members = package_members()
        manifest = yaml.safe_load(members["manifest.yaml"])
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (32, 64, 128)).save(
            buf, format="PNG" if cover_case == "valid_png" else "JPEG"
        )
        img_bytes = buf.getvalue()

        if cover_case == "valid_jpg":
            manifest["cover"] = "cover.jpg"
            members["cover.jpg"] = img_bytes
        elif cover_case == "valid_png":
            manifest["cover"] = "cover.png"
            members["cover.png"] = img_bytes
        elif cover_case == "missing_cover":
            manifest["cover"] = "cover.jpg"
        elif cover_case == "corrupt_cover":
            manifest["cover"] = "cover.jpg"
            members["cover.jpg"] = b"not-an-image"
        elif cover_case == "bad_suffix":
            manifest["cover"] = "cover.gif"
            members["cover.gif"] = b"GIF89a" + bytes(32)

        members["manifest.yaml"] = yaml.safe_dump(manifest).encode()
        with zipfile.ZipFile(_archive(members)) as archive:
            if cover_case.startswith("valid_"):
                validate_package(archive)
            else:
                with pytest.raises(ValueError, match="cover|Cover"):
                    validate_package(archive)

    @pytest.mark.parametrize(
        "fault",
        [
            "missing_chart",
            "missing_audio",
            "missing_preview",
            "wrong_version",
            "no_version",
            "conflicting_versions",
            "manifest_disagreement",
            "duplicate_id",
            "duplicate_reference",
            "path_traversal",
            "raw_xml",
            "raw_bin",
            "fake_audio",
            "truncated_audio",
            "wrong_audio_suffix",
            "wrong_audio_duration",
            "zero_duration",
            "nan_duration",
            "bool_duration",
            "bad_fret",
            "alias_conflict",
            "note_overrun",
            "wrong_pitch",
            "bad_tuning",
            "bad_capo",
            "chart_tuning_disagreement",
            "string_overlap",
            "unreferenced_file",
            "duplicate_json_key",
            "duplicate_yaml_key",
            "yaml_alias",
            "bad_chart_shape",
            "unsupported_bass",
            "duplicate_name",
            "boolean_chart_capo",
            "boolean_chart_tuning",
            "empty_json_manifest",
            "deep_yaml",
        ],
    )
    def test_invalid_package_never_replaces_previous_artifact(
        self, tmp_path: Path, fault: str
    ) -> None:
        members = package_members()
        manifest = yaml.safe_load(members["manifest.yaml"])
        chart = json.loads(members["arrangements/lead.json"])
        entry = manifest["arrangements"][0]
        note = chart["notes"][0]
        if fault == "missing_chart":
            entry["file"] = "absent.json"
        elif fault == "missing_audio":
            manifest["stems"][0]["file"] = "absent.wav"
        elif fault == "missing_preview":
            manifest["preview"] = "absent.ogg"
        elif fault == "wrong_version":
            manifest["format_version"] = "9.0"
        elif fault == "no_version":
            del manifest["format_version"]
        elif fault == "conflicting_versions":
            manifest["feedpak_version"] = "1.2.0"
        elif fault == "manifest_disagreement":
            members["manifest.json"] = json.dumps(
                {**manifest, "title": "Different"}
            ).encode()
        elif fault == "duplicate_id":
            manifest["stems"].append(dict(manifest["stems"][0]))
        elif fault == "duplicate_reference":
            manifest["stems"].append({**manifest["stems"][0], "id": "another"})
        elif fault == "path_traversal":
            entry["file"] = "../lead.json"
        elif fault == "raw_xml":
            entry["file"] = "lead.xml"
            members["lead.xml"] = b"<song/>"
        elif fault == "raw_bin":
            manifest["stems"][0]["file"] = "audio.bin"
            members["audio.bin"] = members["stems/guitar.wav"]
        elif fault == "fake_audio":
            members["stems/guitar.wav"] = b"RIFF" + bytes(40)
        elif fault == "truncated_audio":
            members["stems/guitar.wav"] = members["stems/guitar.wav"][:100]
        elif fault == "wrong_audio_suffix":
            manifest["stems"][0]["file"] = "audio.ogg"
            members["audio.ogg"] = members.pop("stems/guitar.wav")
        elif fault == "wrong_audio_duration":
            manifest["duration"] = 2.0
        elif fault in {"zero_duration", "nan_duration", "bool_duration"}:
            manifest["duration"] = {
                "zero_duration": 0,
                "nan_duration": float("nan"),
                "bool_duration": True,
            }[fault]
        elif fault == "bad_fret":
            note["fret"] = 99
        elif fault == "alias_conflict":
            note["time"] = 0.3
        elif fault == "note_overrun":
            note["d"] = 2.0
        elif fault == "wrong_pitch":
            note["expectedMidi"] = 90
        elif fault == "bad_tuning":
            entry["tuning"] = [True] * 6
        elif fault == "bad_capo":
            entry["capo"] = 1.5
        elif fault == "chart_tuning_disagreement":
            chart["tuning"] = [-2] * 6
        elif fault == "string_overlap":
            chart["notes"].append({**note, "t": 0.2})
        elif fault == "unreferenced_file":
            members["private.txt"] = b"unexpected"
        elif fault == "boolean_chart_capo":
            chart["capo"] = False
        elif fault == "boolean_chart_tuning":
            chart["tuning"] = [False] * 6
        elif fault == "empty_json_manifest":
            members["manifest.json"] = b""
        elif fault == "unsupported_bass":
            entry["type"] = "bass"
        elif fault == "duplicate_name":
            manifest["arrangements"].append(
                {**entry, "id": "other", "file": "other.json"}
            )
            members["other.json"] = members["arrangements/lead.json"]
        elif fault == "bad_chart_shape":
            chart = {"notes": {}}
        members["manifest.yaml"] = yaml.safe_dump(manifest).encode()
        members["arrangements/lead.json"] = json.dumps(chart).encode()
        if fault == "duplicate_json_key":
            members["arrangements/lead.json"] = b'{"notes": [], "notes": []}'
        elif fault == "duplicate_yaml_key":
            members["manifest.yaml"] += b"title: duplicate\n"
        elif fault == "deep_yaml":
            members["manifest.yaml"] += (
                "nested: " + "[" * 33 + "0" + "]" * 33
            ).encode()
        elif fault == "yaml_alias":
            members["manifest.yaml"] += b"a: &a [1]\nb: *a\n"
        output = tmp_path / "song.feedpak"
        output.write_bytes(b"previous artifact")
        stems = {}
        documents = {}
        for index, (name, data) in enumerate(members.items()):
            if name in {"manifest.yaml", "manifest.json"}:
                continue
            if Path(name).suffix in {".wav", ".ogg", ".bin"}:
                source = tmp_path / f"source-{index}.audio"
                source.write_bytes(data)
                stems[name] = str(source)
            else:
                documents[name] = data.decode()
        with pytest.raises((ValueError, RuntimeError)):
            create_feedpak(
                str(output),
                members["manifest.yaml"].decode(),
                documents,
                stems,
                manifest_json_str=members.get("manifest.json", b"").decode()
                if "manifest.json" in members
                else None,
            )
        assert output.read_bytes() == b"previous artifact"
        assert list(tmp_path.glob(".*.tmp")) == []
        invalid = tmp_path / "invalid.feedpak"
        invalid.write_bytes(_archive(members).getvalue())
        assert verify_feedpak_archive(invalid)

    @pytest.mark.parametrize(
        "limit",
        ["MAX_MEMBERS", "MAX_MEMBER_BYTES", "MAX_TOTAL_BYTES", "MAX_DOCUMENT_BYTES"],
    )
    def test_resource_limits_are_enforced(
        self, monkeypatch: pytest.MonkeyPatch, limit: str
    ) -> None:
        monkeypatch.setattr(f"src.packaging.validation.{limit}", 1)
        with zipfile.ZipFile(_archive(package_members())) as archive:
            with pytest.raises(ValueError, match="limit|oversized"):
                validate_package(archive)

    def test_duplicate_zip_members_are_rejected(self) -> None:
        stream = _archive(package_members())
        with zipfile.ZipFile(stream, "a") as archive:
            archive.writestr("MANIFEST.yaml", b"duplicate")
        with zipfile.ZipFile(stream) as archive:
            with pytest.raises(ValueError, match="Duplicate"):
                validate_package(archive)

    def test_large_chart_document_above_4mib_is_accepted(self) -> None:
        members = package_members()
        chart = json.loads(members["arrangements/lead.json"])
        chart["sections"] = [
            {"name": f"Section {i}", "start_sec": 0.0, "end_sec": 1.0}
            for i in range(95_000)
        ]
        payload = json.dumps(chart, separators=(",", ":")).encode()
        assert len(payload) > 4 * 1024 * 1024
        members["arrangements/lead.json"] = payload
        with zipfile.ZipFile(_archive(members)) as archive:
            validate_package(archive)

    def test_corrupted_dd_level_fret_or_overlap_is_rejected(self) -> None:
        members = package_members()
        chart = json.loads(members["arrangements/lead.json"])
        chart["levels"] = [
            {
                "level": 2,
                "notes": [{"t": 0.1, "d": 0.2, "string": 0, "fret": 30}],
            }
        ]
        members["arrangements/lead.json"] = json.dumps(chart).encode()
        with zipfile.ZipFile(_archive(members)) as archive:
            with pytest.raises(ValueError):
                validate_package(archive)

        chart["levels"] = [
            {
                "level": 2,
                "notes": [
                    {"t": 0.1, "d": 0.4, "string": 0, "fret": 2},
                    {"t": 0.2, "d": 0.2, "string": 0, "fret": 3},
                ],
            }
        ]
        members["arrangements/lead.json"] = json.dumps(chart).encode()
        with zipfile.ZipFile(_archive(members)) as archive:
            with pytest.raises(ValueError, match="Conflicting notes"):
                validate_package(archive)
