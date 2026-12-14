from __future__ import annotations

import io
import json
import shutil
import zipfile

import pytest
import soundfile as sf
import yaml

from src.packaging.sloppak_compat import (
    build_compatible_sloppak,
    transcode_to_ogg,
    wire_note,
)

ffmpeg_available = shutil.which("ffmpeg") is not None


def _write_tone(path: str, seconds: float = 1.0, sample_rate: int = 22050) -> str:
    import numpy as np

    frames = int(seconds * sample_rate)
    t = np.arange(frames, dtype=np.float32) / sample_rate
    data = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stereo = np.stack([data, data], axis=1)
    sf.write(path, stereo, sample_rate)
    return path


class TestWireNote:
    def test_time_sus_keys(self) -> None:
        assert {
            k: wire_note({"time": 1.5, "sus": 0.25, "string": 2, "fret": 7})[k]
            for k in ("t", "s", "f", "sus")
        } == {
            "t": 1.5,
            "s": 2,
            "f": 7,
            "sus": 0.25,
        }

    def test_short_alias_keys(self) -> None:
        assert {
            k: wire_note({"t": 0.5, "d": 0.2, "string": 0, "fret": 0})[k]
            for k in ("t", "s", "f", "sus")
        } == {
            "t": 0.5,
            "s": 0,
            "f": 0,
            "sus": 0.2,
        }

    def test_missing_keys_return_none(self) -> None:
        assert wire_note({"t": 0.5, "string": 1}) is None
        assert wire_note("not-a-note") is None

    def test_out_of_range_return_none(self) -> None:
        assert wire_note({"t": 0.0, "d": 0.1, "string": 6, "fret": 3}) is None
        assert wire_note({"t": -1.0, "d": 0.1, "string": 1, "fret": 3}) is None
        assert wire_note({"t": 0.0, "d": 0.1, "string": 1, "fret": 25}) is None


@pytest.mark.skipif(not ffmpeg_available, reason="ffmpeg is required")
class TestTranscodeToOgg:
    def test_creates_decodable_ogg(self, tmp_path) -> None:
        src = _write_tone(str(tmp_path / "stem.wav"))
        dst = str(tmp_path / "stem.ogg")
        assert transcode_to_ogg(src, dst) == dst
        data, sample_rate = sf.read(dst, dtype="float32")
        assert sample_rate > 0
        assert len(data) / sample_rate == pytest.approx(1.0, abs=0.1)

    def test_missing_source_raises(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            transcode_to_ogg(str(tmp_path / "nope.wav"), str(tmp_path / "out.ogg"))

    def test_invalid_source_preserves_prior_output(self, tmp_path) -> None:
        source = tmp_path / "bad.wav"
        source.write_bytes(b"not audio")
        destination = tmp_path / "prior.ogg"
        destination.write_bytes(b"prior committed output")
        with pytest.raises(RuntimeError, match="transcode failed"):
            transcode_to_ogg(str(source), str(destination))
        assert destination.read_bytes() == b"prior committed output"
        assert not list(tmp_path.glob(".ogg-*"))

    def test_same_source_and_output_rejected(self, tmp_path) -> None:
        source = _write_tone(str(tmp_path / "input.wav"))
        before = (tmp_path / "input.wav").read_bytes()
        with pytest.raises(ValueError, match="different"):
            transcode_to_ogg(source, source)
        assert (tmp_path / "input.wav").read_bytes() == before

    def test_playlist_cannot_open_network_source(self, tmp_path) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading

        visits = []

        class Sentinel(BaseHTTPRequestHandler):
            def do_GET(self):
                visits.append(self.path)
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Sentinel)
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            source = tmp_path / "playlist.m3u8"
            source.write_text(
                "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n"
                "#EXT-X-MEDIA-SEQUENCE:0\n#EXTINF:1,\n"
                f"http://127.0.0.1:{server.server_port}/private.ts\n#EXT-X-ENDLIST\n"
            )
            with pytest.raises(RuntimeError, match="whitelist"):
                transcode_to_ogg(str(source), str(tmp_path / "out.ogg"))
            assert not visits
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)
            assert not worker.is_alive()


@pytest.mark.skipif(not ffmpeg_available, reason="ffmpeg is required")
class TestBuildCompatibleSloppak:
    def test_player_shaped_container(self, tmp_path) -> None:
        guitar_wav = _write_tone(str(tmp_path / "guitar.wav"), seconds=2.0)
        drums_wav = _write_tone(str(tmp_path / "drums.wav"), seconds=2.0)
        source_wav = _write_tone(str(tmp_path / "source.wav"), seconds=2.0)
        out = str(tmp_path / "song.sloppak")

        result = build_compatible_sloppak(
            out,
            title="Passionfruit",
            artist="Test Artist",
            duration=2.0,
            arrangement_notes=[
                {"time": 0.5, "sus": 0.25, "string": 1, "fret": 5},
            ],
            stems={"guitar": guitar_wav, "drums": drums_wav},
            source_audio=source_wav,
            album="Test Album",
            year=2024,
        )
        assert result == out

        with zipfile.ZipFile(out, "r") as zf:
            names = set(zf.namelist())
            assert names == {
                "manifest.yaml",
                "arrangements/lead.json",
                "stems/full.ogg",
                "stems/guitar.ogg",
                "stems/drums.ogg",
                "stems/preview.ogg",
            }
            manifest = yaml.safe_load(zf.read("manifest.yaml"))
            assert manifest["duration"] == pytest.approx(2.0)
            assert manifest["preview"] == "stems/preview.ogg"
            assert manifest["feedpak_version"] == "1.2.0"
            stem_by_id = {s["id"]: s for s in manifest["stems"]}
            assert set(stem_by_id) == {"full", "guitar", "drums"}
            assert stem_by_id["guitar"]["file"] == "stems/guitar.ogg"
            assert stem_by_id["guitar"]["default"] is True
            assert manifest["arrangements"][0]["id"] == "lead"

            arrangement = json.loads(zf.read("arrangements/lead.json"))
            assert len(arrangement["notes"]) == 1
            assert {k: arrangement["notes"][0][k] for k in ("t", "s", "f", "sus")} == {
                "t": 0.5,
                "s": 1,
                "f": 5,
                "sus": 0.25,
            }

            for stem_file in (
                "stems/full.ogg",
                "stems/guitar.ogg",
                "stems/preview.ogg",
            ):
                data, sample_rate = sf.read(
                    io.BytesIO(zf.read(stem_file)), dtype="float32"
                )
                assert len(data) / sample_rate > 0

    def test_backing_stem_is_excluded(self, tmp_path) -> None:
        guitar_wav = _write_tone(str(tmp_path / "guitar.wav"))
        backing_wav = _write_tone(str(tmp_path / "backing.wav"))
        source_wav = _write_tone(str(tmp_path / "source.wav"))
        out = str(tmp_path / "song.sloppak")

        build_compatible_sloppak(
            out,
            title="T",
            artist="A",
            duration=1.0,
            arrangement_notes=[],
            stems={"guitar": guitar_wav, "backing": backing_wav},
            source_audio=source_wav,
        )
        with zipfile.ZipFile(out, "r") as zf:
            assert "stems/backing.ogg" not in zf.namelist()


class TestCompatibilityInputRejection:
    def test_uncertain_cleanup_preserves_package_directory(self):
        from pathlib import Path
        from src.packaging.sloppak_compat import _package_directory
        from src.orchestration.windows_command import CommandCleanupIncomplete

        root = None
        try:
            with pytest.raises(CommandCleanupIncomplete):
                with _package_directory() as directory:
                    root = Path(directory)
                    (root / "owned").write_bytes(b"retained")
                    raise CommandCleanupIncomplete("synthetic owner failure")
            assert (root / "owned").read_bytes() == b"retained"
        finally:
            if root is not None:
                shutil.rmtree(root)

    def test_invalid_notes_fail_before_transcode(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        source = tmp_path / "source.wav"
        source.write_bytes(b"unused")
        destination = tmp_path / "song.sloppak"
        destination.write_bytes(b"previous")
        transcode = MagicMock()
        monkeypatch.setattr("src.packaging.sloppak_compat.transcode_to_ogg", transcode)
        with pytest.raises(ValueError, match="Invalid compatibility arrangement note"):
            build_compatible_sloppak(
                str(destination),
                "Song",
                "Artist",
                1.0,
                [{"t": 0.0, "string": 9, "fret": 0}],
                {},
                str(source),
            )
        assert destination.read_bytes() == b"previous"
        transcode.assert_not_called()
