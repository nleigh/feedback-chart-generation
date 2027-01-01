"""Unit tests for FeedBack-native .feedpak features (Track 08: T-FB-1 .. T-FB-6)."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from src.formatting.feedpak_enrichments import (
    build_feedback_tone_block,
    build_song_timeline_payload,
    detect_song_key_events,
)
from src.formatting.feedpak_metadata import resolve_rich_song_metadata
from src.formatting.feedpak_notation import build_feedback_notation_payload
from src.ml.feedpak_drums_and_keys import (
    transcribe_feedback_drum_tab,
    transcribe_feedback_piano_arrangement,
)
from src.ml.feedpak_karaoke import (
    build_feedback_karaoke_sidecars,
    parse_lrc_lyrics,
)
from src.packaging.validation import validate_package
from tests.package_fixtures import package_members


def _make_zip_bytes(members: dict[str, bytes]) -> io.BytesIO:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    buf.seek(0)
    return buf


def _synth_tone(
    sr: int, duration: float, freq_hz: float, amp: float = 0.25
) -> np.ndarray:
    t = np.arange(int(sr * duration), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


class TestFeedPakNativeFeatures:
    """Validate Track 08 sidecars, metadata, enrichments, notation, karaoke, drums, and piano."""

    def test_validate_package_accepts_all_feedback_sidecars_and_rejects_faults(
        self,
    ) -> None:
        members = package_members()
        manifest = yaml.safe_load(members["manifest.yaml"])
        manifest.update(
            {
                "album": "Test Album",
                "year": 2024,
                "track": 3,
                "disc": 1,
                "genres": ["Blues Rock"],
                "authors": [{"name": "Pipeline", "role": "transcription"}],
                "song_timeline": "song_timeline.json",
                "keys": "keys.json",
                "lyrics": "lyrics.json",
                "lyrics_source": "authored",
                "vocal_pitch": "vocal_pitch.json",
                "drum_tab": "drum_tab.json",
            }
        )
        manifest["arrangements"][0]["notation"] = "arrangements/notation_lead.json"
        manifest["arrangements"].append(
            {
                "id": "drums",
                "name": "Drums",
                "type": "drums",
                "drum_tab": "drum_tab.json",
            }
        )
        manifest["arrangements"].append(
            {
                "id": "piano",
                "name": "Keys",
                "type": "piano",
                "file": "arrangements/piano.json",
            }
        )
        members["manifest.yaml"] = yaml.safe_dump(manifest, sort_keys=False).encode()
        members["song_timeline.json"] = json.dumps(
            {
                "beats": [{"time": 0.0, "measure": 1}, {"time": 0.5, "measure": -1}],
                "sections": [{"time": 0.0, "name": "intro", "number": 1}],
                "tempos": [{"time": 0.0, "bpm": 120.0}],
                "time_signatures": [{"time": 0.0, "ts": [4, 4]}],
            }
        ).encode()
        members["keys.json"] = json.dumps(
            {"version": 1, "events": [{"t": 0.0, "key": "E", "scale": "minor"}]}
        ).encode()
        members["lyrics.json"] = json.dumps(
            [{"t": 0.1, "d": 0.3, "w": "hello"}]
        ).encode()
        members["vocal_pitch.json"] = json.dumps(
            {"version": 1, "notes": [{"t": 0.1, "d": 0.3, "midi": 64}]}
        ).encode()
        members["drum_tab.json"] = json.dumps(
            {
                "version": 1,
                "kit": [{"id": "kick", "name": "Kick"}],
                "hits": [{"t": 0.1, "p": "kick", "v": 100}],
            }
        ).encode()
        members["arrangements/notation_lead.json"] = json.dumps(
            {
                "version": 1,
                "instrument": "guitar",
                "staves": [{"id": "rh", "clef": "G2", "label": "Lead"}],
                "measures": [{"idx": 1, "t": 0.0, "staves": {}}],
            }
        ).encode()
        members["arrangements/piano.json"] = json.dumps(
            {"notes": [{"time": 0.1, "duration": 0.2, "pitch": 60}]}
        ).encode()

        with zipfile.ZipFile(_make_zip_bytes(members)) as zf:
            validate_package(zf)

        bad_nan = dict(members)
        bad_nan["keys.json"] = b'{"version":1,"events":[{"t":NaN,"key":"E"}]}'
        with zipfile.ZipFile(_make_zip_bytes(bad_nan)) as zf:
            with pytest.raises(ValueError, match="Non-finite"):
                validate_package(zf)

        bad_missing = dict(members)
        del bad_missing["drum_tab.json"]
        with zipfile.ZipFile(_make_zip_bytes(bad_missing)) as zf:
            with pytest.raises(ValueError, match="drum_tab"):
                validate_package(zf)

    def test_rich_metadata_inference_from_manifests_and_overrides(
        self, tmp_path: Path
    ) -> None:
        album_dir = tmp_path / "Black Keys" / "PEACHES!"
        album_dir.mkdir(parents=True)
        audio = album_dir / "02 - Stop Arguing Over Me [s6zllmdF2J0].wav"
        audio.write_bytes(b"RIFF")
        (album_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "playlist_title": "The Black Keys - PEACHES!",
                    "tracks": [
                        {
                            "index": 2,
                            "id": "s6zllmdF2J0",
                            "title": "Stop Arguing Over Me",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        meta = resolve_rich_song_metadata(
            audio, title="Stop Arguing Over Me", artist="The Black Keys"
        )
        assert meta["album"] == "PEACHES!"
        assert meta["track"] == 2
        assert "Blues Rock" in meta["genres"]

        override = resolve_rich_song_metadata(
            audio,
            title="Stop Arguing Over Me",
            artist="The Black Keys",
            album="Custom Album",
            year=2025,
            track=7,
            genres=["Rock"],
        )
        assert override["album"] == "Custom Album"
        assert override["year"] == 2025
        assert override["track"] == 7
        assert override["genres"] == ["Rock"]

    def test_timeline_key_detection_and_inline_tones(self) -> None:
        beats = [
            {"time": round(i * 0.5, 3), "measure": (i // 4) + 1 if i % 4 == 0 else -1}
            for i in range(64)
        ]
        sections = [{"time": 0.0, "name": "verse", "number": 1}]
        tl = build_song_timeline_payload(beats, sections)
        assert len(tl["beats"]) == 64
        assert tl["tempos"][0]["bpm"] == pytest.approx(120.0, abs=0.5)
        assert tl["time_signatures"] == [{"time": 0.0, "ts": [4, 4]}]

        em_pitches = [52, 55, 59, 64, 57, 60, 64, 59, 62, 66]
        notes = [
            {"t": round(i * 0.5, 3), "d": 0.4, "midi": em_pitches[i % len(em_pitches)]}
            for i in range(48)
        ]
        keys = detect_song_key_events(notes, beats, 32.0)
        assert keys["version"] == 1
        assert keys["events"][0]["key"] == "E"
        assert keys["events"][0]["scale"] == "minor"

        tone_block = build_feedback_tone_block(
            [
                {"time": 0.0, "tone": "clean_chorus"},
                {"time": 8.0, "tone": "clean_chorus"},
                {"time": 16.0, "tone": "high_gain_distortion"},
            ]
        )
        assert tone_block == {
            "base": "Clean",
            "changes": [{"t": 16.0, "name": "High Gain"}],
        }

    def test_notation_payload_triplets_chords_and_feedback_validator(self) -> None:
        beats = [
            {"time": round(i * 0.5, 3), "measure": (i // 4) + 1 if i % 4 == 0 else -1}
            for i in range(8)
        ]
        notes = [
            {"t": 0.0, "d": 0.45, "string": 2, "fret": 2, "midi": 52},
            {"t": 0.0, "d": 0.45, "string": 3, "fret": 0, "midi": 55},
            {"t": 0.5, "d": 0.14, "string": 3, "fret": 2, "midi": 57},
            {
                "t": 0.667,
                "d": 0.14,
                "string": 3,
                "fret": 4,
                "midi": 59,
                "techniques": ["hammer_on"],
            },
            {"t": 0.833, "d": 0.14, "string": 4, "fret": 0, "midi": 59},
        ]
        payload = build_feedback_notation_payload(notes, beats)
        assert payload["version"] == 1
        assert len(payload["measures"]) == 2
        m1_beats = payload["measures"][0]["staves"]["rh"]["voices"][0]["beats"]
        assert len(m1_beats[0]["notes"]) == 2
        assert any(b.get("tu") == [3, 2] for b in m1_beats)

        fb_lib = Path(r"C:\Program Files\feedback\current\resources\slopsmith\lib")
        if fb_lib.is_dir():
            if str(fb_lib) not in sys.path:
                sys.path.insert(0, str(fb_lib))
            import notation as fb_notation

            ok, reason = fb_notation.validate_notation(payload)
            assert ok, reason

    def test_timeline_and_staff_use_tracker_signatures(self) -> None:
        grid = [
            dict(time=i * 0.25, measure={2: 1, 14: 2}.get(i, -1)) for i in range(20)
        ]
        notes = [dict(t=i * 0.25, d=0.25, midi=55) for i in range(20)]
        events = [
            dict(time=0.5, numerator=12, denominator=8),
            dict(time=3.5, numerator=6, denominator=8),
        ]
        timeline = build_song_timeline_payload(grid, [], time_signatures=events)
        assert timeline["time_signatures"] == [
            dict(time=0.5, ts=[12, 8]),
            dict(time=3.5, ts=[6, 8]),
        ]
        staff = build_feedback_notation_payload(notes, grid, time_signatures=events)
        assert staff == build_feedback_notation_payload(
            notes, grid, time_signatures=timeline["time_signatures"]
        )
        measures = staff["measures"]
        assert [m["idx"] for m in measures] == [0, 1, 2]
        assert [m.get("ts") for m in measures] == [[12, 8], None, [6, 8]]
        assert measures[0]["tempo"] == 120
        assert timeline["tempos"] == [{"time": 0.0, "bpm": 120}]
        pulses = [b for m in measures for b in m["staves"]["rh"]["voices"][0]["beats"]]
        assert [b["t"] for b in pulses] == [n["t"] for n in notes]
        assert all(b["dur"] == 8 for b in pulses)

    def test_meter_change_preserves_quarter_tempo(self) -> None:
        """A 6/8 to 3/4 transition can keep the same quarter-note tempo."""
        from src.formatting.meter import grid_meter

        times = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5]
        beats = [
            dict(time=t, measure={0: 1, 6: 2}.get(i, -1)) for i, t in enumerate(times)
        ]
        signatures = [dict(time=0.0, ts=[6, 8]), dict(time=1.5, ts=[3, 4])]
        meter = grid_meter(beats, signatures)
        assert meter["estimated_bpm"] == 120
        timeline = build_song_timeline_payload(
            beats, [], time_signatures=meter["time_signature_events"]
        )
        assert timeline["time_signatures"] == signatures
        assert timeline["tempos"] == [{"time": 0.0, "bpm": 120.0}]

    def test_karaoke_drums_and_piano_gates_and_synthetic_extraction(
        self, tmp_path: Path
    ) -> None:
        sr = 22050
        dur = 6.0
        mix = _synth_tone(sr, dur, 220.0, amp=0.30)
        mix_wav = tmp_path / "mix.wav"
        sf.write(mix_wav, mix, sr)

        silent = np.zeros(int(sr * dur), dtype=np.float32) + 1e-5
        silent_wav = tmp_path / "silent.wav"
        sf.write(silent_wav, silent, sr)

        assert (
            build_feedback_karaoke_sidecars(silent_wav, mix_wav, dur, mode="auto")[
                "status"
            ]
            == "suppressed_no_singing"
        )
        assert (
            transcribe_feedback_drum_tab(silent_wav, mix_wav, dur, mode="auto")[
                "status"
            ]
            == "suppressed_no_drums"
        )
        assert (
            transcribe_feedback_piano_arrangement(
                silent_wav, mix_wav, mix_wav, [], [], dur, mode="auto"
            )["status"]
            == "suppressed_no_piano"
        )

        voc = _synth_tone(sr, dur, 440.0, amp=0.28)
        voc_wav = tmp_path / "vocals.wav"
        sf.write(voc_wav, voc, sr)
        lrc = tmp_path / "song.lrc"
        lrc.write_text("[00:00.50]la la la\n[00:02.50]sing along\n", encoding="utf-8")
        tokens = parse_lrc_lyrics(lrc.read_text(encoding="utf-8"), dur)
        assert len(tokens) == 5
        kar = build_feedback_karaoke_sidecars(
            voc_wav, mix_wav, dur, lrc_path=lrc, mode="auto"
        )
        assert kar["status"] == "generated"
        assert kar["lyrics_source"] == "authored"
        assert all(n["midi"] == 69 for n in kar["vocal_pitch"]["notes"])

        drums = np.zeros(int(sr * dur), dtype=np.float32)
        for idx in range(12):
            i0 = int(idx * 0.45 * sr)
            t_hit = np.arange(int(0.12 * sr), dtype=np.float32) / float(sr)
            pulse = 0.90 * np.sin(2.0 * np.pi * 75.0 * t_hit) * np.exp(-16.0 * t_hit)
            drums[i0 : i0 + len(pulse)] += pulse
        drums_wav = tmp_path / "drums.wav"
        sf.write(drums_wav, drums, sr)
        dt = transcribe_feedback_drum_tab(drums_wav, mix_wav, dur, mode="auto")
        assert dt["status"] == "generated"
        assert len(dt["drum_tab"]["hits"]) >= 8

        fb_lib = Path(r"C:\Program Files\feedback\current\resources\slopsmith\lib")
        if fb_lib.is_dir():
            if str(fb_lib) not in sys.path:
                sys.path.insert(0, str(fb_lib))
            import drums as fb_drums

            ok, reason = fb_drums.validate_drum_tab(dt["drum_tab"])
            assert ok, reason
