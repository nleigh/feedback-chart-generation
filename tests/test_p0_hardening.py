"""Regression tests for P0.2 charting edge-case hardening (T-SPOT-1..4)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.studio.test_chart_studio import _create_sample_feedpak

import numpy as np
import pytest

from scripts.chart_long_audio import chart_long_audio, verify_manifest_complete
from src.audio.long_audio_splitter import (
    AudioMediaInfo,
    AudioSegmentPlan,
    ExportedSegment,
)
from src.ml.spotlight_arranger import (
    classify_vocal_phrase_singing,
    extract_piano_skyline_notes,
)
from src.ml.tab_note_utils import clip_note_bend


class TestSpeechVetoAndStemFloor:
    """Verify T-SPOT-1 speech screen and T-SPOT-2 silent-stem CQT floor."""

    def test_steady_sung_note_is_accepted(self) -> None:
        sr = 16000
        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        sung = 0.25 * np.sin(2.0 * np.pi * 261.63 * t) + 0.12 * np.sin(
            2.0 * np.pi * 523.25 * t
        )
        res = classify_vocal_phrase_singing(
            sung.astype(np.float32),
            sr,
            0.0,
            2.0,
            [{"t": 0.1, "d": 1.6, "midi": 60}],
        )
        assert res["disposition"] == "accepted_sung"

    def test_rapid_gliding_speech_is_vetoed(self) -> None:
        sr = 16000
        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        # Rapid continuous pitch sweep mimicking spoken syllables
        freq = 180.0 + 140.0 * np.sin(2.0 * np.pi * 3.5 * t)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        speech = (0.25 * np.sin(phase)).astype(np.float32)
        short_notes = [{"t": 0.1 * i, "d": 0.08, "midi": 55} for i in range(12)]
        res = classify_vocal_phrase_singing(speech, sr, 0.0, 2.0, short_notes)
        assert res["disposition"] == "vetoed_speech"

    def test_silent_residue_piano_stem_emits_zero_notes(self) -> None:
        sr = 22050
        rng = np.random.default_rng(7)
        # -105 dBFS low-level noise floor that ref=np.max used to amplify
        tiny = (1e-5 * rng.standard_normal(sr * 2)).astype(np.float32)
        assert extract_piano_skyline_notes(tiny, sr) == []


class TestBendClippingOnShortenedSustains:
    """Verify T-SPOT-3 drops degenerate <0.20-semitone clipped bend stubs."""

    def test_clip_note_bend_drops_sub_threshold_stub(self) -> None:
        note = {
            "t": 1.0,
            "d": 0.05,
            "string": 2,
            "fret": 7,
            "techniques": ["bend", "vibrato"],
            "bend_value": 1.0,
            "bend_points": [
                {"t": 1.0, "v": 0.0},
                {"t": 1.5, "v": 1.0},
            ],
        }
        clip_note_bend(note)
        assert "bend_points" not in note
        assert "bend_value" not in note
        assert "bend" not in note["techniques"]
        assert "vibrato" in note["techniques"]


@pytest.mark.usefixtures("isolated_recipe_assets")
class TestPartialLongAudioManifestPreservation:
    """Verify T-SPOT-4 preserves earlier completed parts and records SHA-256 digests."""

    def test_partial_parts_preserves_prior_completed_part(self, tmp_path: Path) -> None:
        source = tmp_path / "live_set.wav"
        source.write_bytes(b"RIFF0000WAVEfmt mock-audio-bytes")
        work_dir = tmp_path / "work"
        out_dir = tmp_path / "out"
        out_dir.mkdir()

        media = AudioMediaInfo(
            path=source,
            duration_sec=900.0,
            sample_rate=44100,
            channels=2,
            format_name="wav",
            chapters=(),
        )
        plans = [
            AudioSegmentPlan(1, 2, 0.0, 450.0, 450.0, "Part 1", "fixed"),
            AudioSegmentPlan(2, 2, 450.0, 900.0, 450.0, "Part 2", "fixed"),
        ]

        def fake_export(
            _src: Path,
            _plans: list[AudioSegmentPlan],
            seg_dir: Path,
            *,
            selected_parts: set[int] | None = None,
            **_kwargs: object,
        ) -> list[ExportedSegment]:
            seg_dir.mkdir(parents=True, exist_ok=True)
            out: list[ExportedSegment] = []
            for p in _plans:
                if selected_parts is None or p.index in selected_parts:
                    wav = seg_dir / f"part_{p.index:02d}.wav"
                    wav.write_bytes(f"seg-{p.index}".encode("utf-8"))
                    out.append(
                        ExportedSegment(
                            plan=p, audio_path=wav, sample_rate=44100, channels=2
                        )
                    )
            return out

        def fake_subprocess(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
            wd = Path(cmd[cmd.index("--work-dir") + 1])
            wd.mkdir(parents=True, exist_ok=True)
            fp = out_dir / f"{wd.name}.feedpak"
            _create_sample_feedpak(fp)
            (wd / "chart_report.json").write_text(
                json.dumps({"feedpak": str(fp), "notes": 42}), encoding="utf-8"
            )
            return SimpleNamespace(returncode=0, stdout="ok")

        with (
            patch("scripts.chart_long_audio.probe_audio_media", return_value=media),
            patch(
                "scripts.chart_long_audio.plan_long_audio_segments", return_value=plans
            ),
            patch(
                "scripts.chart_long_audio.export_audio_segments",
                side_effect=fake_export,
            ),
            patch(
                "scripts.chart_long_audio.subprocess.run", side_effect=fake_subprocess
            ),
        ):
            m1 = chart_long_audio(
                source,
                work_dir=work_dir,
                title="Set",
                artist="Band",
                output_dir=out_dir,
                split_mode="fixed",
                parts_spec="1",
            )
            assert m1["parts"][0]["status"] == "completed"
            assert m1["parts"][0]["feedpak_sha256"]
            assert m1["parts"][1]["status"] == "skipped"

            m2 = chart_long_audio(
                source,
                work_dir=work_dir,
                title="Set",
                artist="Band",
                output_dir=out_dir,
                split_mode="fixed",
                parts_spec="2",
            )
            assert m2["parts"][0]["status"] == "completed"
            assert m2["parts"][0]["feedpak_sha256"] == m1["parts"][0]["feedpak_sha256"]
            assert m2["parts"][1]["status"] == "completed"
            assert m2["parts"][1]["feedpak_sha256"]

        ok, errs = verify_manifest_complete(work_dir / "long_audio_manifest.json")
        assert ok is True
        assert errs == []
