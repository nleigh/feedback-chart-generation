"""Unit tests for T-ML-1 AudioFret inference duration normalization and chunk parity."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestTartTranscribeAnalysisFlags:
    """Tests for --analysis-min-dur-sec and --max-notes-per-chunk in scripts/tart_transcribe.py."""

    def test_forwards_analysis_min_dur_and_max_notes_to_predict_py(
        self, tmp_path: Path
    ) -> None:
        mod = _load_module("scripts/tart_transcribe.py", "tart_transcribe_tml1")
        audio = tmp_path / "lead.wav"
        sr = 16000
        sf.write(str(audio), np.zeros(sr // 2, dtype=np.float32), sr)
        out_dir = tmp_path / "tart_out"

        captured_cmd: list[str] = []

        def _fake_run(cmd: list[str], **_kwargs: object) -> MagicMock:
            captured_cmd.extend(cmd)
            res = MagicMock()
            res.returncode = 99
            return res

        with (
            patch.object(mod.subprocess, "run", side_effect=_fake_run),
            patch.object(mod, "ProcessLock"),
        ):
            with pytest.raises(RuntimeError):
                mod.transcribe(
                    audio,
                    out_dir,
                    rhythm=None,
                    tempo=120,
                    skip_techniques=True,
                    analysis_min_dur_sec=0.12,
                    max_notes_per_chunk=80,
                    use_pretrained=True,
                    backend="legacy",
                )

        assert "--analysis_min_dur_sec" in captured_cmd
        assert captured_cmd[captured_cmd.index("--analysis_min_dur_sec") + 1] == "0.12"
        assert "--max_notes_per_chunk" in captured_cmd
        assert captured_cmd[captured_cmd.index("--max_notes_per_chunk") + 1] == "80"

    def test_defaults_do_not_emit_optional_audiofret_flags(
        self, tmp_path: Path
    ) -> None:
        mod = _load_module("scripts/tart_transcribe.py", "tart_transcribe_tml1_def")
        audio = tmp_path / "lead.wav"
        sr = 16000
        sf.write(str(audio), np.zeros(sr // 2, dtype=np.float32), sr)
        out_dir = tmp_path / "tart_out"

        captured_cmd: list[str] = []

        def _fake_run(cmd: list[str], **_kwargs: object) -> MagicMock:
            captured_cmd.extend(cmd)
            res = MagicMock()
            res.returncode = 99
            return res

        with (
            patch.object(mod.subprocess, "run", side_effect=_fake_run),
            patch.object(mod, "ProcessLock"),
        ):
            with pytest.raises(RuntimeError):
                mod.transcribe(
                    audio,
                    out_dir,
                    rhythm=None,
                    tempo=120,
                    skip_techniques=True,
                    use_pretrained=True,
                    backend="legacy",
                )

        assert "--analysis_min_dur_sec" not in captured_cmd
        assert "--max_notes_per_chunk" not in captured_cmd

    def test_rejects_invalid_analysis_and_chunk_values(self, tmp_path: Path) -> None:
        mod = _load_module("scripts/tart_transcribe.py", "tart_transcribe_tml1_val")
        audio = tmp_path / "lead.wav"
        sf.write(str(audio), np.zeros(1600, dtype=np.float32), 16000)

        with pytest.raises(ValueError, match="nonnegative"):
            mod.transcribe(
                audio,
                tmp_path / "out1",
                rhythm=None,
                tempo=120,
                analysis_min_dur_sec=-0.01,
            )

        with pytest.raises(ValueError, match="positive"):
            mod.transcribe(
                audio,
                tmp_path / "out2",
                rhythm=None,
                tempo=120,
                max_notes_per_chunk=0,
            )

    def test_verified_cache_invalidates_when_analysis_or_chunk_changes(
        self, tmp_path: Path
    ) -> None:
        mod = _load_module("scripts/tart_transcribe.py", "tart_transcribe_tml1_cache")
        output = tmp_path / "verified-prior"
        output.mkdir()
        (output / "tart.jams").write_text("tab", encoding="utf-8")
        (output / "tart.audiofret_priors.json").write_text("priors", encoding="utf-8")

        base_identity = {
            "settings": {
                "tempo": 120,
                "analysis_min_dur_sec": 0.0,
                "max_notes_per_chunk": 100,
            }
        }
        (tmp_path / "verified-cache.json").write_text(
            json.dumps(
                {
                    "identity": base_identity,
                    "directory": output.name,
                    "files": mod._tab_fingerprints(output),
                }
            ),
            encoding="utf-8",
        )

        assert mod._cached_tab(tmp_path, base_identity) is not None
        assert (
            mod._cached_tab(
                tmp_path,
                {
                    "settings": {
                        "tempo": 120,
                        "analysis_min_dur_sec": 0.12,
                        "max_notes_per_chunk": 100,
                    }
                },
            )
            is None
        )
        assert (
            mod._cached_tab(
                tmp_path,
                {
                    "settings": {
                        "tempo": 120,
                        "analysis_min_dur_sec": 0.0,
                        "max_notes_per_chunk": 80,
                    }
                },
            )
            is None
        )


class TestAnalysisDurationNormalizationHelper:
    """Tests for bounded mel analysis-window expansion preserving raw JAMS durations."""

    def test_expands_short_notes_without_crossing_repeated_pitch_or_mutating_input(
        self,
    ) -> None:
        sf_path = (
            REPO_ROOT
            / "scratch"
            / "tart-trial"
            / "upstream"
            / "pipeline_utils"
            / "string_fret_inference_script.py"
        )
        if not sf_path.is_file():
            pytest.skip("Local TART upstream checkout not present")
        mod = _load_module(
            "scratch/tart-trial/upstream/pipeline_utils/string_fret_inference_script.py",
            "string_fret_inf_tml1",
        )
        raw_notes = [
            {"start": 1.00, "duration": 0.03, "pitch": 64},
            {"start": 1.08, "duration": 0.03, "pitch": 64},
            {"start": 1.50, "duration": 0.25, "pitch": 67},
        ]
        expanded = mod._normalize_analysis_durations(raw_notes, 0.12)

        assert [n["duration"] for n in raw_notes] == [0.03, 0.03, 0.25]
        assert expanded[0]["duration"] == pytest.approx(0.08, abs=1e-6)
        assert expanded[1]["duration"] == pytest.approx(0.12, abs=1e-6)
        assert expanded[2]["duration"] == pytest.approx(0.25, abs=1e-6)
        assert [n["original_duration_sec"] for n in expanded] == [0.03, 0.03, 0.25]
