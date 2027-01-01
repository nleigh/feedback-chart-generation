"""Unit tests for Phase-A corroborator wiring in scripts/chart_song.py and scripts/tart_transcribe.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf

from src.utils.hashing import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestTartTranscribeCorroborationFlag:
    """Tests for --corroboration-midi forwarding in scripts/tart_transcribe.py."""

    def test_forwards_corroboration_midi_argument_to_predict_py(
        self, tmp_path: Path
    ) -> None:
        mod = _load_script_module("scripts/tart_transcribe.py", "tart_transcribe_test")
        audio = tmp_path / "lead.wav"
        sr = 16000
        sf.write(str(audio), np.zeros(sr // 2, dtype=np.float32), sr)
        corr_mid = tmp_path / "muscriptor_large.mid"
        corr_mid.write_bytes(b"MThd")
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
            try:
                mod.transcribe(
                    audio,
                    out_dir,
                    rhythm=None,
                    tempo=120,
                    skip_techniques=True,
                    corroboration_midi=corr_mid,
                    use_pretrained=True,
                    backend="legacy",
                )
            except RuntimeError:
                pass

        assert "--corroboration_midi" in captured_cmd
        idx = captured_cmd.index("--corroboration_midi")
        assert Path(captured_cmd[idx + 1]).resolve() == corr_mid.resolve()


class TestChartSongCorroboratorArgs:
    """Tests for --corroborator and --muscriptor-model flags in scripts/chart_song.py."""

    def test_chart_song_main_passes_corroborator_options(self, tmp_path: Path) -> None:
        mod = _load_script_module("scripts/chart_song.py", "chart_song_test")
        wav = tmp_path / "song.wav"
        wav.write_bytes(b"")

        captured: dict[str, object] = {}

        def _fake_chart_song(*args: object, **kwargs: object) -> dict[str, object]:
            del args
            captured.update(kwargs)
            return {"ok": True}

        argv = [
            "chart_song.py",
            str(wav),
            "--corroborator",
            "muscriptor",
            "--muscriptor-model",
            "medium",
            "--qa-mode",
            "none",
        ]
        with (
            patch(
                "src.pipeline.song_workflow.chart_song", side_effect=_fake_chart_song
            ),
            patch.object(mod.sys, "argv", argv),
        ):
            mod.main()

        assert captured["corroborator"] == "muscriptor"
        assert captured["muscriptor_model"] == "medium"
        assert captured["qa_mode"] == "none"


class TestSymmetricMuscriptorCorroboration:
    """Tests for T-ML-2 symmetric secondary corroboration when stage1_backend == muscriptor_lora."""

    def test_extract_secondary_corroborated_events_prefers_kong_midi(
        self, tmp_path: Path
    ) -> None:
        import json
        import pretty_midi
        from src.pipeline.song_workflow import extract_secondary_corroborated_events

        cache_root = tmp_path / "tart_run_tart"
        run_dir = cache_root / "verified-abc123"
        run_dir.mkdir(parents=True)
        pm = pretty_midi.PrettyMIDI()
        inst = pretty_midi.Instrument(program=29)
        inst.notes.append(
            pretty_midi.Note(velocity=100, pitch=64, start=1.25, end=1.40)
        )
        inst.notes.append(
            pretty_midi.Note(velocity=100, pitch=67, start=1.50, end=1.70)
        )
        pm.instruments.append(inst)
        pm.write(str(run_dir / "tart.mid"))
        identity = dict(
            contract="tart-tab-cache-v1",
            audiofret_detector="kong",
            external_midi=None,
            audio={"sha256": "a" * 64},
        )
        (cache_root / "verified-cache.json").write_text(
            json.dumps(
                {
                    "directory": run_dir.name,
                    "identity": identity,
                    "files": {"tart.mid": file_sha256(run_dir / "tart.mid")},
                }
            ),
            encoding="utf-8",
        )

        events, meta = extract_secondary_corroborated_events(
            [(0.5, 0.1, 60, 0.8)], work_dir=tmp_path, kong_cache_identity=identity
        )
        assert events == [(1.25, 64), (1.5, 67)]
        assert meta["backend"] == "kong_stage1_midi"
        assert meta["note_count"] == 2
        for other in (None, dict(identity, audio={"sha256": "b" * 64})):
            assert (
                extract_secondary_corroborated_events(
                    [], work_dir=tmp_path, kong_cache_identity=other
                )[0]
                is None
            )
        inst.notes[0].pitch = 65
        pm.write(str(run_dir / "tart.mid"))
        pm.write(str(tmp_path / "kong_stage1_corroboration.mid"))
        explicit, _ = extract_secondary_corroborated_events(
            [], kong_midi_path=tmp_path / "kong_stage1_corroboration.mid"
        )
        assert explicit == [(1.25, 65), (1.5, 67)]
        assert (
            extract_secondary_corroborated_events(
                [], work_dir=tmp_path, kong_cache_identity=identity
            )[0]
            is None
        )

    def test_extract_secondary_corroborated_events_falls_back_to_aux_cands(
        self, tmp_path: Path
    ) -> None:
        from src.pipeline.song_workflow import extract_secondary_corroborated_events

        events, meta = extract_secondary_corroborated_events(
            [(2.0, 0.15, 62, 0.9), (1.0, 0.1, 60, 0.8)], work_dir=tmp_path
        )
        assert events == [(1.0, 60), (2.0, 62)]
        assert meta["backend"] == "aux_candidates"
        assert meta["note_count"] == 2

        none_events, none_meta = extract_secondary_corroborated_events(
            [], work_dir=tmp_path
        )
        assert none_events is None
        assert none_meta["backend"] == "none"

    def test_song_workflow_wires_corroborated_events_for_muscriptor_lora(
        self, tmp_path: Path
    ) -> None:
        import json

        import src.pipeline.song_workflow as sw
        from src.pipeline.stages import (
            ingest,
            pitch_backends,
            refinement,
            transcription,
        )

        wav = tmp_path / "song.wav"
        sr = 44100
        sf.write(str(wav), np.zeros((sr, 2), dtype=np.float32), sr)
        work_dir = tmp_path / "work"
        out_dir = tmp_path / "out"
        work_dir.mkdir()

        cand_json = work_dir / "candidates.json"
        cand_json.write_text(
            json.dumps(
                {
                    "estimated_bpm": 120.0,
                    "beats": [0.0, 0.5, 1.0],
                    "notes": [[0.25, 0.1, 64, 0.9], [0.50, 0.1, 67, 0.85]],
                }
            ),
            encoding="utf-8",
        )
        ms_midi = work_dir / "muscriptor_selected.mid"
        ms_midi.write_bytes(b"MThd")
        tart_out = work_dir / "tart_out"
        tart_out.mkdir()
        (tart_out / "tart.jams").write_text(
            json.dumps({"annotations": []}), encoding="utf-8"
        )

        captured_refine_kwargs: dict[str, object] = {}

        def _fake_refine(*_args: object, **kwargs: object):
            captured_refine_kwargs.update(kwargs)
            raise RuntimeError("stop_after_refine")

        fake_proc = MagicMock()
        fake_proc.stdout = json.dumps(
            {
                "output": str(tart_out),
                "identity": {"finetuned_stage1": False},
            }
        )

        with (
            patch.object(ingest, "ensure_phase_a_work_dir_identity", return_value=None),
            patch.object(
                ingest, "check_phase_a_vram_preflight", return_value={"ok": True}
            ),
            patch.object(sw, "CrossProcessGPULock", return_value=MagicMock()),
            patch.object(
                pitch_backends,
                "transcribe_guitar_corroboration",
                return_value=(
                    [{"t": 0.25, "d": 0.03, "midi": 64}],
                    {
                        "backend": "muscriptor_lora",
                        "midi_path": str(ms_midi),
                        "midi_sha256": file_sha256(ms_midi),
                    },
                ),
            ),
            patch.object(transcription.subprocess, "run", return_value=fake_proc),
            patch.object(
                pitch_backends,
                "_load_tart_jams",
                return_value=[
                    {"t": 0.25, "d": 0.03, "midi": 64, "string": 5, "fret": 0}
                ],
            ),
            patch.object(refinement, "refine_lead_tab", side_effect=_fake_refine),
            patch.object(
                transcription,
                "detect_tuning_and_capo_from_audio",
                return_value={
                    "tuning_name": "E Standard",
                    "open_midi": [40, 45, 50, 55, 59, 64],
                    "tuning_offsets": [0, 0, 0, 0, 0, 0],
                    "capo": 0,
                },
            ),
        ):
            try:
                sw.chart_song(
                    wav,
                    work_dir=work_dir,
                    title="Test Song",
                    artist="Test Artist",
                    output_dir=out_dir,
                    use_demucs=False,
                    looper_mode="off",
                    stage1_backend="muscriptor_lora",
                    corroborator="auto",
                    qa_mode="none",
                )
            except RuntimeError as exc:
                assert "stop_after_refine" in str(exc)

        assert captured_refine_kwargs["corroborated_events"] == [(0.25, 64), (0.5, 67)]
        assert captured_refine_kwargs["muscriptor_notes"] is None
