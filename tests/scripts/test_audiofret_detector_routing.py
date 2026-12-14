"""Unit tests for detector-specific AudioFret checkpoint routing."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

import scripts.chart_song as chart_song_mod
import scripts.tart_transcribe as tart_mod


class TestAudioFretDetectorRouting:
    """Ensure Kong stays on AudioFret-600 while MuScriptor uses an isolated slot."""

    def test_resolve_audiofret_detector_auto_and_explicit(self, tmp_path: Path) -> None:
        midi = tmp_path / "muscriptor.mid"
        assert tart_mod.resolve_audiofret_detector("auto", input_midi=None) == "kong"
        assert (
            tart_mod.resolve_audiofret_detector("auto", input_midi=midi) == "muscriptor"
        )
        assert tart_mod.resolve_audiofret_detector("kong", input_midi=midi) == "kong"
        assert (
            tart_mod.resolve_audiofret_detector("muscriptor", input_midi=None)
            == "muscriptor"
        )
        with pytest.raises(ValueError, match="Unsupported AudioFret detector"):
            tart_mod.resolve_audiofret_detector("other")

    def test_kong_never_selects_muscriptor_specialist_and_muscriptor_falls_back(
        self, tmp_path: Path
    ) -> None:
        kong_ckpt = tmp_path / "audiofret_active.pt"
        kong_ckpt.write_bytes(b"kong")
        ms_ckpt = tmp_path / "audiofret_muscriptor_active.pt"

        with (
            patch.object(
                tart_mod, "DEFAULT_FINETUNED_AUDIOFRET_CANDIDATES", (kong_ckpt,)
            ),
            patch.object(
                tart_mod,
                "DEFAULT_FINETUNED_AUDIOFRET_MUSCRIPTOR_CANDIDATES",
                (ms_ckpt,),
            ),
        ):
            assert tart_mod.resolve_default_audiofret_checkpoint(detector="kong") == (
                kong_ckpt
            )
            assert (
                tart_mod.resolve_default_audiofret_checkpoint(
                    detector="muscriptor",
                    muscriptor_candidates=(ms_ckpt,),
                )
                == kong_ckpt
            )

            ms_ckpt.write_bytes(b"muscriptor")
            assert tart_mod.resolve_default_audiofret_checkpoint(detector="kong") == (
                kong_ckpt
            )
            assert (
                tart_mod.resolve_default_audiofret_checkpoint(
                    detector="muscriptor",
                    muscriptor_candidates=(ms_ckpt,),
                )
                == ms_ckpt
            )

    def test_transcribe_routes_detector_checkpoint_by_input_midi(
        self, tmp_path: Path
    ) -> None:
        audio = tmp_path / "lead.wav"
        sr = 16000
        sf.write(str(audio), np.zeros(sr // 2, dtype=np.float32), sr)
        input_midi = tmp_path / "muscriptor.mid"
        input_midi.write_bytes(b"MThd")

        kong_ckpt = tmp_path / "audiofret_active.pt"
        kong_ckpt.write_bytes(b"kong")
        ms_ckpt = tmp_path / "audiofret_muscriptor_active.pt"
        ms_ckpt.write_bytes(b"muscriptor")

        def _capture_command(
            *, out_dir: Path, midi: Path | None, detector: str = "auto"
        ) -> list[str]:
            captured: list[str] = []

            def _fake_run(cmd: list[str], **_kwargs: object) -> MagicMock:
                captured.extend(cmd)
                res = MagicMock()
                res.returncode = 99
                return res

            with (
                patch.object(
                    tart_mod, "DEFAULT_FINETUNED_AUDIOFRET_CANDIDATES", (kong_ckpt,)
                ),
                patch.object(
                    tart_mod,
                    "DEFAULT_FINETUNED_AUDIOFRET_MUSCRIPTOR_CANDIDATES",
                    (ms_ckpt,),
                ),
                patch.object(tart_mod.subprocess, "run", side_effect=_fake_run),
                patch.object(tart_mod, "ProcessLock"),
            ):
                try:
                    tart_mod.transcribe(
                        audio,
                        out_dir,
                        rhythm=None,
                        tempo=120,
                        skip_techniques=True,
                        input_midi=midi,
                        audiofret_detector=detector,
                        backend="legacy",
                    )
                except RuntimeError:
                    pass
            return captured

        kong_cmd = _capture_command(out_dir=tmp_path / "kong_out", midi=None)
        assert kong_cmd[kong_cmd.index("--audiofret_ckpt") + 1] == str(kong_ckpt)

        ms_cmd = _capture_command(out_dir=tmp_path / "ms_out", midi=input_midi)
        assert ms_cmd[ms_cmd.index("--audiofret_ckpt") + 1] == str(ms_ckpt)

        forced_kong_cmd = _capture_command(
            out_dir=tmp_path / "forced_kong_out",
            midi=input_midi,
            detector="kong",
        )
        assert forced_kong_cmd[forced_kong_cmd.index("--audiofret_ckpt") + 1] == str(
            kong_ckpt
        )

    def test_chart_song_cli_forwards_audiofret_ckpt(self, tmp_path: Path) -> None:
        wav = tmp_path / "song.wav"
        wav.write_bytes(b"")
        ckpt = tmp_path / "specialist.pt"
        ckpt.write_bytes(b"weights")

        captured: dict[str, object] = {}

        def _fake_chart_song(*args: object, **kwargs: object) -> dict[str, object]:
            del args
            captured.update(kwargs)
            return {"ok": True}

        argv = [
            "chart_song.py",
            str(wav),
            "--stage1-backend",
            "muscriptor_lora",
            "--audiofret-ckpt",
            str(ckpt),
            "--qa-mode",
            "none",
        ]
        with (
            patch(
                "src.pipeline.song_workflow.chart_song", side_effect=_fake_chart_song
            ),
            patch.object(chart_song_mod.sys, "argv", argv),
        ):
            chart_song_mod.main()

        assert captured["stage1_backend"] == "muscriptor_lora"
        assert captured["audiofret_ckpt"] == ckpt
