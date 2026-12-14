"""Unit tests for Phase-A pipeline corroborator dispatch and MuScriptor wiring."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from src.ml.phase_a_pipeline import run_phase_a_guitar_refinement


class TestPhaseAPipelineCorroborator:
    """Tests for Phase-A MuScriptor/YourMT3 corroborator wiring."""

    def test_auto_corroborator_routes_muscriptor_notes_into_refiner(
        self, tmp_path: Path
    ) -> None:
        sr = 22050
        t = np.linspace(0.0, 1.0, sr, dtype=np.float32)
        wav = np.stack([0.2 * np.sin(2 * np.pi * 329.63 * t)] * 2, axis=-1)
        mix_wav = tmp_path / "mix.wav"
        sf.write(str(mix_wav), wav, sr)

        raw_notes = [{"t": 0.2, "d": 0.3, "string": 5, "fret": 0, "midi": 64}]
        ms_notes = [{"t": 0.2, "d": 0.3, "midi": 64, "source": "muscriptor"}]
        ms_meta = {"enabled": True, "backend": "muscriptor_large", "note_count": 1}

        captured: dict[str, object] = {}

        def _fake_refine(
            *args: object, **kwargs: object
        ) -> tuple[list[dict[str, object]], dict[str, object]]:
            del args
            captured.update(kwargs)
            return list(raw_notes), {"output_note_count": 1}

        with (
            patch(
                "src.ml.phase_a_pipeline.transcribe_guitar_corroboration",
                return_value=(ms_notes, ms_meta),
            ) as mock_corr,
            patch("src.ml.phase_a_pipeline.refine_lead_tab", side_effect=_fake_refine),
        ):
            res = run_phase_a_guitar_refinement(
                mix_wav,
                tmp_path / "work",
                raw_tart_notes=raw_notes,
                use_roformer=False,
                lead_rhythm_sep="off",
                looper_mode="off",
                corroborator="auto",
                muscriptor_model="large",
            )

        assert mock_corr.call_count == 1
        assert res["corroborator"] == ms_meta
        assert captured["muscriptor_notes"] == ms_notes
        assert captured["corroborated_events"] is None

    def test_use_yourmt3_false_defaults_corroborator_off(self, tmp_path: Path) -> None:
        sr = 22050
        wav = np.zeros((sr // 2, 2), dtype=np.float32)
        mix_wav = tmp_path / "mix.wav"
        sf.write(str(mix_wav), wav, sr)

        with (
            patch(
                "src.ml.phase_a_pipeline.transcribe_guitar_corroboration",
                return_value=([], {"enabled": False, "backend": "off"}),
            ) as mock_corr,
            patch(
                "src.ml.phase_a_pipeline.refine_lead_tab",
                return_value=([], {"output_note_count": 0}),
            ),
        ):
            res = run_phase_a_guitar_refinement(
                mix_wav,
                tmp_path / "work",
                raw_tart_notes=[],
                use_roformer=False,
                lead_rhythm_sep="off",
                looper_mode="off",
                use_yourmt3=False,
            )

        assert mock_corr.call_args.kwargs["corroborator"] == "off"
        assert res["corroborator"]["backend"] == "off"
