from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

from src.agents.multimodal_qa import (
    NoteEvent,
    apply_chart_patch,
    parse_qa_output,
    perform_qa_pass,
)
from src.models.chart import QAChartPatch


def _notes() -> list[NoteEvent]:
    return [
        NoteEvent(t=0.0, d=0.25, string=0, fret=3),
        NoteEvent(t=1.0, d=0.25, string=1, fret=5),
        NoteEvent(t=2.0, d=0.25, string=2, fret=7),
    ]


class TestApplyChartPatch:
    def test_empty_patch_is_identity(self) -> None:
        result = apply_chart_patch(_notes(), QAChartPatch())
        assert [(n.t, n.string, n.fret) for n in result] == [
            (0.0, 0, 3),
            (1.0, 1, 5),
            (2.0, 2, 7),
        ]

    def test_remove_and_add(self) -> None:
        patch = QAChartPatch(
            removed_indices=[1],
            added_notes=[NoteEvent(t=1.5, d=0.25, string=1, fret=9)],
        )
        result = apply_chart_patch(_notes(), patch)
        assert [(n.t, n.fret) for n in result] == [(0.0, 3), (1.5, 9), (2.0, 7)]

    def test_modify_fret(self) -> None:
        patch = QAChartPatch.model_validate(
            {"modifications": [{"index": 0, "fret": 5}], "confidence": 0.9}
        )
        result = apply_chart_patch(_notes(), patch)
        assert result[0].fret == 5
        assert result[0].t == 0.0

    def test_out_of_range_rejected(self) -> None:
        patch = QAChartPatch(
            removed_indices=[99],
            modifications=[
                {"index": 99, "fret": 5},
            ],
        )
        with pytest.raises(ValueError, match="outside the original local chart"):
            apply_chart_patch(_notes(), patch)

    def test_remove_after_modify_keeps_original_indexing(self) -> None:
        patch = QAChartPatch.model_validate(
            {
                "removed_indices": [0],
                "modifications": [{"index": 2, "fret": 12}],
            }
        )
        result = apply_chart_patch(_notes(), patch)
        assert [(n.t, n.fret) for n in result] == [(1.0, 5), (2.0, 12)]


class TestParsePatchOutput:
    def test_patch_json_parses(self) -> None:
        text = json.dumps(
            {
                "removed_indices": [1],
                "modifications": [{"index": 0, "fret": 5}],
                "added_notes": [{"t": 1.5, "d": 0.25, "string": 1, "fret": 9}],
                "confidence": 0.9,
                "reasoning": "patch",
            }
        )
        result = parse_qa_output(text)
        assert isinstance(result, QAChartPatch)
        assert result.removed_indices == [1]
        assert result.added_notes[0].fret == 9

    def test_full_chart_still_parses(self) -> None:
        text = json.dumps(
            {
                "corrections": [{"t": 0.5, "d": 0.25, "string": 1, "fret": 5}],
                "confidence": 0.8,
                "reasoning": "full",
            }
        )
        result = parse_qa_output(text)
        assert not isinstance(result, QAChartPatch)
        assert len(result.corrections) == 1


class TestPerformQaPassWithPatch:
    @pytest.mark.asyncio
    async def test_patch_response_applied(self, tmp_path: Path) -> None:
        sample_rate = 22050
        frames = sample_rate * 12
        tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(frames) / sample_rate)
        audio_path = str(tmp_path / "tone.wav")
        sf.write(audio_path, tone.astype(np.float32).reshape(-1, 1), sample_rate)

        chart = [
            {"t": 0.0, "d": 0.25, "string": 0, "fret": 3},
            {"t": 1.0, "d": 0.25, "string": 1, "fret": 5},
            {"t": 9.5, "d": 0.25, "string": 2, "fret": 7},
        ]
        patch_text = json.dumps(
            {
                "removed_indices": [],
                "modifications": [{"index": 0, "fret": 4}],
                "added_notes": [],
                "confidence": 0.9,
                "reasoning": "fixed fret",
            }
        )

        async def _gen():
            delta = SimpleNamespace(content=patch_text, reasoning_content=None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

        client = MagicMock()
        client.models.list = AsyncMock(return_value=SimpleNamespace(data=[]))
        client.chat.completions.create = AsyncMock(side_effect=[_gen(), _gen()])
        client.close = AsyncMock()

        events: list[dict] = []

        async def callback(event_type: str, data: dict) -> None:
            events.append({"type": event_type, **data})

        with patch("src.agents.multimodal_qa.AsyncOpenAI", return_value=client):
            result = await perform_qa_pass(
                audio_path,
                chart,
                probe_service=False,
                base_url="http://127.0.0.1:9/v1",
                progress_callback=callback,
            )

        frets_by_time = {n["t"]: n["fret"] for n in result}
        assert frets_by_time[0.0] == 4
        assert frets_by_time[1.0] == 5
        schema = client.chat.completions.create.await_args_list[0].kwargs
        props = schema["extra_body"]["guided_json"]["properties"]
        assert "added_notes" in props
        completed = [e for e in events if e.get("phase") == "completed"]
        assert completed and all(e["response_kind"] == "patch" for e in completed)
        assert all(e["response_chars"] > 0 for e in completed)
