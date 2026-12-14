from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import soundfile as sf

from src.agents.multimodal_qa import (
    QA_EDIT_CONTRACT_VERSION,
    apply_chart_patch,
    extract_local_chart,
    perform_qa_pass,
    process_qa_corrections,
    validate_qa_edit_window,
)
from src.models.chart import NoteEvent, QAChartPatch


def _note(time: float = 3.0) -> NoteEvent:
    return NoteEvent(
        t=time,
        d=0.2,
        string=0,
        fret=5,
        chord_id=7,
        techniques=["bend", "slide"],
        bend_value=1.5,
        slide_to_fret=7,
        expectedMidi=45,
    )


class TestQAEditIntegrity:
    """Preserve canonical metadata and reject partial or unheard edits."""

    def test_window_roundtrip_preserves_metadata(self) -> None:
        original = _note(13)
        local = extract_local_chart([original], 8, 18)
        result = process_qa_corrections(local, 8, 18, 30)
        assert result == [original]
        local[0].techniques.append("accent")
        assert original.techniques == ["bend", "slide"]
        assert result[0].techniques == ["bend", "slide"]

    @pytest.mark.parametrize(
        "payload",
        [
            {"removed_indices": [99], "modifications": [{"index": 0, "fret": 7}]},
            {"removed_indices": [0, 0]},
            {"modifications": [{"index": 0, "fret": 7}, {"index": 0, "d": 1}]},
            {"removed_indices": [0], "modifications": [{"index": 0, "fret": 7}]},
        ],
    )
    def test_invalid_patch_is_atomic(self, payload: dict) -> None:
        original = [_note()]
        before = original[0].model_dump()
        with pytest.raises(ValueError):
            apply_chart_patch(original, QAChartPatch.model_validate(payload))
        assert original[0].model_dump() == before

    @pytest.mark.parametrize(
        "payload",
        [
            {"removed_indices": [True]},
            {"removed_indices": [-1]},
            {"removed_indices": [0.5]},
            {"unknown_edit": True},
            {"modifications": [{"index": 0, "duration": 1}]},
        ],
    )
    def test_unknown_or_invalid_operations_rejected(self, payload: dict) -> None:
        with pytest.raises(ValueError):
            QAChartPatch.model_validate(payload)

    def test_zero_duration_and_pitch_hint_semantics(self) -> None:
        original = _note()
        zero = apply_chart_patch(
            [original], QAChartPatch(modifications=[{"index": 0, "d": 0}])
        )[0]
        assert zero.d == 0
        assert zero.techniques == original.techniques
        assert zero.expectedMidi == 45
        moved = apply_chart_patch(
            [original], QAChartPatch(modifications=[{"index": 0, "fret": 7}])
        )[0]
        assert moved.expectedMidi is None
        assert original.expectedMidi == 45

    def test_unchanged_tail_is_preserved_but_edit_requires_heard_audio(self) -> None:
        original = _note(8.5).model_copy(update={"d": 3})
        validate_qa_edit_window([original], [original], 10)
        with pytest.raises(ValueError, match="extends beyond"):
            validate_qa_edit_window(
                [original], [original.model_copy(update={"fret": 7})], 10
            )
        with pytest.raises(ValueError, match="onset is outside"):
            validate_qa_edit_window([], [_note(10)], 10)
        assert process_qa_corrections([_note(10)], 0, 10, 10) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "mode", ["noop", "low", "invalid", "silent", "outside", "zero"]
    )
    async def test_actual_window_loop_preserves_original_annotations(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        path = tmp_path / "audio.wav"
        samples = np.sin(np.arange(16000 * 12) * 0.1) * (
            0.0 if mode == "silent" else 0.2
        )
        sf.write(path, samples, 16000)
        original = [_note(3), _note(9.5)]
        payload = {
            "removed_indices": [],
            "modifications": [],
            "added_notes": [],
            "confidence": 1,
            "reasoning": "fixture",
        }
        if mode == "low":
            payload.update(confidence=0.2, modifications=[{"index": 0, "fret": 7}])
        elif mode == "invalid":
            payload.update(
                removed_indices=[99], modifications=[{"index": 0, "fret": 7}]
            )
        elif mode == "outside":
            payload.update(added_notes=[{"t": 10, "d": 0, "string": 1, "fret": 3}])
        elif mode == "zero":
            payload.update(modifications=[{"index": 0, "d": 0}])

        async def stream():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=json.dumps(payload), reasoning_content=None
                        )
                    )
                ]
            )

        client = MagicMock()
        client.models.list = AsyncMock(return_value=SimpleNamespace(data=[]))
        client.chat.completions.create = AsyncMock(
            side_effect=lambda **kwargs: stream()
        )
        client.close = AsyncMock()
        monkeypatch.setattr(
            "src.agents.multimodal_qa.AsyncOpenAI", lambda **kwargs: client
        )
        events = []

        async def progress(event: str, data: dict) -> None:
            if data.get("phase") == "completed":
                events.append(data)

        result = await perform_qa_pass(
            str(path),
            [note.model_dump() for note in original],
            probe_service=False,
            progress_callback=progress,
        )
        expected = (
            [note.model_copy(update={"d": 0}) for note in original]
            if mode == "zero"
            else original
        )
        assert [NoteEvent.model_validate(note) for note in result] == expected
        assert all(
            event["edit_contract_version"] == QA_EDIT_CONTRACT_VERSION
            for event in events
        )
        client.close.assert_awaited_once()
