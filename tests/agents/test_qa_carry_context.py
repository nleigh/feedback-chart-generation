from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import soundfile as sf

from src.agents.multimodal_qa import (
    QA_CONTEXT_CONTRACT_VERSION,
    extract_carry_in_context,
    extract_local_chart,
    perform_qa_pass,
)
from src.models.chart import NoteEvent


class TestQACarryContext:
    """Keep pre-window sustains separate from editable onset identities."""

    def test_context_boundaries_and_metadata(self) -> None:
        notes = [
            NoteEvent(
                t=7.5, d=10, string=0, fret=5, chord_id=3, techniques=["vibrato"]
            ),
            NoteEvent(t=7, d=1, string=1, fret=2),
            NoteEvent(t=8, d=0.5, string=2, fret=3),
            NoteEvent(t=7.9, d=0, string=3, fret=4),
        ]
        context = extract_carry_in_context(notes, 8, 12)
        assert len(context) == 1
        entry = context[0]
        assert entry["read_only"] is True
        assert "index" not in entry
        assert entry["source_note_index"] == 0
        assert entry["source_time"] == 7.5
        assert entry["source_duration"] == 10
        assert entry["clipped_note"]["t"] == 0
        assert entry["clipped_note"]["d"] == 4
        assert entry["clipped_note"]["chord_id"] == 3
        assert entry["clipped_note"]["techniques"] == ["vibrato"]
        entry["clipped_note"]["techniques"].append("accent")
        assert notes[0].techniques == ["vibrato"]
        editable = extract_local_chart(notes, 8, 12)
        assert len(editable) == 1 and editable[0].string == 2

    @pytest.mark.parametrize(
        "start,end", [(-1, 1), (1, 1), (2, 1), (float("nan"), 2), (0, float("inf"))]
    )
    def test_invalid_context_window_rejected(self, start: float, end: float) -> None:
        with pytest.raises(ValueError, match="context window"):
            extract_carry_in_context([], start, end)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["conflict", "after_sustain", "noop"])
    async def test_carry_context_prevents_global_rollback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        path = tmp_path / "audio.wav"
        sf.write(path, np.sin(np.arange(16000 * 12) * 0.1) * 0.2, 16000)
        chart = [
            {"t": 3, "d": 0.2, "string": 2, "fret": 5},
            {"t": 7.5, "d": 3, "string": 0, "fret": 5, "techniques": ["vibrato"]},
            {"t": 10.75, "d": 0.2, "string": 1, "fret": 3},
        ]
        payloads = [
            {"modifications": [{"index": 0, "fret": 7}], "confidence": 1},
            {"added_notes": [], "confidence": 1},
        ]
        if mode != "noop":
            payloads[1]["added_notes"] = [
                {
                    "t": 1.5 if mode == "conflict" else 2.5,
                    "d": 0.1,
                    "string": 0,
                    "fret": 12,
                }
            ]

        async def stream(payload: dict):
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
            side_effect=[stream(payload) for payload in payloads]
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
            str(path), chart, probe_service=False, progress_callback=progress
        )
        assert result[0]["fret"] == 7
        assert len(result) == (4 if mode == "after_sustain" else 3)
        assert sum(note["t"] == 7.5 for note in result) == 1
        assert next(note for note in result if note["t"] == 7.5)["d"] == 3
        assert [event["carry_in_notes"] for event in events] == [0, 1]
        assert all(
            event["context_contract_version"] == QA_CONTEXT_CONTRACT_VERSION
            for event in events
        )
        if mode == "conflict":
            assert events[1]["correction_status"] == "rejected"
            assert "Conflicting notes on string 0" in events[1]["edit_validation_error"]
        calls = client.chat.completions.create.await_args_list
        messages = calls[1].kwargs["messages"]
        assert "JSON PATCH" in messages[0]["content"]
        text = messages[1]["content"][1]["text"]
        assert "Window duration: 4 seconds" in text
        assert '"source_time": 7.5' in text
        assert '"source_note_index": 1' in text
        assert "read-only" in messages[0]["content"]
        client.close.assert_awaited_once()
