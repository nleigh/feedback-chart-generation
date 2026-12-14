from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import soundfile as sf

from src.agents.multimodal_qa import parse_qa_output, perform_qa_pass
from src.models.chart import (
    NoteEvent,
    QAChartCorrection,
    QAChartPatch,
    QA_CONFIDENCE_CONTRACT_VERSION,
)
from src.pipeline.gemma_corrector import GemmaCorrector


class TestQAConfidenceAdmission:
    """Only explicit, validated numeric confidence can pass the edit gate."""

    @pytest.mark.parametrize("kind", ["patch", "full"])
    @pytest.mark.parametrize(
        "value", [True, "0.99", -1, 1.5, float("nan"), float("inf"), 10**400]
    )
    def test_parser_rejects_malformed_confidence(
        self, kind: str, value: object
    ) -> None:
        payload = {
            "added_notes" if kind == "patch" else "corrections": [],
            "confidence": value,
        }
        with pytest.raises(ValueError):
            parse_qa_output(json.dumps(payload))

    @pytest.mark.parametrize(
        "payload",
        [
            {"added_notes": []},
            {"corrections": []},
            [],
            {"t": 1, "string": 0, "fret": 3},
        ],
    )
    def test_missing_confidence_is_unavailable(self, payload: object) -> None:
        assert parse_qa_output(json.dumps(payload)).confidence is None

    @pytest.mark.parametrize("value", [None, float("nan"), True, 1.5])
    def test_direct_gate_revalidates_mutated_models(self, value: object) -> None:
        original = [NoteEvent(t=1, string=0, fret=3)]
        response = QAChartCorrection(
            corrections=[NoteEvent(t=1, string=0, fret=7)],
            confidence=0.99,
            reasoning="fixture",
        )
        response = response.model_copy(update={"confidence": value})
        result = GemmaCorrector(enabled=True, confidence_threshold=0).apply_corrections(
            original, response
        )
        assert result.notes == original
        assert result.is_modified is False
        assert result.decisions[0].status == "rejected"

    @pytest.mark.parametrize("model", [QAChartCorrection, QAChartPatch])
    def test_explicit_zero_remains_distinct(self, model: type) -> None:
        data = {"confidence": 0, "reasoning": "fixture"}
        if model is QAChartCorrection:
            data["corrections"] = []
        assert model.model_validate(data).confidence == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", ["patch", "full"])
    @pytest.mark.parametrize(
        "value,expected", [(None, 3), (True, 3), (1.5, 3), (0.9, 7)]
    )
    async def test_actual_loop_never_promotes_missing_or_invalid_confidence(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        kind: str,
        value: object,
        expected: int,
    ) -> None:
        path = tmp_path / "audio.wav"
        sf.write(path, np.sin(np.arange(16000 * 2) * 0.1) * 0.2, 16000)
        original = [{"t": 0.5, "d": 0.2, "string": 0, "fret": 3}]
        payload = (
            {"modifications": [{"index": 0, "fret": 7}]}
            if kind == "patch"
            else {"corrections": [{**original[0], "fret": 7}]}
        )
        if value is not None:
            payload["confidence"] = value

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
            original,
            probe_service=False,
            confidence_threshold=0,
            progress_callback=progress,
        )
        assert result[0]["fret"] == expected
        assert (
            events[0]["confidence_contract_version"] == QA_CONFIDENCE_CONTRACT_VERSION
        )
        assert events[0]["correction_status"] == (
            "accepted" if expected == 7 else "rejected"
        )
        if expected == 3:
            assert events[0]["confidence"] is None
        client.close.assert_awaited_once()
