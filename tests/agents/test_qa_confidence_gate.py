"""Exercise the confidence gate through the actual async QA window loop."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.agents.multimodal_qa import _consume_qa_stream, perform_qa_pass
from src.models.chart import QAChartCorrection


class TestQAConfidenceGate:
    """Confidence is checked before model edits enter trusted window merging."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("enable_thinking", [None, False, True])
    @pytest.mark.parametrize(
        "confidence,expected_fret,status",
        [(0.84, 5, "rejected"), (0.85, 6, "accepted"), (0.99, 6, "accepted")],
    )
    async def test_window_gate_and_telemetry(
        self, monkeypatch, confidence, expected_fret, status, enable_thinking
    ):
        original = [{"t": 3.0, "d": 0.2, "string": 0, "fret": 5, "expectedMidi": 45}]
        response = QAChartCorrection(
            corrections=[
                {"t": 3.0, "d": 0.2, "string": 0, "fret": 6, "expectedMidi": 46}
            ],
            confidence=confidence,
            reasoning="fixture",
        )

        async def stream():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=response.model_dump_json(), reasoning_content=None
                        )
                    )
                ]
            )

        client = MagicMock()
        client.models.list = AsyncMock(return_value=SimpleNamespace(data=[]))
        client.chat.completions.create = AsyncMock(side_effect=lambda **kw: stream())
        client.close = AsyncMock()
        monkeypatch.setattr("src.agents.multimodal_qa.AsyncOpenAI", lambda **kw: client)
        monkeypatch.setattr(
            "src.agents.multimodal_qa.sf.info",
            lambda *a: SimpleNamespace(samplerate=1000, frames=10000),
        )
        monkeypatch.setattr(
            "src.agents.multimodal_qa.sf.read",
            lambda *a, **kw: (np.full((10000, 1), 0.1, dtype=np.float32), 1000),
        )
        events = []

        async def progress(event, payload):
            events.append((event, payload))

        result = await perform_qa_pass(
            "fixture.wav",
            original,
            probe_service=False,
            progress_callback=progress,
            enable_thinking=enable_thinking,
        )
        assert result[0]["fret"] == expected_fret
        completed = [
            payload
            for event, payload in events
            if event == "qa_window" and payload.get("phase") == "completed"
        ]
        assert completed[0]["correction_status"] == status
        assert completed[0]["confidence_threshold"] == 0.85
        assert completed[0]["audio_evidence"]["reception_status"] == "unverified"
        assert completed[0]["audio_evidence"]["musical_quality_verified"] is False
        assert completed[0]["audio_evidence"]["submission_status"] == "attempted"
        assert completed[0]["audio_evidence"]["requested_thinking"] is enable_thinking
        extra = client.chat.completions.create.call_args.kwargs["extra_body"]
        if enable_thinking is None:
            assert "chat_template_kwargs" not in extra
        else:
            assert extra["chat_template_kwargs"] == {"enable_thinking": enable_thinking}
        client.close.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("threshold", [float("nan"), float("inf"), -0.1, 1.1, True])
    async def test_invalid_threshold_fails_before_service(self, threshold):
        with pytest.raises(ValueError, match="confidence threshold"):
            await perform_qa_pass("absent.wav", [], confidence_threshold=threshold)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["abort", "failure", "cancel"])
    async def test_stream_iterator_and_response_close(self, mode):
        closed = []

        class Stream:
            def __aiter__(self):
                return self.iterate()

            async def iterate(self):
                try:
                    if mode == "failure":
                        raise RuntimeError("stream failure")
                    if mode == "cancel":
                        raise asyncio.CancelledError()
                    yield SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(
                                    content="prose without JSON", reasoning_content=None
                                )
                            )
                        ]
                    )
                finally:
                    closed.append("iterator")

            async def close(self):
                closed.append("response")

        if mode == "abort":
            assert (await _consume_qa_stream(Stream(), 1))[2]
        else:
            with pytest.raises(
                RuntimeError if mode == "failure" else asyncio.CancelledError
            ):
                await _consume_qa_stream(Stream(), 1)
        assert closed == ["iterator", "response"]
