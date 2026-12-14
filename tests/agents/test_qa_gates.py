from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

from src.agents.multimodal_qa import perform_qa_pass, qa_token_budget
from src.agents import multimodal_qa


def _write_wav(path: Path, amplitude: float, seconds: float = 12.0) -> str:
    sample_rate = 22050
    frames = int(sample_rate * seconds)
    if amplitude == 0.0:
        data = np.zeros((frames, 1), dtype=np.float32)
    else:
        tone = amplitude * np.sin(2 * np.pi * 440 * np.arange(frames) / sample_rate)
        data = tone.astype(np.float32).reshape(-1, 1)
    sf.write(str(path), data, sample_rate)
    return str(path)


def _stream_contents(*contents: str | None):
    """Build a chat stream yielding one delta chunk per content string."""

    async def _gen():
        for content in contents:
            delta = SimpleNamespace(content=content, reasoning_content=None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

    return _gen()


def _mock_client(*contents: str) -> MagicMock:
    streams = [_stream_contents(content) for content in contents]
    client = MagicMock()
    client.models.list = AsyncMock(return_value=SimpleNamespace(data=[]))
    client.chat.completions.create = AsyncMock(side_effect=streams)
    client.close = AsyncMock()
    return client


def _correction_payload(n: int, confidence: float = 0.9) -> str:
    notes = [
        {"t": round(i * 0.3, 2), "d": 0.25, "string": 1, "fret": 5} for i in range(n)
    ]
    return json.dumps(
        {"corrections": notes, "confidence": confidence, "reasoning": "test"}
    )


class TestPerformQaPassGates:
    @pytest.mark.asyncio
    async def test_cross_window_conflict_reverts_the_merged_edit(
        self, tmp_path: Path
    ) -> None:
        audio_path = _write_wav(tmp_path / "tone.wav", 0.5)
        chart = [{"t": 7.5, "d": 1.5, "string": 1, "fret": 5}]
        first = json.dumps(
            {
                "removed_indices": [],
                "modifications": [{"index": 0, "d": 2.0}],
                "added_notes": [],
                "confidence": 0.9,
            }
        )
        second = json.dumps(
            {
                "removed_indices": [],
                "modifications": [],
                "added_notes": [{"t": 1.25, "d": 0.25, "string": 1, "fret": 7}],
                "confidence": 0.9,
            }
        )
        client = _mock_client(first, second)
        with patch("src.agents.multimodal_qa.AsyncOpenAI", return_value=client):
            result = await perform_qa_pass(
                audio_path, chart, probe_service=False, base_url="http://127.0.0.1:9/v1"
            )
        assert result == chart

    @pytest.mark.asyncio
    @pytest.mark.parametrize("added_string,expected_count", [(1, 1), (2, 2)])
    async def test_string_conflict_guard_preserves_local_chart(
        self, tmp_path: Path, added_string: int, expected_count: int
    ) -> None:
        audio_path = _write_wav(tmp_path / "tone.wav", 0.5, seconds=5.0)
        chart = [{"t": 1.0, "d": 0.5, "string": 1, "fret": 5}]
        payload = json.dumps(
            {
                "removed_indices": [],
                "modifications": [],
                "added_notes": [
                    {"t": 1.25, "d": 0.25, "string": added_string, "fret": 7}
                ],
                "confidence": 0.99,
                "reasoning": "Add note",
            }
        )
        client = _mock_client(payload)
        with patch("src.agents.multimodal_qa.AsyncOpenAI", return_value=client):
            result = await perform_qa_pass(
                audio_path, chart, probe_service=False, base_url="http://127.0.0.1:9/v1"
            )
        assert len(result) == expected_count
        assert result[0]["t"] == 1.0
        assert result[0]["fret"] == 5
        assert result[0]["d"] == 0.5

    @pytest.mark.asyncio
    async def test_silent_windows_skip_llm(self, tmp_path: Path) -> None:
        audio_path = _write_wav(tmp_path / "silent.wav", 0.0)
        chart = [
            {"t": 1.0, "d": 0.25, "string": 1, "fret": 5},
            {"t": 2.0, "d": 0.25, "string": 2, "fret": 7},
        ]
        events: list[dict[str, Any]] = []

        async def callback(event_type: str, data: dict[str, object]) -> None:
            events.append({"type": event_type, **data})

        client = _mock_client()
        with patch("src.agents.multimodal_qa.AsyncOpenAI", return_value=client):
            result = await perform_qa_pass(
                audio_path,
                chart,
                probe_service=False,
                base_url="http://127.0.0.1:9/v1",
                progress_callback=callback,
            )

        client.chat.completions.create.assert_not_called()
        assert [n["t"] for n in result] == [1.0, 2.0]
        completed = [e for e in events if e.get("phase") == "completed"]
        assert completed and all(e["skipped_silent"] is True for e in completed)

    @pytest.mark.asyncio
    async def test_inflation_guard_keeps_local_chart(self, tmp_path: Path) -> None:
        audio_path = _write_wav(tmp_path / "tone.wav", 0.5)
        chart = [{"t": float(i), "d": 0.25, "string": 1, "fret": 5} for i in range(6)]
        events: list[dict[str, Any]] = []

        async def callback(event_type: str, data: dict[str, object]) -> None:
            events.append({"type": event_type, **data})

        client = _mock_client(
            _correction_payload(30), _correction_payload(0, confidence=0.5)
        )
        with patch("src.agents.multimodal_qa.AsyncOpenAI", return_value=client):
            result = await perform_qa_pass(
                audio_path,
                chart,
                probe_service=False,
                base_url="http://127.0.0.1:9/v1",
                progress_callback=callback,
            )

        assert [n["t"] for n in result] == [float(i) for i in range(6)]
        completed = [e for e in events if e.get("phase") == "completed"]
        assert completed[0]["confidence"] is None
        assert completed[0]["skipped_silent"] is False
        first_call = client.chat.completions.create.await_args_list[0]
        assert first_call.kwargs["max_tokens"] == qa_token_budget(6)
        assert first_call.kwargs["stream"] is True


class TestQaTokenBudgets:
    def test_sparse_window_small_budget(self) -> None:
        assert qa_token_budget(0) == 1024

    def test_budget_scales_with_density(self) -> None:
        assert qa_token_budget(8) == 2048
        assert qa_token_budget(30) == 4864

    def test_budget_capped(self) -> None:
        assert qa_token_budget(200) == 8192

    @pytest.mark.asyncio
    async def test_prose_stream_aborted_early(self, tmp_path: Path) -> None:
        from src.agents.multimodal_qa import _consume_qa_stream

        async def _ramble():
            for _ in range(50):
                delta = SimpleNamespace(
                    content="This is analysis prose without any structure. ",
                    reasoning_content=None,
                )
                yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

        content, reasoning, aborted = await _consume_qa_stream(_ramble(), 500)
        assert aborted is True
        assert "{" not in content + reasoning

    @pytest.mark.asyncio
    async def test_abort_disabled_with_none_budget(self) -> None:
        from src.agents.multimodal_qa import _consume_qa_stream

        async def _ramble():
            for _ in range(50):
                delta = SimpleNamespace(
                    content="This is analysis prose without any structure. ",
                    reasoning_content=None,
                )
                yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

        content, _, aborted = await _consume_qa_stream(_ramble(), None)
        assert aborted is False
        assert len(content) > 2000

    @pytest.mark.asyncio
    async def test_late_json_completes_stream(self, tmp_path: Path) -> None:
        from src.agents.multimodal_qa import _consume_qa_stream

        payload = _correction_payload(1)

        async def _think_then_answer():
            delta = SimpleNamespace(content="Brief thought. ", reasoning_content=None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])
            delta = SimpleNamespace(content=payload, reasoning_content=None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

        content, _, aborted = await _consume_qa_stream(_think_then_answer(), 500)
        assert aborted is False
        assert payload in content

    @pytest.mark.asyncio
    async def test_nudge_retry_after_thinking_cutoff(self, tmp_path: Path) -> None:
        prose = (
            "The user wants me to analyze the chart. The audio starts "
            "with notes on the G string. Index 0 looks correct."
        )
        assert "{" not in prose and "[" not in prose
        audio_path = _write_wav(tmp_path / "tone.wav", 0.5, seconds=5.0)
        chart = [{"t": 1.0, "d": 0.25, "string": 1, "fret": 5}]
        client = _mock_client(prose, _correction_payload(1))
        with patch("src.agents.multimodal_qa.AsyncOpenAI", return_value=client):
            result = await perform_qa_pass(
                audio_path,
                chart,
                probe_service=False,
                base_url="http://127.0.0.1:9/v1",
            )
        calls = client.chat.completions.create.await_args_list
        assert len(calls) == 2
        nudge_messages = calls[1].kwargs["messages"]
        assert "cut off" in nudge_messages[-1]["content"]
        assert [n["t"] for n in result] == [0.0]


class TestQaGrammarDispatch:
    def _llama_client(self, *contents: str, fail_first: Exception | None = None):
        async def _gen(text: str):
            delta = SimpleNamespace(content=text, reasoning_content=None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

        client = MagicMock()
        client.models.list = AsyncMock(
            return_value=SimpleNamespace(
                data=[SimpleNamespace(id="m", owned_by="llamacpp")]
            )
        )
        effects: list = []
        if fail_first is not None:
            effects.append(fail_first)
        effects.extend(_gen(c) for c in contents)
        client.chat.completions.create = AsyncMock(side_effect=effects)
        client.close = AsyncMock()
        return client

    @pytest.mark.asyncio
    async def test_grammar_sent_to_llamacpp(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr(multimodal_qa, "_GRAMMAR_DISABLED", False)
        audio_path = _write_wav(tmp_path / "tone.wav", 0.5, seconds=5.0)
        chart = [{"t": 1.0, "d": 0.25, "string": 1, "fret": 5}]
        client = self._llama_client(_correction_payload(1))
        with patch("src.agents.multimodal_qa.AsyncOpenAI", return_value=client):
            result = await perform_qa_pass(
                audio_path,
                chart,
                probe_service=False,
                base_url="http://127.0.0.1:9/v1",
            )
        extra = client.chat.completions.create.await_args_list[0].kwargs["extra_body"]
        assert "grammar" in extra and "removed_indices" in extra["grammar"]
        assert [n["t"] for n in result] == [0.0]

    @pytest.mark.asyncio
    async def test_grammar_rejection_falls_back(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import httpx
        import openai

        monkeypatch.setattr(multimodal_qa, "_GRAMMAR_DISABLED", False)
        audio_path = _write_wav(tmp_path / "tone.wav", 0.5, seconds=5.0)
        chart = [{"t": 1.0, "d": 0.25, "string": 1, "fret": 5}]
        failure = openai.BadRequestError(
            "Unknown parameter: grammar",
            response=httpx.Response(
                400, request=httpx.Request("POST", "http://127.0.0.1:9/v1")
            ),
            body=None,
        )
        client = self._llama_client(_correction_payload(1), fail_first=failure)
        with patch("src.agents.multimodal_qa.AsyncOpenAI", return_value=client):
            result = await perform_qa_pass(
                audio_path,
                chart,
                probe_service=False,
                base_url="http://127.0.0.1:9/v1",
            )
        calls = client.chat.completions.create.await_args_list
        assert len(calls) == 2
        assert "grammar" in calls[0].kwargs["extra_body"]
        assert "grammar" not in calls[1].kwargs["extra_body"]
        assert [n["t"] for n in result] == [0.0]
        assert multimodal_qa._GRAMMAR_DISABLED is True
