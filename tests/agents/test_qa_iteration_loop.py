from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from src.agents.multimodal_qa import QAChartCorrection, perform_qa_pass


def _stream_contents(content):
    """Build a single-chunk chat stream yielding one delta, like llama-server."""

    async def _gen():
        delta = SimpleNamespace(content=content, reasoning_content=None)
        yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

    return _gen()


@pytest.mark.asyncio
@patch("src.agents.multimodal_qa.is_vllm_service_available", new_callable=AsyncMock)
@patch("src.agents.multimodal_qa.AsyncOpenAI")
@patch("src.agents.multimodal_qa.sf.info")
@patch("src.agents.multimodal_qa.sf.read")
async def test_perform_qa_pass(mock_load, mock_info, mock_openai, mock_probe):
    mock_probe.return_value = True
    info_mock = MagicMock()
    info_mock.samplerate = 1000
    info_mock.frames = 20000  # 20 seconds
    mock_info.return_value = info_mock

    mock_load.return_value = (np.full((20000, 1), 0.1, dtype=np.float32), 1000)

    mock_client_instance = MagicMock()
    mock_openai.return_value = mock_client_instance

    stream_content = QAChartCorrection(
        corrections=[
            {"t": 5.0, "d": 0.1, "string": 0, "fret": 0, "expectedMidi": 40.0}
        ],
        confidence=0.9,
        reasoning="Test",
    ).model_dump_json()

    mock_client_instance.chat.completions.create = AsyncMock(
        side_effect=[_stream_contents(stream_content) for _ in range(3)]
    )
    mock_client_instance.close = AsyncMock()

    chart_json = [{"t": 5.0, "d": 0.1, "string": 0, "fret": 0, "expectedMidi": 40.0}]

    corrected_notes = await perform_qa_pass("dummy.wav", chart_json)

    assert mock_client_instance.chat.completions.create.call_count == 3
    assert len(corrected_notes) == 2
    assert corrected_notes[0]["t"] == 5.0
    assert corrected_notes[1]["t"] == 13.0


@pytest.mark.asyncio
@patch("src.agents.multimodal_qa.is_vllm_service_available", new_callable=AsyncMock)
@patch("src.agents.multimodal_qa.AsyncOpenAI")
@patch("src.agents.multimodal_qa.sf.info")
@patch("src.agents.multimodal_qa.sf.read")
async def test_perform_qa_pass_rejects_decimation(
    mock_load, mock_info, mock_openai, mock_probe
):
    mock_probe.return_value = True
    info_mock = MagicMock()
    info_mock.samplerate = 1000
    info_mock.frames = 10000  # 10 seconds, single window
    mock_info.return_value = info_mock

    mock_load.return_value = (np.full((10000, 1), 0.1, dtype=np.float32), 1000)

    mock_client_instance = MagicMock()
    mock_openai.return_value = mock_client_instance

    stream_content = QAChartCorrection(
        corrections=[
            {"t": 5.0, "d": 0.25, "string": 0, "fret": 0, "expectedMidi": 40.0}
        ],
        confidence=0.9,
        reasoning="Only one note.",
    ).model_dump_json()

    mock_client_instance.chat.completions.create = AsyncMock(
        return_value=_stream_contents(stream_content)
    )
    mock_client_instance.close = AsyncMock()

    chart_json = [
        {"t": float(t), "d": 0.25, "string": 1, "fret": 5, "expectedMidi": 50.0}
        for t in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    ]

    corrected_notes = await perform_qa_pass("dummy.wav", chart_json)

    assert len(corrected_notes) == 6


@pytest.mark.asyncio
@patch("src.agents.multimodal_qa.is_vllm_service_available", new_callable=AsyncMock)
async def test_perform_qa_pass_unreachable_fail_open(mock_probe):
    mock_probe.return_value = False
    chart_json = [{"t": 5.0, "d": 0.1, "string": 0, "fret": 0, "expectedMidi": 40.0}]
    corrected_notes = await perform_qa_pass("dummy.wav", chart_json)
    assert corrected_notes == chart_json


@pytest.mark.asyncio
@patch("src.agents.multimodal_qa.is_vllm_service_available", new_callable=AsyncMock)
@patch("src.agents.multimodal_qa.AsyncOpenAI")
@patch("src.agents.multimodal_qa.sf.info")
@patch("src.agents.multimodal_qa.sf.read")
async def test_perform_qa_pass_with_think_blocks(
    mock_load, mock_info, mock_openai, mock_probe
):
    mock_probe.return_value = True
    info_mock = MagicMock()
    info_mock.samplerate = 1000
    info_mock.frames = 10000  # 10 seconds
    mock_info.return_value = info_mock

    mock_load.return_value = (np.full((10000, 1), 0.1, dtype=np.float32), 1000)

    mock_client_instance = MagicMock()
    mock_openai.return_value = mock_client_instance

    json_data = QAChartCorrection(
        corrections=[
            {"t": 5.0, "d": 0.1, "string": 0, "fret": 0, "expectedMidi": 40.0}
        ],
        confidence=0.95,
        reasoning="Thinking reasoning block test",
    ).model_dump_json()

    stream_content = (
        f"<think>Analyzing audio waveform and fret positions...</think>\n{json_data}"
    )

    mock_client_instance.chat.completions.create = AsyncMock(
        return_value=_stream_contents(stream_content)
    )
    mock_client_instance.close = AsyncMock()

    chart_json = [{"t": 5.0, "d": 0.1, "string": 0, "fret": 0, "expectedMidi": 40.0}]

    corrected_notes = await perform_qa_pass("dummy.wav", chart_json)

    assert len(corrected_notes) == 1
    assert corrected_notes[0]["t"] == 5.0


@pytest.mark.asyncio
@patch("src.agents.multimodal_qa.is_vllm_service_available", new_callable=AsyncMock)
@patch("src.agents.multimodal_qa.asyncio.sleep", new_callable=AsyncMock)
@patch("src.agents.multimodal_qa.AsyncOpenAI")
@patch("src.agents.multimodal_qa.sf.info")
@patch("src.agents.multimodal_qa.sf.read")
async def test_perform_qa_pass_with_none_content(
    mock_load, mock_info, mock_openai, mock_sleep, mock_probe
):
    mock_probe.return_value = True
    info_mock = MagicMock()
    info_mock.samplerate = 1000
    info_mock.frames = 10000  # 10 seconds
    mock_info.return_value = info_mock

    mock_load.return_value = (np.full((10000, 1), 0.1, dtype=np.float32), 1000)

    mock_client_instance = MagicMock()
    mock_openai.return_value = mock_client_instance

    mock_client_instance.chat.completions.create = AsyncMock(
        return_value=_stream_contents(None)
    )
    mock_client_instance.close = AsyncMock()

    chart_json = [{"t": 5.0, "d": 0.1, "string": 0, "fret": 0, "expectedMidi": 40.0}]

    corrected_notes = await perform_qa_pass("dummy.wav", chart_json)

    assert len(corrected_notes) == 1
    assert corrected_notes[0]["t"] == 5.0
