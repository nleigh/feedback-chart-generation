"""Unit tests for src/agents/gemma_client.py."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.agents.gemma_client import (
    GemmaClient,
    GemmaMultimodalRequest,
)
from src.models.tab_prediction import TabWindowPrediction


class TestGemmaClient:
    """Test suite for unified GemmaMultimodalClient."""

    def test_request_validation_missing_media_fails(self) -> None:
        req = GemmaMultimodalRequest(
            prompt="Transcribe tab",
            audio_path="non_existent_audio.wav",
        )
        with pytest.raises(FileNotFoundError):
            req.validate_media()

    def test_payload_builder_places_media_before_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dummy_img = Path(tmp) / "test.png"
            dummy_img.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

            req = GemmaMultimodalRequest(
                prompt="Transcribe guitar",
                image_path=dummy_img,
                response_schema=TabWindowPrediction,
            )
            req.validate_media()

            client = GemmaClient(backend="vllm", model="google/gemma-4-12b-it")
            payload = client._build_payload(req)

            content = payload["messages"][0]["content"]
            assert len(content) == 2
            assert content[0]["type"] == "image_url"
            assert content[1]["type"] == "text"
            assert content[1]["text"] == "Transcribe guitar"
            assert "response_format" in payload

    @patch("httpx.post")
    def test_send_structured_output_success(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "schema_version": "1.0",
                                "tuning": [40, 45, 50, 55, 59, 64],
                                "notes": [
                                    {"time_seconds": 0.5, "string": 0, "fret": 2}
                                ],
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 128, "completion_tokens": 32},
        }
        mock_post.return_value = mock_resp

        client = GemmaClient(backend="llama_cpp", model="google/gemma-4-12b-it")
        req = GemmaMultimodalRequest(
            prompt="Predict tab",
            response_schema=TabWindowPrediction,
        )
        response = client.send(req)

        assert response.backend == "llama_cpp"
        assert response.schema_valid is True
        assert isinstance(response.parsed, TabWindowPrediction)
        assert len(response.parsed.notes) == 1
        assert response.parsed.notes[0].fret == 2
        assert response.prompt_tokens == 128
        assert response.completion_tokens == 32

    @patch("httpx.post")
    def test_send_backend_failure_raises_gemma_backend_error(
        self, mock_post: MagicMock
    ) -> None:
        from src.agents.gemma_client import GemmaBackendError

        mock_post.side_effect = httpx.ConnectError("Connection refused")

        client = GemmaClient(backend="vllm", model="google/gemma-4-12b-it")
        req = GemmaMultimodalRequest(
            prompt="Predict tab",
            response_schema=TabWindowPrediction,
        )
        with pytest.raises(GemmaBackendError) as exc_info:
            client.send(req)

        assert "request failed" in str(exc_info.value)
