from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import wave

import numpy as np
import pytest

from src.agents.gemma_client import GemmaClient, GemmaMultimodalRequest
from src.agents.gemma_runtime import OpenAICompatibleGemmaRuntime
from src.audio.gemma_transport import audio_submission_evidence
from src.models.tab_prediction import TabWindowPrediction


def _wav(frames: int = 160) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as source:
        source.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        source.writeframes(b"\x01\x00" * frames)
    return output.getvalue()


class TestAudioSubmissionEvidence:
    """Separate observable submission identity from model self-report."""

    @pytest.mark.parametrize("raw", [_wav(0), _wav()[:-2]])
    def test_rejects_empty_or_truncated_pcm(self, raw: bytes) -> None:
        with pytest.raises(ValueError):
            audio_submission_evidence(raw)

    def test_identifies_actual_bytes_without_certifying_hearing(self) -> None:
        raw = _wav()
        evidence = audio_submission_evidence(raw)
        assert evidence["wav_sha256"] == hashlib.sha256(raw).hexdigest()
        assert evidence["frames"] == 160
        assert evidence["duration_seconds"] == 0.01
        assert evidence["reception_status"] == "unverified"
        assert evidence["musical_quality_verified"] is False

    @pytest.mark.parametrize("enable_thinking", [None, False, True])
    def test_schema_valid_confidence_one_does_not_certify_audio(
        self, tmp_path: Path, enable_thinking: bool | None
    ) -> None:
        source = tmp_path / "speech.wav"
        source.write_bytes(_wav())
        response = MagicMock()
        response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "notes": [
                                    {
                                        "time_seconds": 0,
                                        "string": 0,
                                        "fret": 0,
                                        "confidence": 1,
                                    }
                                ],
                            }
                        )
                    }
                }
            ],
        }
        with patch("httpx.post", return_value=response) as post, patch(
            "src.agents.gemma_client.load_gemma_audio",
            return_value=np.zeros(160, dtype=np.float32),
        ):
            result = GemmaClient().send(
                GemmaMultimodalRequest(
                    prompt="Listen and correct",
                    audio_path=source,
                    response_schema=TabWindowPrediction,
                    enable_thinking=enable_thinking,
                )
            )
        part = post.call_args.kwargs["json"]["messages"][0]["content"][0]
        raw = base64.b64decode(part["input_audio"]["data"])
        assert result.schema_valid
        assert result.audio_evidence is not None
        assert result.audio_evidence["wav_sha256"] == hashlib.sha256(raw).hexdigest()
        assert result.audio_evidence["submission_status"] == "http_success"
        assert result.audio_evidence["reception_status"] == "unverified"
        assert result.audio_evidence["musical_quality_verified"] is False
        assert result.audio_evidence["requested_thinking"] is enable_thinking
        payload = post.call_args.kwargs["json"]
        if enable_thinking is None:
            assert "chat_template_kwargs" not in payload
        else:
            assert payload["chat_template_kwargs"] == {
                "enable_thinking": enable_thinking
            }

    @pytest.mark.parametrize("enable_thinking", [None, False, True])
    def test_runtime_clears_previous_evidence_before_failed_call(
        self, enable_thinking: bool | None
    ) -> None:
        response = MagicMock()
        response.json.return_value = {"choices": [{"message": {"content": "{}"}}]}
        runtime = OpenAICompatibleGemmaRuntime(
            "http://localhost/v1", "test", enable_thinking=enable_thinking
        )
        with patch("httpx.post", return_value=response) as post, patch(
            "src.agents.gemma_runtime._wav_bytes", return_value=_wav()
        ):
            runtime.predict_tab("unused", "Transcribe")
        assert runtime.last_audio_evidence is not None
        assert runtime.last_audio_evidence["reception_status"] == "unverified"
        assert runtime.last_audio_evidence["requested_thinking"] is enable_thinking
        payload = post.call_args.kwargs["json"]
        if enable_thinking is None:
            assert "chat_template_kwargs" not in payload
        else:
            assert payload["chat_template_kwargs"] == {
                "enable_thinking": enable_thinking
            }
        with patch("src.agents.gemma_runtime._wav_bytes", side_effect=OSError):
            with pytest.raises(OSError):
                runtime.predict_tab("missing", "Transcribe")
        assert runtime.last_audio_evidence is None
