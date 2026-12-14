from __future__ import annotations

import base64
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Protocol

import httpx

from src.audio.gemma_preprocessing import (
    load_gemma_audio,
    PREPROCESSING_CONTRACT_VERSION,
)
from src.audio.gemma_transport import audio_submission_evidence, prepared_audio_wav
from src.agents.gemma_options import thinking_options
from src.models.tab_prediction import TabWindowPrediction


@dataclass(frozen=True)
class GemmaModelCapability:
    """Capabilities that determine whether a model can join an experiment."""

    model_id: str
    audio: bool
    image: bool
    trainable_on_32gb: bool


GEMMA_CANDIDATES = (
    GemmaModelCapability("google/gemma-4-e4b-it", True, True, True),
    GemmaModelCapability("google/gemma-4-12b-it", True, True, True),
    GemmaModelCapability("google/gemma-4-31b-it", False, True, False),
)


class GemmaRuntime(Protocol):
    """Backend-neutral interface used by evaluation and pipeline code."""

    def predict_tab(self, audio_path: str | Path, prompt: str) -> TabWindowPrediction:
        """Predict structured tablature for one audio window."""


def _wav_bytes(audio_path: str | Path) -> bytes:
    return prepared_audio_wav(load_gemma_audio(audio_path))


class OpenAICompatibleGemmaRuntime:
    """Call NInfer, llama.cpp, or another OpenAI-compatible local server."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "local",
        timeout_seconds: float = 180.0,
        enable_thinking: bool | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.last_audio_evidence: dict[str, Any] | None = None
        thinking_options(enable_thinking)
        self.enable_thinking = enable_thinking

    def predict_tab(self, audio_path: str | Path, prompt: str) -> TabWindowPrediction:
        """Send audio and validate the returned JSON against the tab schema."""
        self.last_audio_evidence = None
        wav_bytes = _wav_bytes(audio_path)
        evidence = audio_submission_evidence(wav_bytes)
        evidence["preprocessing_contract_version"] = PREPROCESSING_CONTRACT_VERSION
        evidence["requested_thinking"] = self.enable_thinking
        encoded = base64.b64encode(wav_bytes).decode("ascii")
        schema = TabWindowPrediction.model_json_schema()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "input_audio",
                            "input_audio": {"data": encoded, "format": "wav"},
                        },
                    ],
                }
            ],
            "temperature": 0,
            **thinking_options(self.enable_thinking),
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "tab_window", "schema": schema},
            },
        }
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        evidence["submission_status"] = "http_success"
        self.last_audio_evidence = evidence
        content = response.json()["choices"][0]["message"]["content"]
        if isinstance(content, str):
            return TabWindowPrediction.model_validate_json(content)
        return TabWindowPrediction.model_validate(content)


def load_runtime_config(path: str | Path) -> OpenAICompatibleGemmaRuntime:
    """Construct a local runtime from a small JSON configuration file."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    return OpenAICompatibleGemmaRuntime(
        base_url=config["base_url"],
        model=config["model"],
        api_key=config.get("api_key", "local"),
        timeout_seconds=float(config.get("timeout_seconds", 180.0)),
        enable_thinking=config.get("enable_thinking"),
    )
