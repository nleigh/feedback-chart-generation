"""Backend-neutral typed Gemma client supporting Transformers, vLLM, and llama.cpp."""

from __future__ import annotations

import base64
from pathlib import Path
import time
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.audio.gemma_preprocessing import (
    load_gemma_audio,
    PREPROCESSING_CONTRACT_VERSION,
)
from src.audio.gemma_transport import audio_submission_evidence, prepared_audio_wav
from src.agents.gemma_options import thinking_options


class GemmaBackendError(RuntimeError):
    """Raised when the Gemma backend endpoint encounters a communication or protocol error."""


class GemmaMultimodalRequest(BaseModel):
    """Normalized multimodal request across all Gemma backends."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    prompt: str = Field(..., description="User prompt instruction.")
    audio_path: str | Path | None = Field(
        default=None, description="Path to audio file."
    )
    image_path: str | Path | None = Field(
        default=None, description="Path to image file."
    )
    response_schema: type[BaseModel] | None = Field(
        default=None, description="Optional Pydantic schema for structured output."
    )
    temperature: float = Field(default=0.0, description="Sampling temperature.")
    max_tokens: int = Field(default=2048, description="Maximum output tokens.")
    enable_thinking: bool | None = Field(
        default=None,
        strict=True,
        description="Explicit template mode; None uses server defaults.",
    )

    def validate_media(self) -> None:
        """Validate existence and formats of media attachments."""
        if self.audio_path is not None:
            p = Path(self.audio_path)
            if not p.exists():
                raise FileNotFoundError(f"Audio file not found: {p}")
        if self.image_path is not None:
            p = Path(self.image_path)
            if not p.exists():
                raise FileNotFoundError(f"Image file not found: {p}")


class GemmaMultimodalResponse(BaseModel):
    """Normalized response capturing metadata, latency, VRAM, and tokens."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    content: str = Field(..., description="Raw text response.")
    parsed: Any | None = Field(default=None, description="Parsed structured data.")
    backend: Literal["transformers", "vllm", "llama_cpp"] = Field(
        ..., description="Execution backend."
    )
    model: str = Field(..., description="Model identifier.")
    quantization: str | None = Field(
        default=None, description="Quantization format if known."
    )
    latency_ms: float = Field(..., description="End-to-end request latency in ms.")
    peak_vram_mb: float | None = Field(
        default=None, description="Peak VRAM recorded in MB."
    )
    prompt_tokens: int | None = Field(default=None, description="Input prompt tokens.")
    completion_tokens: int | None = Field(default=None, description="Generated tokens.")
    schema_valid: bool = Field(
        default=True, description="Whether parsed payload matches response schema."
    )
    audio_evidence: dict[str, Any] | None = Field(
        default=None, description="Submission identity; reception remains unverified."
    )


class GemmaClient:
    """Unified client for dispatching multimodal requests across Gemma backends."""

    def __init__(
        self,
        backend: Literal["transformers", "vllm", "llama_cpp"] = "vllm",
        model: str = "google/gemma-4-12b-it",
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "local",
        quantization: str | None = "4bit_nf4",
        timeout_seconds: float = 120.0,
    ) -> None:
        self.backend = backend
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.quantization = quantization
        self.timeout_seconds = timeout_seconds

    def _build_payload(self, request: GemmaMultimodalRequest) -> dict[str, Any]:
        """Build OpenAI-compatible chat payload with media placed before text."""
        content_items: list[dict[str, Any]] = []

        if request.audio_path is not None:
            samples = load_gemma_audio(request.audio_path)
            audio_b64 = base64.b64encode(prepared_audio_wav(samples)).decode("ascii")
            content_items.append(
                {
                    "type": "input_audio",
                    "input_audio": {"data": audio_b64, "format": "wav"},
                }
            )

        if request.image_path is not None:
            img_bytes = Path(request.image_path).read_bytes()
            img_b64 = base64.b64encode(img_bytes).decode("ascii")
            content_items.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                }
            )

        # Place text instruction after media inputs
        content_items.append({"type": "text", "text": request.prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content_items}],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            **thinking_options(request.enable_thinking),
        }

        if request.response_schema is not None:
            schema = request.response_schema.model_json_schema()
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "structured_output", "schema": schema},
            }

        return payload

    def send(self, request: GemmaMultimodalRequest) -> GemmaMultimodalResponse:
        """Validate media and execute normalized request against configured backend."""
        request.validate_media()
        payload = self._build_payload(request)
        evidence = next(
            (
                audio_submission_evidence(
                    base64.b64decode(part["input_audio"]["data"], validate=True)
                )
                for part in payload["messages"][0]["content"]
                if part["type"] == "input_audio"
            ),
            None,
        )

        t0 = time.perf_counter()
        try:
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            raw_text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
        except Exception as exc:
            raise GemmaBackendError(
                f"Gemma backend '{self.backend}' request failed: {exc}"
            ) from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if evidence is not None:
            evidence["submission_status"] = "http_success"
            evidence["requested_thinking"] = request.enable_thinking
            evidence["preprocessing_contract_version"] = PREPROCESSING_CONTRACT_VERSION

        parsed: Any | None = None
        schema_valid = True

        if request.response_schema is not None:
            try:
                parsed = request.response_schema.model_validate_json(raw_text)
            except Exception:
                schema_valid = False

        return GemmaMultimodalResponse(
            content=raw_text,
            parsed=parsed,
            backend=self.backend,
            model=self.model,
            quantization=self.quantization,
            latency_ms=round(latency_ms, 2),
            peak_vram_mb=None,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            schema_valid=schema_valid,
            audio_evidence=evidence,
        )
