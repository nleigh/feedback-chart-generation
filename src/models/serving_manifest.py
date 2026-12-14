"""Pydantic data models for Gemma serving manifests and qualification."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class GemmaServingManifest(BaseModel):
    """Manifest specifying pinned Gemma model, adapter, runtime, and quantization limits."""

    manifest_version: str = Field(
        "1.0.0", description="Serving manifest schema version"
    )
    base_model: str = Field(..., description="Base model repository or path")
    base_model_hash: str = Field(
        ...,
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 hash of base model weights",
    )
    adapter_path: str = Field(..., description="Path to trained LoRA adapter weights")
    adapter_hash: str = Field(
        ...,
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 hash of adapter checkpoint",
    )
    runtime: Literal["transformers", "vllm", "llama_cpp"] = Field(
        ..., description="Serving runtime backend"
    )
    quantization: Literal["bf16", "fp8", "q8_0", "nvfp4"] = Field(
        ..., description="Quantization mode"
    )
    context_limit: int = Field(8192, ge=1, description="Maximum context length")
    max_audio_duration_sec: float = Field(
        30.0, gt=0.0, description="Max audio slice duration"
    )
    prompt_schema_version: str = Field(
        "1.0.0", description="Prompt format schema version"
    )
    deterministic_tolerance: float = Field(
        1e-4, gt=0.0, description="Maximum allowed token logit deviation"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "manifest_version": "1.0.0",
                "base_model": "google/gemma-4-12b-it",
                "base_model_hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                "adapter_path": "checkpoints/gemma_lora_best",
                "adapter_hash": "a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0",
                "runtime": "vllm",
                "quantization": "bf16",
                "context_limit": 8192,
                "max_audio_duration_sec": 30.0,
                "prompt_schema_version": "1.0.0",
                "deterministic_tolerance": 1e-4,
            }
        }
    )
