"""Provider-agnostic cloud Frontier QA configuration and adapter helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.config import get_env


@dataclass(frozen=True)
class FrontierQAConfig:
    """Resolved provider endpoint, model, and API credentials for Frontier QA."""

    provider: str
    model: str
    api_base: str
    api_key: str
    supports_audio: bool = True
    supports_vision: bool = True

    def safe_summary(self) -> dict[str, Any]:
        """Return a redacted summary safe for logs and QA manifests."""
        return {
            "provider": self.provider,
            "model": self.model,
            "api_base": self.api_base,
            "api_key_present": bool(self.api_key),
            "supports_audio": self.supports_audio,
            "supports_vision": self.supports_vision,
        }


_PROVIDER_DEFAULTS: dict[str, dict[str, Any]] = {
    "gemini": {
        "env_key": "GEMINI_API_KEY",
        "model_env": "GEMINI_QA_MODEL",
        "default_model": "gemini-2.5-pro",
        "api_base": "https://generativelanguage.googleapis.com/v1beta/openai",
        "supports_audio": True,
        "supports_vision": True,
    },
    "openai": {
        "env_key": "OPENAI_API_KEY",
        "model_env": "OPENAI_QA_MODEL",
        "default_model": "gpt-4.1",
        "api_base": "https://api.openai.com/v1",
        "supports_audio": True,
        "supports_vision": True,
    },
    "anthropic": {
        "env_key": "ANTHROPIC_API_KEY",
        "model_env": "ANTHROPIC_QA_MODEL",
        "default_model": "claude-sonnet-4-20250514",
        "api_base": "https://api.anthropic.com/v1",
        "supports_audio": False,
        "supports_vision": True,
    },
}


def available_frontier_providers() -> list[str]:
    """Return all configured cloud frontier QA providers with non-empty API keys."""
    configured: list[str] = []
    for name, spec in _PROVIDER_DEFAULTS.items():
        if get_env(str(spec["env_key"])):
            configured.append(name)
    return configured


def resolve_frontier_qa_config(
    provider: str = "auto",
    *,
    model: str | None = None,
    api_base: str | None = None,
) -> FrontierQAConfig | None:
    """Resolve Frontier QA credentials and endpoint from environment variables.

    Supports ``gemini`` (``GEMINI_API_KEY``), ``openai`` (``OPENAI_API_KEY``),
    and ``anthropic`` (``ANTHROPIC_API_KEY``). When ``provider="auto"``, picks
    the first configured provider in preference order ``gemini -> openai ->
    anthropic``. Returns ``None`` when no matching key is configured.
    """
    normalized = provider.strip().lower()
    if normalized == "auto":
        order = ("gemini", "openai", "anthropic")
    elif normalized in _PROVIDER_DEFAULTS:
        order = (normalized,)
    else:
        raise ValueError(
            f"Unsupported frontier QA provider {provider!r}; "
            f"expected one of 'auto', {', '.join(sorted(_PROVIDER_DEFAULTS))}."
        )

    for candidate in order:
        spec = _PROVIDER_DEFAULTS[candidate]
        api_key = get_env(str(spec["env_key"]))
        if not api_key:
            continue
        resolved_model = (
            model or get_env(str(spec["model_env"])) or str(spec["default_model"])
        )
        resolved_base = api_base or str(spec["api_base"])
        return FrontierQAConfig(
            provider=candidate,
            model=resolved_model,
            api_base=resolved_base,
            api_key=api_key,
            supports_audio=bool(spec["supports_audio"]),
            supports_vision=bool(spec["supports_vision"]),
        )
    return None
