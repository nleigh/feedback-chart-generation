"""Explicit request options for controlled Gemma audio comparisons."""

from __future__ import annotations


def thinking_options(enable_thinking: bool | None) -> dict[str, dict[str, bool]]:
    """Omit an unspecified mode; preserve explicit true and false without coercion."""
    if enable_thinking is None:
        return {}
    if not isinstance(enable_thinking, bool):
        raise ValueError("enable_thinking must be a boolean or None")
    return {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
