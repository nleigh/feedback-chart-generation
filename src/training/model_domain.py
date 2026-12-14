"""Explicit pitch-reference admission for the current standard-tuning model."""

from __future__ import annotations

from typing import Any


MODEL_DOMAIN_VERSION = "standard-e-zero-capo-zero-cent-v1"


def model_domain_errors(source: dict[str, Any]) -> list[str]:
    """Reject absent, malformed or incompatible declared pitch context."""

    def zero(value: Any) -> bool:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            return False
        try:
            return float(value) == 0.0
        except (ValueError, OverflowError):
            return False

    tuning = source.get("tuning")
    if not isinstance(tuning, dict) or set(tuning) != {f"string{i}" for i in range(6)}:
        return ["missing_or_invalid_model_tuning"]
    errors = []
    if not all(zero(value) for value in tuning.values()):
        errors.append("unsupported_model_tuning")
    if not zero(source.get("capo")):
        errors.append("missing_or_unsupported_model_capo")
    if not zero(source.get("cent_offset")):
        errors.append("missing_or_unsupported_model_cent_offset")
    return errors
