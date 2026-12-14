"""Strict tensor-state admission shared by CRNN loading and verification."""

from __future__ import annotations

import math

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.training.attack_loss import ATTACK_LOSS_VERSION, validate_attack_policy
from src.training.note_attack_targets import NOTE_ATTACK_CONTRACT_VERSION
from src.training.attack_ranking_loss import (
    ATTACK_RANKING_VERSION,
    validate_attack_ranking_policy,
)

from src.training.duration_weighting import (
    DURATION_WEIGHT_VERSION,
    validate_duration_weights,
)

WRAPPER_PREFIXES = ("crnn.", "model.", "_orig_mod.", "module.")
TRAINING_ONLY_KEYS = frozenset({"bce_loss.pos_weight", "positive_weight"})


def normalize_checkpoint_state(
    checkpoint: Any, expected_state: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Validate all checkpoint keys and tensors before changing model parameters.

    Args:
        checkpoint: Raw tensor mapping or one state_dict/model_state_dict envelope.
        expected_state: State of the unwrapped serving model.

    Returns:
        Complete normalized state. Only known Lightning loss buffers are ignored.
        Nested training, distributed and torch.compile prefixes are supported.
    """
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint must contain a tensor-state mapping")
    envelopes = [key for key in ("state_dict", "model_state_dict") if key in checkpoint]
    if len(envelopes) > 1:
        raise ValueError("Checkpoint contains ambiguous state envelopes")
    state = checkpoint[envelopes[0]] if envelopes else checkpoint
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint state must be a mapping")
    normalized: dict[str, torch.Tensor] = {}
    seen: set[str] = set()
    for raw_key, value in state.items():
        if not isinstance(raw_key, str):
            raise ValueError("Checkpoint keys must be strings")
        key = raw_key
        while prefix := next(
            (prefix for prefix in WRAPPER_PREFIXES if key.startswith(prefix)), None
        ):
            key = key[len(prefix) :]
        if key in seen:
            raise ValueError(f"Checkpoint key collision after normalization: {key}")
        seen.add(key)
        if key in TRAINING_ONLY_KEYS:
            continue
        if key not in expected_state:
            raise ValueError(f"Unexpected checkpoint key: {key}")
        expected = expected_state[key]
        if not isinstance(value, torch.Tensor) or value.shape != expected.shape:
            raise ValueError(f"Invalid checkpoint tensor shape/type: {key}")
        compatible_dtype = (
            value.is_floating_point()
            if expected.is_floating_point()
            else value.dtype == expected.dtype
        )
        if not compatible_dtype:
            raise ValueError(f"Incompatible checkpoint tensor dtype: {key}")
        if not torch.isfinite(value).all().item():
            raise ValueError(f"Nonfinite checkpoint tensor: {key}")
        normalized[key] = value
    missing = set(expected_state) - normalized.keys()
    if missing:
        raise ValueError(f"Missing checkpoint keys: {', '.join(sorted(missing)[:8])}")
    return normalized


def checkpoint_auxiliary_role(checkpoint: Any) -> str:
    """Read head semantics, treating unmarked historical checkpoints as occupancy.

    New event-trained checkpoints must retain both their role and target
    contract. Root and Lightning hyperparameter role declarations must agree.
    Raw historical tensor exports have no explicit role provenance.
    """
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint must contain a tensor-state mapping")
    parameters = checkpoint.get("hyper_parameters", {})
    if not isinstance(parameters, Mapping):
        raise ValueError("Checkpoint hyperparameters must be a mapping")
    roles = [
        mapping["auxiliary_role"]
        for mapping in (checkpoint, parameters)
        if "auxiliary_role" in mapping
    ]
    if any(
        not isinstance(role, str) or role not in ("string_occupancy", "note_start")
        for role in roles
    ):
        raise ValueError("Unknown checkpoint auxiliary role")
    if len(set(roles)) > 1:
        raise ValueError("Conflicting checkpoint auxiliary roles")
    role = roles[0] if roles else "string_occupancy"
    if role == "string_occupancy" and "auxiliary_target_contract" in checkpoint:
        if checkpoint["auxiliary_target_contract"] != "string-occupancy-v1":
            raise ValueError("Incompatible occupancy target contract")
    if (
        role == "note_start"
        and checkpoint.get("auxiliary_target_contract")
        != "canonical-note-start-frames-v1"
    ):
        raise ValueError("Missing or incompatible note-start target contract")
    return role


def checkpoint_release_enabled(checkpoint: Any) -> bool:
    """Require explicit compatible provenance for the optional third head."""
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint must contain a mapping")
    enabled = checkpoint.get("release_head_enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("Checkpoint release flag must be boolean")
    contract = checkpoint.get("release_target_contract")
    if enabled:
        if contract != "canonical-note-release-frames-v1":
            raise ValueError("Missing or incompatible release target contract")
        if checkpoint_auxiliary_role(checkpoint) != "note_start":
            raise ValueError("Release checkpoint requires note-start supervision")
    elif contract is not None:
        raise ValueError("Disabled release head has a target contract")
    parameters = checkpoint.get("hyper_parameters", {})
    if not isinstance(parameters, Mapping):
        raise ValueError("Checkpoint hyperparameters must be a mapping")
    if "release_loss_weight" in parameters:
        weight = parameters["release_loss_weight"]
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight < 0
            or (weight > 0) != enabled
        ):
            raise ValueError(
                "Checkpoint release weight conflicts with head declaration"
            )
    if "release_positive_weight" in parameters:
        positive = parameters["release_positive_weight"]
        if enabled:
            if (
                isinstance(positive, bool)
                or not isinstance(positive, (int, float))
                or not math.isfinite(positive)
                or positive <= 0
            ):
                raise ValueError("Invalid checkpoint release positive weight")
        elif positive is not None:
            raise ValueError("Disabled checkpoint has a release positive weight")
    return enabled


def checkpoint_duration_weights(checkpoint: Any) -> list[float] | None:
    """Validate optional duration semantics before checkpoint interpretation."""
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Duration checkpoint must be a mapping")
    parameters = checkpoint.get("hyper_parameters", {})
    if not isinstance(parameters, Mapping):
        raise ValueError("Duration hyperparameters must be a mapping")
    weights = checkpoint.get("duration_weights")
    if weights is not None:
        weights = list(validate_duration_weights(weights))
        if "duration_weights" not in parameters:
            raise ValueError("Missing explicit duration hyperparameters")
        if checkpoint_auxiliary_role(checkpoint) != "note_start":
            raise ValueError("Duration checkpoint requires note-start supervision")
    if parameters.get("duration_weights") is not None:
        validate_duration_weights(parameters["duration_weights"])
    if "duration_weights" in parameters and parameters["duration_weights"] != weights:
        raise ValueError("Conflicting checkpoint duration weights")
    for key, expected in (
        (
            "duration_weight_contract",
            DURATION_WEIGHT_VERSION if weights is not None else None,
        ),
        (
            "duration_validation_objective",
            "unweighted-existing-objective-v1" if weights is not None else None,
        ),
    ):
        if checkpoint.get(key) != expected:
            raise ValueError(f"Invalid checkpoint duration metadata: {key}")
        if key in parameters and parameters[key] != expected:
            raise ValueError(f"Conflicting checkpoint duration metadata: {key}")
    return weights


def checkpoint_attack_enabled(checkpoint: Any) -> bool:
    """Require consistent target, shape and loss provenance for attack parameters."""
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint must contain a mapping")
    checkpoint_duration_weights(checkpoint)
    enabled = checkpoint.get("attack_head_enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("Checkpoint attack flag must be boolean")
    parameters = checkpoint.get("hyper_parameters", {})
    if not isinstance(parameters, Mapping):
        raise ValueError("Checkpoint hyperparameters must be a mapping")
    weight = checkpoint.get("attack_loss_weight", 0.0)
    positive = checkpoint.get("attack_positive_weight")
    if validate_attack_policy(weight, positive) != enabled:
        raise ValueError("Checkpoint attack loss conflicts with head declaration")
    for key, value in (
        ("attack_loss_weight", weight),
        ("attack_positive_weight", positive),
    ):
        if key in parameters:
            candidate = parameters[key]
            if isinstance(candidate, bool) or candidate != value:
                raise ValueError("Conflicting checkpoint attack loss declarations")
    expected = {
        "attack_target_contract": NOTE_ATTACK_CONTRACT_VERSION,
        "attack_loss_contract": ATTACK_LOSS_VERSION,
        "attack_head_shape": [6, 20],
    }
    if "attack_head_enabled" in parameters and (
        not isinstance(parameters["attack_head_enabled"], bool)
        or parameters["attack_head_enabled"] != enabled
    ):
        raise ValueError("Conflicting checkpoint attack head declarations")
    for key, value in expected.items():
        if checkpoint.get(key) != (value if enabled else None):
            raise ValueError(f"Incompatible checkpoint attack declaration: {key}")
        if key in parameters and parameters[key] != checkpoint.get(key):
            raise ValueError(f"Conflicting checkpoint attack declaration: {key}")
    ranking_weight = checkpoint.get("attack_ranking_weight", 0.0)
    ranking_margin = checkpoint.get("attack_ranking_margin", 0.0)
    ranking = validate_attack_ranking_policy(
        ranking_weight, ranking_margin, attack_enabled=enabled
    )
    if checkpoint.get("attack_ranking_contract") != (
        ATTACK_RANKING_VERSION if ranking else None
    ):
        raise ValueError("Invalid checkpoint attack ranking contract")
    for key, value in (
        ("attack_ranking_weight", ranking_weight),
        ("attack_ranking_margin", ranking_margin),
    ):
        if ranking and (key not in checkpoint or key not in parameters):
            raise ValueError("Missing explicit checkpoint attack ranking settings")
        if key in parameters and (
            isinstance(parameters[key], bool) or parameters[key] != value
        ):
            raise ValueError("Conflicting checkpoint attack ranking settings")
    if "attack_ranking_contract" in parameters and parameters[
        "attack_ranking_contract"
    ] != checkpoint.get("attack_ranking_contract"):
        raise ValueError("Conflicting checkpoint attack ranking contract")
    if enabled and checkpoint_auxiliary_role(checkpoint) != "note_start":
        raise ValueError("Attack checkpoint requires note-start supervision")
    return enabled


def load_checkpoint_state(
    model: nn.Module,
    checkpoint_path: str | Path,
    *,
    expected_auxiliary_role: str | None = None,
    expected_release_head: bool = False,
    expected_attack_head: bool = False,
) -> None:
    """Load only complete compatible finite tensor state using weights-only deserialization."""
    if expected_auxiliary_role is not None and expected_auxiliary_role not in (
        "string_occupancy",
        "note_start",
    ):
        raise ValueError("Unsupported requested auxiliary role")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(expected_attack_head, bool):
        raise ValueError("Requested attack head must be boolean")
    if getattr(model, "attack_head_enabled", False) != expected_attack_head:
        raise ValueError("Model attack head does not match the requested use")
    if checkpoint_attack_enabled(checkpoint) != expected_attack_head:
        raise ValueError("Checkpoint attack head does not match the requested use")
    if not isinstance(expected_release_head, bool):
        raise ValueError("Requested release head must be boolean")
    if getattr(model, "release_head_enabled", False) != expected_release_head:
        raise ValueError("Model release head does not match the requested use")
    if checkpoint_release_enabled(checkpoint) != expected_release_head:
        raise ValueError("Checkpoint release head does not match the requested use")
    role = checkpoint_auxiliary_role(checkpoint)
    if expected_auxiliary_role is not None and role != expected_auxiliary_role:
        raise ValueError("Checkpoint auxiliary role does not match the requested use")
    state = normalize_checkpoint_state(checkpoint, model.state_dict())
    model.load_state_dict(state, strict=True)
