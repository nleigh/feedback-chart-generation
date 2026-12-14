"""Keep occupancy and event head semantics distinct during checkpoint loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from src.models.checkpoint_state import checkpoint_auxiliary_role, load_checkpoint_state


class TestCheckpointAuxiliaryRole:
    """Reject semantic mismatches before any model parameters are changed."""

    @pytest.mark.parametrize(
        "metadata",
        [
            {"auxiliary_role": None},
            {"auxiliary_role": []},
            {"auxiliary_role": "unknown"},
            {"auxiliary_role": "note_start"},
            {"auxiliary_role": "note_start", "auxiliary_target_contract": "wrong"},
            {
                "auxiliary_role": "string_occupancy",
                "auxiliary_target_contract": "canonical-note-start-frames-v1",
            },
            {
                "auxiliary_role": "note_start",
                "hyper_parameters": {"auxiliary_role": "string_occupancy"},
            },
        ],
    )
    def test_bad_metadata(self, metadata: dict) -> None:
        with pytest.raises(ValueError):
            checkpoint_auxiliary_role(metadata)

    def test_legacy_and_explicit_occupancy(self) -> None:
        assert checkpoint_auxiliary_role({}) == "string_occupancy"
        assert (
            checkpoint_auxiliary_role(
                {
                    "auxiliary_role": "string_occupancy",
                    "auxiliary_target_contract": "string-occupancy-v1",
                }
            )
            == "string_occupancy"
        )

    def test_note_checkpoint_cannot_be_used_as_occupancy(self, tmp_path: Path) -> None:
        model = nn.Linear(2, 1)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        state = {key: torch.ones_like(value) for key, value in before.items()}
        path = tmp_path / "note.ckpt"
        torch.save(
            {
                "state_dict": state,
                "auxiliary_role": "note_start",
                "auxiliary_target_contract": "canonical-note-start-frames-v1",
                "hyper_parameters": {"auxiliary_role": "note_start"},
            },
            path,
        )
        with pytest.raises(ValueError, match="requested use"):
            load_checkpoint_state(
                model, path, expected_auxiliary_role="string_occupancy"
            )
        for key, value in model.state_dict().items():
            assert torch.equal(value, before[key])
        load_checkpoint_state(model, path, expected_auxiliary_role="note_start")
        for value in model.state_dict().values():
            assert torch.all(value == 1)
