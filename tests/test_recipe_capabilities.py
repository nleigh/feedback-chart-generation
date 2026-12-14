from __future__ import annotations

from scripts.recipe_capabilities import capability_rows
from src.pipeline.preset_loader import BUILTIN_PRESETS, load_preset


def test_capabilities_do_not_claim_inference() -> None:
    rows = capability_rows()
    assert [row["preset"] for row in rows] == list(BUILTIN_PRESETS)
    for row in rows:
        config = load_preset(str(row["preset"])).pipeline_config()
        assert row["decoder"] == config.fret_decoder
        assert row["exporters"] == list(config.exporters)
        assert row["exercised"] is None
        assert not row["eligible_for_default_change"]
