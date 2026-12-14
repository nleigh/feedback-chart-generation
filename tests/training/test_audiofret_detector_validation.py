"""Validation must compare independent detector input distributions."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from scripts.finetune_tart_audiofret import evaluate_audiofret_views


class TestAudioFretDetectorValidation:
    """Prevent GT-only scores and unequal sample sizes from hiding a detector loss."""

    def test_equal_detector_weight_ignores_gt_score(self) -> None:
        rows = [
            {"val_exact_acc": v, "val_loss": 1 - v, "eval_notes": n, "eval_chunks": 1}
            for v, n in ((0.99, 1000), (0.8, 100), (0.4, 10))
        ]
        with patch(
            "scripts.finetune_tart_audiofret.evaluate_audiofret_exact_acc",
            side_effect=rows,
        ):
            result = evaluate_audiofret_views(
                None, {s: [1] for s in ("gt", "kong", "muscriptor")}, None, "cpu"
            )
        assert result["val_exact_acc"] == 0.6
        assert result["selection_sources"] == ["kong", "muscriptor"]

    @pytest.mark.parametrize("source", ["kong", "muscriptor"])
    def test_rejects_missing_detector(self, source: str) -> None:
        with patch(
            "scripts.finetune_tart_audiofret.evaluate_audiofret_exact_acc",
            return_value={},
        ):
            with pytest.raises(ValueError, match="Both detector"):
                evaluate_audiofret_views(None, {source: [1]}, None, "cpu")
