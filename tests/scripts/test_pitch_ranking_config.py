"""Training configuration forwards explicit pitch-ranking policy unchanged."""

from __future__ import annotations

import json
from unittest.mock import Mock

from scripts import train_crnn


class TestPitchRankingConfig:
    """Config wiring must preserve both opt-in tuning and legacy defaults."""

    def test_forwards_explicit_policy(self, tmp_path, monkeypatch):
        config = tmp_path / "config.yaml"
        tuning = [38, 45, 50, 55, 59, 64]
        config.write_text(
            json.dumps(
                {
                    "training": {
                        "pitch_ranking_weight": 0.15,
                        "pitch_ranking_open_midi": tuning,
                    }
                }
            )
        )
        run = Mock()
        monkeypatch.setattr(train_crnn, "run_training", run)
        monkeypatch.setattr("sys.argv", ["train_crnn", "--config", str(config)])
        train_crnn.main()
        assert run.call_args.kwargs["pitch_ranking_weight"] == 0.15
        assert run.call_args.kwargs["pitch_ranking_open_midi"] == tuning

    def test_missing_policy_stays_disabled(self, monkeypatch):
        run = Mock()
        monkeypatch.setattr(train_crnn, "run_training", run)
        monkeypatch.setattr("sys.argv", ["train_crnn"])
        train_crnn.main()
        assert run.call_args.kwargs["pitch_ranking_weight"] == 0
        assert run.call_args.kwargs["pitch_ranking_open_midi"] is None
