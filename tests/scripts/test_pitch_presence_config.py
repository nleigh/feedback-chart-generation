"""Configuration forwards the optional pitch presence objective."""

from __future__ import annotations

import json
from unittest.mock import Mock

from scripts import train_crnn


class TestPitchPresenceConfig:
    """Explicit selection and default disabling reach the real entrypoint."""

    def test_forwards_weight(self, tmp_path, monkeypatch):
        config = tmp_path / "config.yaml"
        config.write_text(json.dumps({"training": {"pitch_presence_weight": 0.1}}))
        run = Mock()
        monkeypatch.setattr(train_crnn, "run_training", run)
        monkeypatch.setattr("sys.argv", ["train_crnn", "--config", str(config)])
        train_crnn.main()
        assert run.call_args.kwargs["pitch_presence_weight"] == 0.1

    def test_default_disabled(self, monkeypatch):
        run = Mock()
        monkeypatch.setattr(train_crnn, "run_training", run)
        monkeypatch.setattr("sys.argv", ["train_crnn"])
        train_crnn.main()
        assert run.call_args.kwargs["pitch_presence_weight"] == 0
