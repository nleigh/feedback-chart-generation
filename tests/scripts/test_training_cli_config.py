"""Training CLI must honor declared paths and explicit numeric overrides."""

from __future__ import annotations

import sys

import pytest

from scripts import train_crnn


class TestTrainingCLIConfig:
    """Configuration mistakes cannot silently redirect a reproducibility run."""

    @pytest.mark.parametrize(
        "setting, flag, expected",
        [("false", False, False), ("true", False, True), ("false", True, True)],
    )
    def test_training_tail_policy_forwarded(
        self, tmp_path, monkeypatch, setting, flag, expected
    ):
        path = tmp_path / "tail.yaml"
        path.write_text(f"training:\n  cover_training_tails: {setting}\n")
        arguments = ["train", "--config", str(path)]
        if flag:
            arguments.append("--cover-training-tails")
        calls = []
        monkeypatch.setattr(sys, "argv", arguments)
        monkeypatch.setattr(
            train_crnn, "run_training", lambda **kwargs: calls.append(kwargs)
        )
        train_crnn.main()
        assert calls[0]["cover_training_tails"] is expected

    @pytest.mark.parametrize("override", [False, True])
    def test_config_checkpoint_directory_and_zero_overrides(
        self, tmp_path, monkeypatch, override
    ):
        path = tmp_path / "config.yaml"
        path.write_text(
            "dataset:\n  seed: 42\ntraining:\n  checkpoint_dir: chosen\n  workers: 4\n  epochs: 50\n  fret_ranking_weight: 0.2\n"
        )
        arguments = ["train", "--config", str(path), "--seed", "0", "--workers", "0"]
        if override:
            arguments += ["--checkpoint-dir", "explicit"]
        calls = []
        monkeypatch.setattr(sys, "argv", arguments)
        monkeypatch.setattr(
            train_crnn, "run_training", lambda **kwargs: calls.append(kwargs)
        )
        train_crnn.main()
        assert calls[0]["seed"] == 0
        assert calls[0]["workers"] == 0
        assert calls[0]["fret_ranking_weight"] == 0.2
        assert calls[0]["checkpoint_dir"] == ("explicit" if override else "chosen")
        assert (
            calls[0]["manifest_path"].replace("\\", "/")
            == ("explicit" if override else "chosen") + "/run_manifest.json"
        )

    @pytest.mark.parametrize(
        "content",
        [None, "- invalid\n", "[]\n", "0\n", "dataset: []\n", "training: 4\n"],
    )
    def test_missing_or_invalid_config_fails_before_training(
        self, tmp_path, monkeypatch, content
    ):
        path = tmp_path / "config.yaml"
        if content is not None:
            path.write_text(content)
        monkeypatch.setattr(sys, "argv", ["train", "--config", str(path)])
        monkeypatch.setattr(
            train_crnn,
            "run_training",
            lambda **kwargs: pytest.fail("No training with ignored config"),
        )
        with pytest.raises(SystemExit) as exc:
            train_crnn.main()
        assert exc.value.code == 2
