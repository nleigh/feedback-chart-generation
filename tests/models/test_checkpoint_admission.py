from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from src.models.checkpoints import require_crnn_checkpoint


class TestCheckpointAdmission:
    @pytest.mark.parametrize("testing", [False, True])
    def test_explicit_missing_weights_never_fall_back(self, tmp_path, testing):
        with patch("src.models.checkpoints.resolve_default_crnn_checkpoint") as resolve:
            with pytest.raises(FileNotFoundError):
                require_crnn_checkpoint(
                    str(tmp_path / "missing.pt"),
                    allow_random_init_for_testing=testing,
                )
        resolve.assert_not_called()

    def test_missing_default_fails_without_test_opt_in(self):
        with patch(
            "src.models.checkpoints.resolve_default_crnn_checkpoint", return_value=None
        ):
            with pytest.raises(
                ValueError, match="random production inference is disabled"
            ):
                require_crnn_checkpoint()
            assert require_crnn_checkpoint(allow_random_init_for_testing=True) is None

    def test_directory_is_not_weights(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            require_crnn_checkpoint(str(tmp_path))

    def test_explicit_weights_override_invalid_environment(self, tmp_path, monkeypatch):
        checkpoint = tmp_path / "weights.pt"
        checkpoint.write_bytes(b"test fixture; inference is mocked")
        monkeypatch.setenv("CRNN_CHECKPOINT_PATH", str(tmp_path / "absent.pt"))
        assert require_crnn_checkpoint(str(checkpoint)) == str(checkpoint)
