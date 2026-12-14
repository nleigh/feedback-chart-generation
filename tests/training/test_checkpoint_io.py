"""Checkpoint streaming preserves state and the prior file on failed saves."""

from __future__ import annotations

import io

import pytest
import torch

from src.training.checkpoint_io import LocalStreamingCheckpointIO


class TestStreamingCheckpointIO:
    """Saving avoids BytesIO and only publishes a completely serialized file."""

    def test_round_trip_uses_disk_stream(self, tmp_path, monkeypatch):
        path = tmp_path / "model.ckpt"
        original = torch.save

        def save(checkpoint, stream):
            assert not isinstance(stream, io.BytesIO)
            assert stream.fileno() >= 0
            return original(checkpoint, stream)

        monkeypatch.setattr(torch, "save", save)
        LocalStreamingCheckpointIO().save_checkpoint(
            {"state_dict": {"weight": torch.arange(8)}, "global_step": 5}, path
        )
        result = torch.load(path, weights_only=True)
        assert torch.equal(result["state_dict"]["weight"], torch.arange(8))
        assert result["global_step"] == 5
        assert sorted(p.name for p in tmp_path.iterdir()) == ["model.ckpt"]

    def test_failed_save_preserves_existing_checkpoint(self, tmp_path, monkeypatch):
        path = tmp_path / "model.ckpt"
        path.write_bytes(b"previous")

        def fail(checkpoint, stream):
            stream.write(b"partial")
            raise MemoryError("fixture failure")

        monkeypatch.setattr(torch, "save", fail)
        with pytest.raises(MemoryError):
            LocalStreamingCheckpointIO().save_checkpoint({}, path)
        assert path.read_bytes() == b"previous"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["model.ckpt"]

    def test_remote_path_rejected(self):
        with pytest.raises(ValueError, match="local paths"):
            LocalStreamingCheckpointIO().save_checkpoint({}, "s3://bucket/model.ckpt")

    def test_failed_publication_preserves_existing_checkpoint(
        self, tmp_path, monkeypatch
    ):
        path = tmp_path / "model.ckpt"
        path.write_bytes(b"previous")

        def fail(source, destination):
            raise PermissionError("fixture publication failure")

        monkeypatch.setattr("src.training.checkpoint_io.os.replace", fail)
        with pytest.raises(PermissionError, match="publication failure"):
            LocalStreamingCheckpointIO().save_checkpoint({"step": 2}, path)
        assert path.read_bytes() == b"previous"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["model.ckpt"]

    def test_native_load_and_remove(self, tmp_path):
        path = tmp_path / "nested" / "model.ckpt"
        writer = LocalStreamingCheckpointIO()
        writer.save_checkpoint({"state_dict": {"weight": torch.arange(4)}}, path)
        loaded = writer.load_checkpoint(path, map_location="cpu")
        assert torch.equal(loaded["state_dict"]["weight"], torch.arange(4))
        writer.remove_checkpoint(path)
        assert not path.exists()
