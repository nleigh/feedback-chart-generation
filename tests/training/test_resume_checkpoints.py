"""Check training recovery before loading models or changing receipts."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from src.training import training_cli
from src.training.runner import training_checkpoints


@pytest.mark.parametrize(
    ("target", "last", "best"),
    [
        ("stage1", "last_stage1_state.pth", "best_stage1.pth"),
        ("audiofret", "last_audiofret_state.pt", "best_audiofret.pt"),
        ("muscriptor-lora", "last_lora_state.pt", "best_lora_adapter.pt"),
    ],
)
def test_exact_pairs(tmp_path: Path, target: str, last: str, best: str) -> None:
    state, model = training_checkpoints(target, tmp_path, resume=False)
    assert (state, model) == (tmp_path / last, tmp_path / best)
    with pytest.raises(ValueError, match=last):
        training_checkpoints(target, tmp_path, resume=True)
    state.write_bytes(b"state")
    model.with_stem(model.stem + "_wise").write_bytes(b"other")
    with pytest.raises(ValueError, match=best):
        training_checkpoints(target, tmp_path, resume=True)
    model.touch()
    with pytest.raises(ValueError, match=best):
        training_checkpoints(target, tmp_path, resume=True)
    model.write_bytes(b"best")
    assert training_checkpoints(target, tmp_path, resume=True) == (state, model)
    state.unlink()
    with pytest.raises(ValueError, match=last):
        training_checkpoints(target, tmp_path, resume=True)


def test_incomplete_resume_keeps_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus_manifest.json"
    corpus.write_text("[]")
    songs = []
    for split in ("train", "val"):
        song = Mock(split=split, song_id="example", annotations=corpus)
        song.model_dump.return_value = {"split": split}
        songs.append(song)
    monkeypatch.setattr(
        training_cli.CorpusManifest, "read", Mock(return_value=Mock(songs=songs))
    )
    monkeypatch.setattr(
        training_cli.CorpusAnnotations,
        "model_validate_json",
        Mock(return_value=Mock(song_id="example")),
    )
    monkeypatch.setattr(training_cli, "_parameter_count", Mock(return_value=1))
    run = Mock()
    monkeypatch.setattr(training_cli, "_run", run)
    out = tmp_path / "training"
    args = ["stage1", "--corpus", str(corpus), "--out", str(out), "--vram-tier", "16gb"]
    training_cli.main(args)
    receipt = out / "training_receipt.json"
    before = receipt.read_bytes()
    (out / "last_stage1_state.pth").write_bytes(b"state")
    with pytest.raises(SystemExit):
        training_cli.main(args + ["--resume"])
    assert "best_stage1.pth" in capsys.readouterr().err
    assert receipt.read_bytes() == before
    run.assert_called_once()
    (out / "best_stage1.pth").write_bytes(b"best")
    training_cli.main(args + ["--resume"])
    assert run.call_count == 2
    assert run.call_args.args[1].resume
