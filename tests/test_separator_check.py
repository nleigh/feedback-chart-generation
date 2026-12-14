from __future__ import annotations

from importlib import metadata
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.utils.separator_check import separator_problems


def test_catalog_and_local_files_are_both_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "guitar-separation/bs-roformer"
    folder.mkdir(parents=True)
    config = "BS-Roformer-SW.yaml"
    checkpoint = "BS-Roformer-SW.ckpt"
    (folder / checkpoint).write_bytes(b"fixture")
    package = SimpleNamespace(version="0.30.2", locate_file=tmp_path.joinpath)
    monkeypatch.setattr(metadata, "distribution", lambda name: package)
    catalog = tmp_path / "audio_separator/models.json"
    catalog.parent.mkdir()
    catalog.write_text("{}", encoding="utf-8")
    problems = separator_problems(tmp_path)
    assert any(config in problem and "Missing" in problem for problem in problems)
    assert any("0.30.2" in problem for problem in problems)
    (folder / config).write_bytes(b"fixture")
    catalog.write_text("invalid", encoding="utf-8")
    assert separator_problems(tmp_path)
    catalog.write_text(
        json.dumps({"roformer_download_list": {"SW": {checkpoint: config}}}),
        encoding="utf-8",
    )
    assert not separator_problems(tmp_path)
    (folder / checkpoint).write_bytes(b"")
    assert separator_problems(tmp_path)
