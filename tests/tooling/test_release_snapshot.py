from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.check_distribution import check_files, check_release
from src.ml.audiofret_vocabulary import note_vocabularies
from src.utils import doctor


def test_shared_embedding_order() -> None:
    prefix = ("<pad>", "<eos>", "<unk>") + tuple(f"<extra_id_{i}>" for i in range(100))
    encoder, decoder = note_vocabularies(prefix)
    tokens = dict.fromkeys([*prefix, *encoder, *decoder])
    assert len(encoder) == 410 and len(decoder) == 304
    assert hashlib.sha256("\n".join(tokens).encode()).hexdigest() == (
        "8232106f47737c5453212e9041fca23100aaae2c93ac3117f0b97eabed643662"
    )


def test_project_diagnostics_hide_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(doctor, "resolve_models_dir", lambda: tmp_path)
    monkeypatch.setattr(doctor.shutil, "which", lambda tool: str(tmp_path / tool))
    report = doctor.inspect_project(project_root=tmp_path)
    assert tmp_path.name not in json.dumps(report)
    assert report["tools"]["git"] is True


def test_release_files() -> None:
    check_release()
    for name in (
        "hidden/weights.pt",
        "patches/example.patch",
        "src/ml/assets/audiofret_tokenizer.json",
        ".env",
    ):
        with pytest.raises(ValueError, match="Excluded"):
            check_files([name], {})
    with pytest.raises(ValueError, match="Missing notices"):
        check_files(["LICENSE"], {})
