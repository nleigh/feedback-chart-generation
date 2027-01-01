from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.pipeline import chart_long_audio_cli as cli
from src.pipeline import recipe_assets


@pytest.mark.usefixtures("isolated_recipe_assets")
def test_recipe_binds_only_selected_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not load an optional worker for automatic separation."""
    from src.audio import stem_fission_runner

    monkeypatch.setenv("MUSCRIPTOR_UVX_VERSION", "1.2.3")
    first = cli._chart_identity((), "auto")
    assert "stem_fission" not in first
    monkeypatch.setenv("MUSCRIPTOR_UVX_VERSION", "1.2.4")
    assert first != cli._chart_identity((), "auto")
    monkeypatch.setattr(
        stem_fission_runner, "verified_identity", lambda: {"worker": "first"}
    )
    selected = cli._chart_identity((), "stem_fission")
    assert selected["stem_fission"] == {"worker": "first"}
    monkeypatch.setattr(
        stem_fission_runner, "verified_identity", lambda: {"worker": "second"}
    )
    assert selected != cli._chart_identity((), "stem_fission")


def test_default_assets_change_recipe_without_manual_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(recipe_assets, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(recipe_assets, "resolve_models_dir", lambda: tmp_path)
    monkeypatch.setattr(recipe_assets, "resolve_tart_trial", lambda: tmp_path)
    monkeypatch.setenv("RS_TART_BACKEND", "native")
    original = cli._recipe_identity(())
    for name in (
        "tart-finetuned/audiofret/audiofret_active.pt",
        "src/ml/audiofret_vocabulary.py",
        "tart-finetuned/wise_ft_val_summary.json",
        "guitar-separation/bs-roformer/BS-Roformer-SW.yaml",
        "muscriptor-finetuned/v3_1200/model.safetensors",
        "scripts/tart_transcribe.py",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"old")
        before = cli._recipe_identity(())
        assert before != original
        path.write_bytes(b"new")
        assert before != cli._recipe_identity(())
        path.unlink()
    assert original == cli._recipe_identity(())
    monkeypatch.setenv("RS_TART_BACKEND", "upstream")
    assert original != cli._recipe_identity(())


def test_manifest_rejects_mixed_recipes(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "recipe_identity": {"assets": {"example": "new"}},
                "parts": [{"index": 1, "recipe_sha256": "stale"}],
            }
        ),
        encoding="utf-8",
    )
    ok, errors = cli.verify_manifest_complete(manifest)
    assert not ok
    assert "Part 1: chart recipe SHA-256 mismatch" in errors
