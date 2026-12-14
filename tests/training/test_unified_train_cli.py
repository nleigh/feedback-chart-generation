"""Dry-run the unified training CLI across every specialist target."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from src.cli import main
from src.ml.neural_guitar_heads import FEATURE_NAMES, TECHNIQUE_CLASSES
from src.training.corpus_schema import (
    CorpusAnnotations,
    CorpusNote,
    artist_key,
    sha256,
)
from src.training.trainers.role import FEATURE_KEYS

_OPEN_MIDI = [40, 45, 50, 55, 59, 64]
_SONGS = (
    ("song-train", "Ana Analyst", "train", 5, 4, 220.0),
    ("song-val", "Bo Bassist", "val", 4, 2, 277.0),
    ("song-test", "Cy Soloist", "test", 3, 7, 330.0),
)
_TECHNIQUE_HEAD_COUNT = (len(FEATURE_NAMES) + 1) * 32 + 33 * len(TECHNIQUE_CLASSES)
_ROLE_CLASSIFIER_COUNT = len(FEATURE_KEYS) + 1


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a tiny artist-disjoint corpus with real artifact digests."""
    root = tmp_path_factory.mktemp("unified-corpus")
    rows: list[dict[str, Any]] = []
    for song_id, artist, split, string, fret, freq in _SONGS:
        song = root / song_id
        song.mkdir()
        for rate, name in ((16000, "guitar_16k.wav"), (22050, "guitar_22k.wav")):
            t = np.arange(int(rate)) / rate
            tone = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
            sf.write(song / name, tone, rate, subtype="FLOAT")
        note = CorpusNote(
            start=0.2,
            duration=0.4,
            pitch=_OPEN_MIDI[string] + fret,
            string=string,
            fret=fret,
        )
        annotations = CorpusAnnotations(
            song_id=song_id,
            duration_sec=1.0,
            effective_open_midi=_OPEN_MIDI,
            lead_notes=[note],
            lag_audit={"best_lag_ms": 0.0, "z_score": 3.5},
        )
        (song / "annotations.json").write_text(
            annotations.model_dump_json(), encoding="utf-8"
        )
        rows.append(
            {
                "version": 1,
                "song_id": song_id,
                "artist": artist,
                "artist_key": artist_key(artist),
                "title": f"Unified {split}",
                "split": split,
                "guitar_16k": f"{song_id}/guitar_16k.wav",
                "guitar_22k": f"{song_id}/guitar_22k.wav",
                "annotations": f"{song_id}/annotations.json",
                "audio_sha256": sha256(song / "guitar_22k.wav"),
                "source_sha256": sha256(song / "guitar_22k.wav"),
                "annotation_sha256": sha256(song / "annotations.json"),
                "guitar_16k_sha256": sha256(song / "guitar_16k.wav"),
                "lag_audit": {"best_lag_ms": 0.0, "z_score": 3.5},
                "duration_sec": 1.0,
            }
        )
    (root / "corpus_manifest.json").write_text(json.dumps(rows), encoding="utf-8")
    return root


@pytest.mark.parametrize(
    ("target", "config", "tier", "architecture", "batch", "accum"),
    [
        ("stage1", None, "8gb", "kong_crnn", 1, 8),
        ("stage1", "stage1_hft", "16gb", "hft_transformer", 2, 4),
        ("audiofret", None, "24gb+", "audio_conditioned_t5", 12, 1),
        ("muscriptor-lora", None, "8gb", "large", 1, 16),
        ("technique-head", None, "16gb", "mlp", 1, 1),
        ("role-classifier", None, "24gb+", "logistic", 1, 1),
        ("crnn", None, "8gb", "guitar_tab_crnn", 1, 64),
    ],
)
def test_dry_run_resolves_every_target(
    corpus: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    target: str,
    config: str | None,
    tier: str,
    architecture: str,
    batch: int,
    accum: int,
) -> None:
    """Exit successfully with a fully resolved plan for each target."""
    out = tmp_path / f"out-{target}-{config or 'default'}"
    argv = [
        "train",
        target,
        "--corpus",
        str(corpus),
        "--vram-tier",
        tier,
        "--out",
        str(out),
        "--dry-run",
    ]
    if config:
        argv += ["--config", config]
    main(argv)
    plan = json.loads(capsys.readouterr().out)
    assert plan["config"]["target"] == target
    assert plan["config"]["architecture"] == architecture
    assert plan["songs_by_split"] == {"train": 1, "val": 1, "test": 1}
    assert plan["corpus_sha256"] == sha256(corpus / "corpus_manifest.json")
    assert plan["batch_size"] == batch
    assert plan["gradient_accumulation"] == accum
    assert Path(plan["output"]) == out.resolve()
    if target == "technique-head":
        assert plan["parameter_count"] == _TECHNIQUE_HEAD_COUNT
    elif target == "role-classifier":
        assert plan["parameter_count"] == _ROLE_CLASSIFIER_COUNT
    elif target in {"stage1", "crnn"}:
        assert plan["parameter_count"] > 0
        assert plan["parameter_count_basis"] == "architecture_or_checkpoint"
    else:
        assert plan["parameter_count"] is None
        assert plan["parameter_count_basis"] == "external_model_required"
    assert not out.exists()


def test_dry_run_defers_missing_required_inputs(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report missing checkpoints in the plan instead of failing a dry run."""
    for target, missing in (
        ("audiofret", ["pretrained", "stage1_ckpt"]),
        ("crnn", ["evaluation_manifest", "h5"]),
    ):
        main(
            [
                "train",
                target,
                "--corpus",
                str(corpus),
                "--out",
                str(tmp_path / f"deferred-{target}"),
                "--dry-run",
            ]
        )
        plan = json.loads(capsys.readouterr().out)
        assert plan["required_inputs_missing"] == missing


def test_dry_run_binds_pretrained_provenance(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Hash every supplied checkpoint into the dry-run plan."""
    checkpoint = tmp_path / "dummy_stage1.pth"
    checkpoint.write_bytes(b"synthetic-stage1-checkpoint-payload")
    main(
        [
            "train",
            "stage1",
            "--corpus",
            str(corpus),
            "--pretrained",
            str(checkpoint),
            "--out",
            str(tmp_path / "out-pretrained"),
            "--dry-run",
        ]
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["inputs"]["pretrained"]["sha256"] == sha256(checkpoint)
    assert Path(plan["inputs"]["pretrained"]["path"]) == checkpoint.resolve()


@pytest.mark.parametrize(
    ("argv", "match"),
    [
        (["stage1", "--config", "audiofret"], "Configuration targets audiofret"),
        (["stage1", "--config", "no-such-config"], "Unknown training configuration"),
    ],
)
def test_invalid_training_options_are_rejected(
    corpus: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    match: str,
) -> None:
    """Exit non-zero when the configuration cannot serve the target."""
    with pytest.raises(SystemExit) as excinfo:
        main(["train", *argv, "--corpus", str(corpus), "--out", str(tmp_path / "x")])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert match in (captured.err + captured.out)


def test_missing_corpus_is_rejected(tmp_path: Path) -> None:
    """Exit non-zero when the corpus manifest cannot be located."""
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "train",
                "stage1",
                "--corpus",
                str(tmp_path / "absent"),
                "--out",
                str(tmp_path / "x"),
                "--dry-run",
            ]
        )
    assert excinfo.value.code == 2
