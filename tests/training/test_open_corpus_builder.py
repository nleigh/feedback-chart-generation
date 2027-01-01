"""Exercise real audio alignment and both legacy trainer dataset entry points."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.cli import main
from src.training.corpus_schema import CorpusManifest, CorpusNote, sha256
from src.training.open_corpus_builder import _clamp_tail_roundoff


def test_rounding_at_the_audio_tail() -> None:
    """Clamp a sub-sample sustain overrun and preserve other timing evidence."""
    final = CorpusNote(start=0.9, duration=0.10001, pitch=64, string=5, fret=0)
    too_long = final.model_copy(update={"duration": 0.101})
    late = final.model_copy(update={"start": 1.0, "duration": 0.00001})
    repaired, count = _clamp_tail_roundoff([final, too_long, late], 22050, 22050)
    assert count == 1
    assert repaired[0].start + repaired[0].duration == pytest.approx(1)
    assert repaired[1:] == [too_long, late]
    assert final.duration == 0.10001


@pytest.fixture(scope="module")
def prepared_corpus(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create six distinct artist takes including one with a delayed recording."""
    root = tmp_path_factory.mktemp("open")
    for index in range(6):
        artist = root / f"Artist {index}"
        artist.mkdir()
        rate = 22050
        audio = np.zeros(4 * rate, dtype=np.float32)
        notes = []
        measures = []
        for i, fret in enumerate((4, 8, 5, 10, 6, 12)):
            fret += index % 3
            onset = (i + 1) / 2
            length = 0.28
            t = np.arange(int(rate * length)) / rate
            pitch = 64 + fret
            tone = np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * t)
            start = round(rate * (onset + (0.18 if index == 5 else 0)))
            audio[start : start + len(t)] = (0.3 + index * 0.02) * tone * np.exp(-5 * t)
            notes.append(
                {
                    "time": onset,
                    "duration": length,
                    "value": {"string": 1, "fret": fret},
                }
            )
            measures.append(
                f'<note timestamp="{onset}" durationSec="{length}">'
                "<duration>1</duration><notations><technical>"
                f"<string>1</string><fret>{fret}</fret>"
                "</technical></notations></note>"
            )
        sf.write(artist / "take.wav", audio, rate, subtype="FLOAT")
        if index % 2:
            (artist / "take.jams").write_text(
                json.dumps(
                    {
                        "annotations": [{"namespace": "tab_note", "data": notes}],
                    }
                ),
                encoding="utf-8",
            )
        else:
            (artist / "take.musicxml").write_text(
                "<score-partwise><part><measure>"
                + "".join(measures)
                + "</measure></part></score-partwise>",
                encoding="utf-8",
            )
    out = root / "prepared"
    main(["prepare-corpus", str(root), "--separate", "none", "--out", str(out)])
    return out


def test_cqt_admission_and_training_loaders(prepared_corpus: Path) -> None:
    """Admit five takes, reject the delayed take and preserve fit partitions."""
    from scripts.finetune_muscriptor_lora import GuitarCorpusMuscriptorDataset
    from scripts.finetune_tart_stage1 import GuitarCorpusStage1Dataset

    songs = CorpusManifest.read(prepared_corpus).songs
    assert len(songs) == 5
    assert {song.split for song in songs} == {"train", "val", "test"}
    for song in songs:
        song.verify_artifacts()
        assert sf.info(song.guitar_16k).samplerate == 16000
        assert sf.info(song.guitar_22k).samplerate == 22050
    rejected = json.loads((prepared_corpus / "rejected_manifest.json").read_bytes())
    assert len(rejected) == 1
    assert rejected[0]["reason"] == "misaligned_global_lag"
    assert rejected[0]["lag_audit"]["best_lag_ms"] == pytest.approx(180, abs=24)
    records = [song.model_dump(mode="json") for song in songs if song.split == "train"]
    kong = GuitarCorpusStage1Dataset(records, samples_per_epoch=1, augment=False)
    lora = GuitarCorpusMuscriptorDataset(records, samples_per_epoch=1, augment=False)
    assert kong[0]
    assert lora[0]


def test_lazy_corpus_windows_mask_rhythm(prepared_corpus: Path, tmp_path: Path) -> None:
    """Exclude rhythm-only pitch frames and keep lead labels supervised."""
    from src.training.stem_window_dataset import LazyGuitarStemChunkDataset

    song = CorpusManifest.read(prepared_corpus).songs[0]
    payload = json.loads(song.annotations.read_bytes())
    lead = payload["lead_notes"][0]
    payload["rhythm_only_notes"] = [
        lead,
        {**lead, "string": 0, "fret": 3, "pitch": 43},
    ]
    annotation = tmp_path / "labels.json"
    annotation.write_text(json.dumps(payload), encoding="utf-8")
    changed = song.model_copy(update={"annotations": annotation})
    with pytest.raises(ValueError, match="Changed training annotations"):
        LazyGuitarStemChunkDataset([changed], window_sec=1, hop_sec=0.5)
    admitted = changed.model_copy(update={"annotation_sha256": sha256(annotation)})
    dataset = LazyGuitarStemChunkDataset([admitted], window_sec=1, hop_sec=0.5)
    sample = dataset[0]
    onset_frame = round(lead["start"] * 100)
    assert sample["waveform"].shape == (16000,)
    assert sample["mask_roll"][onset_frame, 43 - 21] == 0
    assert sample["mask_roll"][onset_frame, lead["pitch"] - 21] == 1


@pytest.mark.parametrize(
    ("target", "config"),
    [
        ("stage1", "stage1_kong"),
        ("stage1", "stage1_hft"),
        ("audiofret", "audiofret"),
        ("muscriptor-lora", "muscriptor_lora"),
        ("technique-head", "technique_head"),
        ("role-classifier", "role_classifier"),
        ("crnn", "crnn"),
    ],
)
def test_unified_training_plans(
    target: str,
    config: str,
    prepared_corpus: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Resolve each configuration and dry-run without creating output."""
    out = prepared_corpus.parent / "absent-output"
    main(
        [
            "train",
            target,
            "--config",
            config,
            "--corpus",
            str(prepared_corpus),
            "--vram-tier",
            "8gb",
            "--out",
            str(out),
            "--dry-run",
        ]
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["config"]["target"] == target
    assert plan["songs_by_split"] == {"train": 3, "val": 1, "test": 1}
    assert plan["batch_size"] == 1
    assert (
        plan["gradient_accumulation"]
        == plan["config"]["batch_size"] * plan["config"]["grad_accum"]
    )
    local = Path("configs/training") / f"{config}.yaml"
    packaged = Path("src/training/presets") / local.name
    assert local.read_bytes() == packaged.read_bytes()
    assert not out.exists()


def test_eval_receipts_bind_predictions_and_reference(
    prepared_corpus: Path,
    tmp_path: Path,
) -> None:
    """Produce paired comparison evidence without needing model checkpoints."""
    from scripts.check_holdout_promotion import evaluate

    song = next(
        s for s in CorpusManifest.read(prepared_corpus).songs if s.split == "test"
    )
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    predicted = predictions / (song.song_id + ".json")
    predicted.write_text("[]", encoding="utf-8")
    baseline = tmp_path / "baseline"
    base_args = [
        "eval-checkpoint",
        "--corpus",
        str(prepared_corpus),
        "--predictions",
        str(predictions),
    ]
    main([*base_args, "--out", str(baseline)])
    notes = json.loads(song.annotations.read_bytes())["lead_notes"]
    predicted.write_text(json.dumps(notes), encoding="utf-8")
    evidence = tmp_path / "evidence.json"
    evidence.write_text(
        json.dumps(
            {
                "independence_receipt": "test fixture independence",
                "listening_receipt": "test fixture listening",
                "playability": {song.source_sha256: "candidate"},
            }
        ),
        encoding="utf-8",
    )
    candidate = tmp_path / "candidate"
    main(
        [
            *base_args,
            "--out",
            str(candidate),
            "--compare-baseline",
            str(baseline / "eval_receipt.json"),
            "--paired-evidence",
            str(evidence),
        ]
    )
    receipt = json.loads((candidate / "eval_receipt.json").read_bytes())
    paired = json.loads((candidate / "paired_receipt.json").read_bytes())
    assert receipt["macro"]["string_fret_f1_50ms"] == 1
    assert receipt["songs"][0]["annotation_sha256"] == song.annotation_sha256
    assert receipt["songs"][0]["audio_sha256"] == song.audio_sha256
    assert evaluate(paired, [{"archive_sha256": song.source_sha256}]) == []


def test_live_evaluation_keeps_each_run_exports(
    prepared_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Give the baseline and candidate separate destinations for the same song."""
    from src.pipeline import song_workflow
    from src.training.checkpoint_evaluator import _chart
    from src.training.corpus_schema import CorpusAnnotations

    song = next(
        song
        for song in CorpusManifest.read(prepared_corpus).songs
        if song.split == "test"
    )
    reference = CorpusAnnotations.model_validate_json(song.annotations.read_bytes())

    def fake_chart(*args, output_dir: Path, **kwargs) -> dict[str, str]:
        output_dir.mkdir(parents=True)
        chart = output_dir / "lead.feedpak"
        chart.touch()
        return {"feedpak": str(chart)}

    monkeypatch.setattr(song_workflow, "chart_song", fake_chart)
    for variant in ("baseline", "candidate"):
        out = tmp_path / variant
        feedpak, _ = _chart(song, reference, out, {}, "fast", None)
        assert feedpak == out / "charts" / song.song_id / "exports" / "lead.feedpak"


def test_source_hashes_cannot_cross_partitions() -> None:
    """Detect a resubmitted recording even across different digest fields."""
    from src.training.corpus_schema import validate_source_groups

    rows = [
        dict(split="train", source_sha256="a" * 64),
        dict(split="val", audio_sha256="A" * 64),
    ]
    with pytest.raises(ValueError, match="crosses corpus"):
        validate_source_groups(rows)
