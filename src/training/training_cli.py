"""Plan and run specialist trainers from a verified corpus manifest."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

from src.training.corpus_schema import CorpusAnnotations, CorpusManifest, sha256
from src.training.runner import (
    ManagedTrainingSession,
    TrainingConfig,
    write_json_atomic,
)

_DEFAULTS = {
    "stage1": "stage1_kong",
    "audiofret": "audiofret",
    "muscriptor-lora": "muscriptor_lora",
    "technique-head": "technique_head",
    "role-classifier": "role_classifier",
    "crnn": "crnn",
}
_MODELS = {
    "audiofret": {"audio_conditioned_t5"},
    "muscriptor-lora": {"small", "medium", "large"},
    "technique-head": {"mlp"},
    "role-classifier": {"logistic"},
    "crnn": {"guitar_tab_crnn"},
}


def load_config(target: str, selector: str | None) -> TrainingConfig:
    """Load a packaged configuration or a user YAML file."""
    name = selector or _DEFAULTS[target]
    path = Path(name)
    if path.is_file():
        source = path.read_text(encoding="utf-8")
    elif name in {*_DEFAULTS.values(), "stage1_hft", "stage1_hft_tone"}:
        source = (
            files("src.training")
            .joinpath("presets")
            .joinpath(f"{name}.yaml")
            .read_text(encoding="utf-8")
        )
    else:
        raise ValueError(f"Unknown training configuration: {name}")
    config = TrainingConfig.model_validate(yaml.safe_load(source))
    if config.target != target:
        raise ValueError(f"Configuration targets {config.target}, expected {target}")
    if target in _MODELS and config.architecture not in _MODELS[target]:
        raise ValueError(f"Unsupported {target} architecture: {config.architecture}")
    expected = {
        "audiofret": "bf16",
        "muscriptor-lora": "bf16",
        "technique-head": "fp32",
        "role-classifier": "fp32",
    }
    if target in expected and config.precision != expected[target]:
        raise ValueError(f"{target} requires precision={expected[target]}")
    return config


def _parameter_count(config: TrainingConfig, checkpoint: Path | None) -> int | None:
    if config.target == "technique-head":
        from src.ml.neural_guitar_heads import FEATURE_NAMES, TECHNIQUE_CLASSES

        return (len(FEATURE_NAMES) + 1) * 32 + 33 * len(TECHNIQUE_CLASSES)
    if config.target == "role-classifier":
        from src.training.trainers.role import FEATURE_KEYS

        return len(FEATURE_KEYS) + 1
    if checkpoint and checkpoint.suffix == ".safetensors":
        from math import prod

        from safetensors import safe_open

        with safe_open(checkpoint, framework="pt", device="cpu") as saved:
            return sum(prod(saved.get_slice(name).get_shape()) for name in saved.keys())
    if config.target not in {"stage1", "crnn"}:
        return None
    import torch

    model: torch.nn.Module
    with torch.device("meta"):
        if config.architecture == "kong_crnn":
            from src.ml.tart_stage1 import KongStage1CRNN

            model = KongStage1CRNN()
        elif config.architecture == "hft_transformer":
            from src.ml.stage1_hft import ModelSpec2Midi

            model = ModelSpec2Midi()
        else:
            from src.ml.crnn_transcriber import (
                N_BINS_CQT,
                GuitarTabCRNN,
                _compute_rnn_input_dim,
            )

            model = GuitarTabCRNN(_compute_rnn_input_dim(N_BINS_CQT))
    return sum(parameter.numel() for parameter in model.parameters())


def _run(
    cfg: TrainingConfig,
    args: argparse.Namespace,
    corpus: Path,
    batch: int,
    accumulation: int,
) -> None:
    common = {
        "epochs": cfg.epochs,
        "batch_size": batch,
        "grad_accum": accumulation,
        "seed": cfg.seed,
        "resume": args.resume,
    }
    if cfg.samples_per_epoch is not None:
        common["samples_per_epoch"] = cfg.samples_per_epoch
    if cfg.target == "stage1":
        from src.training.trainers.stage1 import train_stage1

        train_stage1(
            corpus,
            args.pretrained,
            args.out,
            arch=cfg.architecture,
            lr=cfg.lr,
            ema_decay=cfg.ema_decay,
            use_bf16=cfg.precision == "bf16",
            tone_conditioning=cfg.tone_conditioning,
            tone_dim=cfg.tone_dim,
            **common,
        )
    elif cfg.target == "audiofret":
        from src.training.trainers.audiofret import train_audiofret

        train_audiofret(
            corpus,
            args.pretrained,
            args.out,
            stage1_ckpt=args.stage1_ckpt,
            lr_t5=cfg.lr,
            lr_cnn=cfg.lr_cnn,
            wise_alpha=cfg.wise_alpha,
            playability_aux_weight=cfg.playability_aux_weight,
            **common,
        )
    elif cfg.target == "muscriptor-lora":
        from src.training.trainers.muscriptor import train_muscriptor_lora

        train_muscriptor_lora(
            corpus,
            args.out,
            model_size=cfg.architecture,
            role_mode=cfg.role_mode,
            lr=cfg.lr,
            **common,
        )
    elif cfg.target == "technique-head":
        from src.training.trainers.technique import train_technique_head_from_corpus

        train_technique_head_from_corpus(
            corpus,
            args.out / "technique_head.json",
            max_songs=0,
            strict_splits=True,
            epochs=cfg.epochs,
            lr=cfg.lr,
            seed=cfg.seed,
        )
    elif cfg.target == "role-classifier":
        from src.training.trainers.role import train_role_classifier

        train_role_classifier(
            corpus,
            args.out / "role_classifier.json",
            strict_splits=True,
            epochs=cfg.epochs,
            lr=cfg.lr,
        )
    else:
        import torch

        from src.training.trainers.crnn import run_training

        kwargs = dict(
            evaluation_manifest_path=args.evaluation_manifest,
            precision="bf16-mixed" if cfg.precision == "bf16" else "32-true",
            checkpoint_dir=str(args.out),
            manifest_path=str(args.out / "crnn_manifest.json"),
            live_metrics_path=str(args.out / "crnn_metrics.json"),
        )
        if torch.cuda.is_available():
            with ManagedTrainingSession("guitar_tab_crnn"):
                run_training(
                    args.h5,
                    epochs=cfg.epochs,
                    batch_size=batch,
                    grad_accum=accumulation,
                    learning_rate=cfg.lr,
                    seed=cfg.seed,
                    **kwargs,
                )
        else:
            run_training(
                args.h5,
                epochs=cfg.epochs,
                batch_size=batch,
                grad_accum=accumulation,
                learning_rate=cfg.lr,
                seed=cfg.seed,
                **kwargs,
            )


def main(argv: list[str] | None = None) -> None:
    """Validate a corpus and run its selected training configuration."""
    parser = argparse.ArgumentParser(
        prog="feedback-chart-generation train", description=__doc__
    )
    parser.add_argument("target", choices=_DEFAULTS)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--config", help="Packaged configuration name or YAML path")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--vram-tier", choices=("auto", "8gb", "16gb", "24gb+"), default="auto"
    )
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--stage1-ckpt", type=Path)
    parser.add_argument("--h5", type=Path)
    parser.add_argument("--evaluation-manifest", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.target, args.config)
        args.out = (args.out or Path("runs/training") / cfg.architecture).resolve()
        manifest = CorpusManifest.read(args.corpus)
        for song in manifest.songs:
            song.verify_artifacts()
            annotations = CorpusAnnotations.model_validate_json(
                song.annotations.read_bytes()
            )
            if annotations.song_id != song.song_id:
                raise ValueError(f"Annotation identity differs for {song.song_id}")
        partitions = Counter(song.split for song in manifest.songs)
        manifest_path = (
            args.corpus / "corpus_manifest.json"
            if args.corpus.is_dir()
            else args.corpus
        )
        batch, accumulation = cfg.schedule(args.vram_tier)
        inputs = {
            name: {"path": str(path.resolve()), "sha256": sha256(path)}
            for name in ("pretrained", "stage1_ckpt", "h5", "evaluation_manifest")
            if (path := getattr(args, name)) is not None
        }
        supported = {
            "stage1": {"pretrained"},
            "audiofret": {"pretrained", "stage1_ckpt"},
            "crnn": {"h5", "evaluation_manifest"},
        }
        if inputs.keys() - supported.get(cfg.target, set()):
            raise ValueError(
                f"Unsupported checkpoint or artifact option for {cfg.target}"
            )
        required = {
            "audiofret": {"pretrained", "stage1_ckpt"},
            "crnn": {"h5", "evaluation_manifest"},
        }
        missing = sorted(required.get(cfg.target, set()) - inputs.keys())
        count = _parameter_count(cfg, args.pretrained)
        plan: dict[str, Any] = {
            "config": cfg.model_dump(
                exclude={"samples_per_epoch"} if cfg.samples_per_epoch is None else None
            ),
            "corpus_sha256": sha256(manifest_path),
            "songs_by_split": dict(partitions),
            "vram_tier": args.vram_tier,
            "batch_size": batch,
            "gradient_accumulation": accumulation,
            "parameter_count": count or cfg.parameter_count_estimate,
            "parameter_count_basis": "architecture_or_checkpoint"
            if count
            else (
                "estimate"
                if cfg.parameter_count_estimate
                else "external_model_required"
            ),
            "output": str(args.out),
            "inputs": inputs,
            "required_inputs_missing": missing,
        }
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return
        if missing or not partitions["train"] or not partitions["val"]:
            raise ValueError(
                f"Training requires train and val songs and inputs {missing}"
            )
        if args.resume and cfg.target not in {"stage1", "audiofret", "muscriptor-lora"}:
            raise ValueError(f"{cfg.target} does not support --resume")
        fit_dir = args.out / "training_inputs"
        fit_manifest = fit_dir / "corpus_manifest.json"
        fitting_rows = [
            song.model_dump(mode="json")
            for song in manifest.songs
            if song.split != "test"
        ]
        receipt_path = args.out / "training_receipt.json"
        if args.out.is_dir() and any(args.out.iterdir()):
            if not args.resume or not receipt_path.is_file():
                raise ValueError(f"Training output already exists: {args.out}")
            previous = json.loads(receipt_path.read_text(encoding="utf-8"))
            if any(previous.get(key) != value for key, value in plan.items()):
                raise ValueError(
                    "Training inputs or configuration changed since the previous run"
                )
        write_json_atomic(fit_manifest, fitting_rows)
        write_json_atomic(receipt_path, {**plan, "status": "running"})
        _run(cfg, args, fit_dir, batch, accumulation)
        artifacts = {
            str(path.relative_to(args.out)): sha256(path)
            for path in sorted(args.out.rglob("*"))
            if path.is_file()
            and path.suffix in {".pth", ".pt", ".ckpt", ".safetensors"}
            and path.name != "resume_state.pth"
        }
        for name in ("role_classifier.json", "technique_head.json"):
            if (path := args.out / name).is_file():
                artifacts[name] = sha256(path)
        completed = {**plan, "status": "completed", "artifacts": artifacts}
        write_json_atomic(receipt_path, completed)
        print(json.dumps(completed, indent=2))
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
