from __future__ import annotations

import argparse
import logging
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

if TYPE_CHECKING:
    from src.training.crnn_exposure import WindowExposure

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.tuning import STANDARD_OPEN_MIDI  # noqa: E402
from src.models.crnn_contract import canonical_sha256, file_sha256  # noqa: E402
from src.orchestration.training_headroom import require_training_headroom  # noqa: E402
from src.orchestration.training_reservation import reserve_training_gpu  # noqa: E402
from src.training.augmentation import CRNNDataset  # noqa: E402
from src.training.callbacks import LiveMetricsCallback  # noqa: E402
from src.training.checkpoint_io import LocalStreamingCheckpointIO  # noqa: E402
from src.training.evaluation_manifest import verify_manifest  # noqa: E402
from src.training.pitch_presence_loss import PITCH_PRESENCE_VERSION  # noqa: E402
from src.training.run_manifest import (  # noqa: E402
    EpochMetrics,
    RunManifest,
    compute_checkpoint_sha256,
)
from src.training.trainer import (  # noqa: E402
    VALIDATION_METRIC_VERSION,
    CRNNLightningModule,
)
from src.training.training_admission import (  # noqa: E402
    admit_training_manifest,
    checkpoint_source_evidence,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("train_crnn")


class _ObservedCRNN(CRNNLightningModule):
    train_exposure: WindowExposure
    val_exposure: WindowExposure

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        loss = super().training_step(batch["samples"], batch_idx)
        self.train_exposure.observe(batch)
        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        loss = super().validation_step(batch["samples"], batch_idx)
        if not self.trainer.sanity_checking:
            self.val_exposure.observe(batch)
        return loss


class TelemetryTrackerCallback(Callback):
    """Callback to record per-epoch metrics, duration, and VRAM telemetry."""

    def __init__(self, run_manifest: RunManifest, manifest_output_path: Path) -> None:
        super().__init__()
        self.run_manifest = run_manifest
        self.manifest_output_path = manifest_output_path
        self._epoch_start_time: float = 0.0

    def on_train_epoch_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        self._epoch_start_time = time.time()

    def on_validation_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        if trainer.sanity_checking:
            return
        if isinstance(pl_module, _ObservedCRNN):
            self.run_manifest.hyperparameters["observed_epochs"].append(
                {
                    "epoch": trainer.current_epoch,
                    "train": pl_module.train_exposure.finish(),
                    "val": pl_module.val_exposure.finish(),
                }
            )
        duration = (
            time.time() - self._epoch_start_time if self._epoch_start_time > 0 else 0.0
        )
        metrics = trainer.callback_metrics

        train_loss = float(metrics.get("train_loss", 0.0))
        val_loss = (
            float(metrics.get("val_loss", 0.0)) if "val_loss" in metrics else None
        )
        val_f1_frets = (
            float(metrics.get("val_f1_frets", 0.0))
            if "val_f1_frets" in metrics
            else None
        )
        val_f1_onset = (
            float(metrics.get("val_f1_onset", 0.0))
            if "val_f1_onset" in metrics
            else None
        )

        peak_vram = 0.0
        if torch.cuda.is_available():
            peak_vram = float(torch.cuda.max_memory_allocated() / (1024**2))

        epoch_metric = EpochMetrics(
            epoch=trainer.current_epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            val_f1_frets=val_f1_frets,
            val_f1_onset=val_f1_onset,
            val_f1_string_occupancy=float(metrics["val_f1_string_occupancy"])
            if "val_f1_string_occupancy" in metrics
            else None,
            val_f1_note_release_1frame=float(metrics["val_f1_note_release_1frame"])
            if "val_f1_note_release_1frame" in metrics
            else None,
            val_f1_note_attack_1frame=float(metrics["val_f1_note_attack_1frame"])
            if "val_f1_note_attack_1frame" in metrics
            else None,
            epoch_duration_sec=round(duration, 3),
            peak_vram_mb=round(peak_vram, 2),
        )
        self.run_manifest.epoch_history.append(epoch_metric)

        if val_f1_frets is not None:
            if (
                self.run_manifest.best_val_f1_frets is None
                or val_f1_frets > self.run_manifest.best_val_f1_frets
            ):
                self.run_manifest.best_val_f1_frets = val_f1_frets
                self.run_manifest.best_val_f1_onset = val_f1_onset

        self.run_manifest.save_json(self.manifest_output_path)


@reserve_training_gpu
def run_training(
    h5_path: str | Path,
    epochs: int = 50,
    batch_size: int = 64,
    learning_rate: float = 1e-4,
    workers: int = 4,
    seed: int = 42,
    positive_weight: float = 10.0,
    fret_threshold: float = 0.5,
    onset_threshold: float = 0.5,
    onset_loss_weight: float = 1.0,
    fret_loss_weight: float = 1.0,
    precision: str = "bf16-mixed",
    grad_accum: int = 1,
    compile_model: bool = False,
    freeze_cnn: bool = False,
    checkpoint_dir: str = "checkpoints",
    save_top_k: int = 3,
    early_stopping_patience: int = 10,
    live_metrics_path: str = "gui/public/metrics.json",
    manifest_path: str = "checkpoints/run_manifest.json",
    verify_run: bool = False,
    train_ratio: float | None = None,
    val_ratio: float | None = None,
    test_ratio: float | None = None,
    sequence_length: int = 200,
    stride: int = 100,
    accelerator: str | None = None,
    evaluation_manifest_path: str | Path | None = None,
    auxiliary_role: str = "string_occupancy",
    auxiliary_positive_weight: float | None = None,
    fret_ranking_weight: float = 0.0,
    pitch_ranking_weight: float = 0.0,
    pitch_presence_weight: float = 0.0,
    pitch_ranking_open_midi: list[int] | None = None,
    release_loss_weight: float = 0.0,
    release_positive_weight: float | None = None,
    attack_loss_weight: float = 0.0,
    attack_positive_weight: float | None = None,
    attack_ranking_weight: float = 0.0,
    attack_ranking_margin: float = 0.0,
    cover_training_tails: bool = False,
    duration_weighting: bool = False,
    focal_gamma: float = 0.0,
) -> dict[str, Any]:
    """Execute reproducible CRNN training run with manifest logging.

    Args:
        h5_path: Path to HDF5 dataset.
        evaluation_manifest_path: Frozen source-aware dataset and split manifest.
        epochs: Max training epochs.
        batch_size: DataLoader batch size.
        learning_rate: Optimizer learning rate.
        workers: DataLoader workers.
        seed: Random seed.
        positive_weight: Fret BCE positive loss weight; shared in historical occupancy mode.
        auxiliary_role: Historical string_occupancy or experimental note_start.
        auxiliary_positive_weight: Explicit positive weight required for note_start.
        release_loss_weight: Optional third-head release loss; zero disables it.
        release_positive_weight: Required release BCE positive weight when enabled.
        attack_loss_weight: Optional independent string/fret attack loss weight.
        cover_training_tails: Cover training tails with full end-aligned windows;
            reject recordings shorter than a window instead of omitting them.
        attack_positive_weight: Explicit training-derived attack BCE positive weight.
        attack_ranking_weight: Optional same-frame attack discrimination loss weight.
        attack_ranking_margin: Nonnegative ranking margin; zero when disabled.
        duration_weighting: Derive bounded training-only duration weights; validation stays unweighted.
        fret_ranking_weight: Optional active-fret competition added to full fret BCE.
        pitch_ranking_weight: Optional equal-pitch cross-string ranking weight.
        pitch_presence_weight: Optional sounding-pitch presence weight; zero disables.
        pitch_ranking_open_midi: Explicit corpus tuning for enabled pitch ranking.
        fret_threshold: Fret decision threshold.
        onset_threshold: Onset decision threshold.
        onset_loss_weight: Weight for onset loss.
        fret_loss_weight: Weight for fret loss.
        focal_gamma: Optional focusing exponent for fret and auxiliary BCE.
        precision: Trainer precision.
        compile_model: Whether to compile model with torch.compile.
        freeze_cnn: Whether to freeze CNN encoder.
        checkpoint_dir: Directory for checkpoints.
        save_top_k: Top K checkpoints to retain.
        early_stopping_patience: Epochs to wait before early stop.
        live_metrics_path: JSON path for live metric stream.
        manifest_path: Path to write training run manifest.
        verify_run: If True, executes short deterministic verification pass.
        train_ratio: Removed override; use a frozen manifest.
        val_ratio: Removed override; use a frozen manifest.
        test_ratio: Removed override; use a frozen manifest.
        sequence_length: Frame length per window.
        stride: Hop length between adjacent windows.
        accelerator: Hardware accelerator ('gpu', 'cpu', or 'auto').

    Returns:
        Dictionary containing run summary and best metrics.
    """
    from src.training.attack_loss import ATTACK_LOSS_VERSION, validate_attack_policy
    from src.training.attack_ranking_loss import (
        ATTACK_RANKING_VERSION,
        validate_attack_ranking_policy,
    )
    from src.training.duration_exposure import configure_duration_weights
    from src.training.crnn_exposure import TracedWindows, WindowExposure
    from src.utils.atomic_io import write_json_atomic
    from src.training.duration_weighting import DURATION_WEIGHT_VERSION
    from src.training.note_attack_targets import NOTE_ATTACK_CONTRACT_VERSION

    if not isinstance(duration_weighting, bool):
        raise ValueError("duration_weighting must be a boolean")
    if duration_weighting and (
        auxiliary_role != "note_start" or not cover_training_tails
    ):
        raise ValueError(
            "Duration weighting requires note-start and complete training tails"
        )
    attack_enabled = validate_attack_policy(attack_loss_weight, attack_positive_weight)
    ranking_enabled = validate_attack_ranking_policy(
        attack_ranking_weight, attack_ranking_margin, attack_enabled=attack_enabled
    )
    if not isinstance(cover_training_tails, bool):
        raise ValueError("cover_training_tails must be a boolean")
    if attack_enabled and auxiliary_role != "note_start":
        raise ValueError("Attack training requires note-start supervision")
    h5_p = Path(h5_path)
    if not h5_p.exists():
        raise FileNotFoundError(f"Dataset file not found: {h5_p}")

    if any(value is not None for value in (train_ratio, val_ratio, test_ratio)):
        raise ValueError(
            "Split-ratio overrides are unsupported; use the frozen manifest"
        )
    if accelerator in (None, "auto"):
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    memory_admission = require_training_headroom(accelerator)
    admitted = admit_training_manifest(h5_p, evaluation_manifest_path)
    pl.seed_everything(seed, workers=True)
    dataset_sha256 = admitted["dataset_sha256"]
    splits = admitted["splits"]
    split_hashes = {
        name: canonical_sha256({key: admitted["records"][key] for key in values})
        for name, values in splits.items()
    }

    train_names = set(splits["train"])
    val_names = set(splits["val"])

    logger.info(
        f"Splits: {len(train_names)} train arrangements, {len(val_names)} val arrangements, "
        f"{len(splits['test'])} test arrangements (held out)."
    )

    train_ds = CRNNDataset(
        str(h5_p),
        sequence_length=sequence_length,
        stride=stride,
        augment=not verify_run,
        dataset_names=train_names,
        auxiliary_role=auxiliary_role,
        include_release_targets=release_loss_weight > 0,
        include_attack_targets=attack_enabled,
        cover_training_tails=cover_training_tails,
    )
    duration_evidence = (
        configure_duration_weights(train_ds, train_names)
        if duration_weighting
        else None
    )
    val_ds = CRNNDataset(
        str(h5_p),
        sequence_length=sequence_length,
        stride=sequence_length,
        augment=False,
        dataset_names=val_names,
        balance=False,
        complete_coverage=True,
        auxiliary_role=auxiliary_role,
        include_release_targets=release_loss_weight > 0,
        include_attack_targets=attack_enabled,
    )

    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(
            f"Dataset is empty: train_windows={len(train_ds)}, val_windows={len(val_ds)}"
        )

    num_workers = 0 if verify_run or sys.platform == "win32" else workers
    training_windows = TracedWindows(train_ds, train_names)
    validation_windows = TracedWindows(val_ds, val_names)
    train_loader = DataLoader(
        training_windows,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=accelerator == "gpu",
    )
    val_loader = DataLoader(
        validation_windows,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=accelerator == "gpu",
    )

    model = _ObservedCRNN(
        learning_rate=learning_rate,
        compile_model=compile_model,
        freeze_cnn=freeze_cnn,
        positive_weight=positive_weight,
        fret_threshold=fret_threshold,
        onset_threshold=onset_threshold,
        onset_loss_weight=onset_loss_weight,
        fret_loss_weight=fret_loss_weight,
        focal_gamma=focal_gamma,
        auxiliary_role=auxiliary_role,
        auxiliary_positive_weight=auxiliary_positive_weight,
        fret_ranking_weight=fret_ranking_weight,
        pitch_ranking_weight=pitch_ranking_weight,
        pitch_presence_weight=pitch_presence_weight,
        pitch_ranking_open_midi=pitch_ranking_open_midi,
        release_loss_weight=release_loss_weight,
        release_positive_weight=release_positive_weight,
        attack_loss_weight=attack_loss_weight,
        attack_positive_weight=attack_positive_weight,
        attack_ranking_weight=attack_ranking_weight,
        attack_ranking_margin=attack_ranking_margin,
        duration_weights=duration_evidence["weights"] if duration_evidence else None,
    )

    training_batch_limit = 5 if verify_run else None
    model.train_exposure = WindowExposure(
        training_windows,
        training_batch_limit * batch_size if training_batch_limit else None,
    )
    model.val_exposure = WindowExposure(validation_windows, 2 if verify_run else None)
    run_id = f"crnn-{uuid.uuid4().hex[:8]}"
    manifest = RunManifest(
        run_id=run_id,
        dataset_path=str(h5_p.resolve()),
        dataset_sha256=dataset_sha256,
        splits=splits,
        split_hashes=split_hashes,
        seed=seed,
        hyperparameters={
            "memory_admission": memory_admission,
            "epochs": epochs if not verify_run else 1,
            "evaluation_manifest_sha256": admitted["manifest_sha256"],
            "evaluation_manifest_path": str(Path(evaluation_manifest_path).resolve()),
            "training_balance": train_ds.balance,
            "training_sampling_plan": train_ds.sampling_plan,
            "observed_epochs": [],
            "training_shuffle": True,
            "training_execution_scope": "first_five_batches_smoke_test"
            if verify_run
            else "all_sampler_batches",
            "training_batch_limit": training_batch_limit,
            "validation_balance": False,
            "validation_batch_size": 1,
            "validation_window_coverage": val_ds.coverage_report,
            "validation_execution_scope": "first_two_windows_smoke_test"
            if verify_run
            else "all_indexed_windows",
            "validation_scope": "window metrics; serving held-out qualification is separate",
            "validation_metric_version": VALIDATION_METRIC_VERSION,
            "validation_onset_tolerance_frames": 1,
            "onset_threshold_scope": "auxiliary_string_occupancy_only"
            if auxiliary_role == "string_occupancy"
            else "auxiliary_note_start_frames_only",
            "auxiliary_role": auxiliary_role,
            "auxiliary_positive_weight": auxiliary_positive_weight,
            "onset_loss_weight": onset_loss_weight,
            "fret_loss_weight": fret_loss_weight,
            "focal_gamma": focal_gamma,
            "fret_ranking_weight": fret_ranking_weight,
            "attack_loss_weight": attack_loss_weight,
            "attack_positive_weight": attack_positive_weight,
            "duration_weighting": duration_weighting,
            "duration_weights": duration_evidence["weights"]
            if duration_evidence
            else None,
            "duration_weight_contract": DURATION_WEIGHT_VERSION
            if duration_weighting
            else None,
            "duration_validation_objective": "unweighted-existing-objective-v1"
            if duration_weighting
            else None,
            "duration_weight_derivation": duration_evidence,
            "attack_ranking_weight": attack_ranking_weight,
            "attack_ranking_margin": attack_ranking_margin,
            "attack_ranking_contract": ATTACK_RANKING_VERSION
            if ranking_enabled
            else None,
            "attack_head_enabled": attack_enabled,
            "attack_target_contract": NOTE_ATTACK_CONTRACT_VERSION
            if attack_enabled
            else None,
            "attack_loss_contract": ATTACK_LOSS_VERSION if attack_enabled else None,
            "attack_head_shape": [6, 20] if attack_enabled else None,
            "attack_threshold": 0.5,
            "attack_metric_scope": "window string/fret starts within one frame; not chart qualification",
            "attack_initialization": "isolated_cpu_rng_after_existing_heads",
            "training_attack_targets": train_ds.attack_target_report,
            "validation_attack_targets": val_ds.attack_target_report,
            "release_loss_weight": release_loss_weight,
            "release_positive_weight": release_positive_weight,
            "release_head_enabled": release_loss_weight > 0,
            "release_threshold": 0.5,
            "release_metric_scope": "window release pulses within one frame; not chart release quality",
            "training_release_targets": train_ds.release_target_report,
            "validation_release_targets": val_ds.release_target_report,
            "pitch_ranking_weight": pitch_ranking_weight,
            "pitch_presence_weight": pitch_presence_weight,
            "pitch_presence_contract": PITCH_PRESENCE_VERSION,
            "pitch_presence_open_midi": list(STANDARD_OPEN_MIDI),
            "pitch_ranking_open_midi": pitch_ranking_open_midi,
            "checkpoint_io": "local-streaming-atomic-v1",
            "training_onset_targets": train_ds.onset_target_report,
            "validation_onset_targets": val_ds.onset_target_report,
            "verify_run": verify_run,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "positive_weight": positive_weight,
            "fret_threshold": fret_threshold,
            "onset_threshold": onset_threshold,
            "precision": precision,
            "compile_model": compile_model,
            "training_augmentation": train_ds.augmentation_policy,
            "validation_augmentation": val_ds.augmentation_policy,
        },
    )

    checkpoint_dir_p = Path(checkpoint_dir)
    checkpoint_dir_p.mkdir(parents=True, exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(checkpoint_dir_p),
        filename="crnn-{epoch:02d}-{val_f1_frets:.3f}",
        monitor="val_f1_frets",
        mode="max",
        save_top_k=save_top_k,
    )

    telemetry_callback = TelemetryTrackerCallback(manifest, Path(manifest_path))

    callbacks: list[Callback] = [
        checkpoint_callback,
        EarlyStopping(
            monitor="val_f1_frets", patience=early_stopping_patience, mode="max"
        ),
        LiveMetricsCallback(output_path=live_metrics_path, update_every_n_steps=10),
        telemetry_callback,
    ]

    effective_precision = (
        precision if (accelerator == "gpu" and torch.cuda.is_available()) else "32-true"
    )

    trainer = pl.Trainer(
        max_epochs=epochs if not verify_run else 1,
        limit_train_batches=training_batch_limit,
        limit_val_batches=None if not verify_run else 2,
        callbacks=callbacks,
        plugins=[LocalStreamingCheckpointIO()],
        accelerator=accelerator,
        devices=1,
        precision=effective_precision,  # type: ignore[arg-type]
        accumulate_grad_batches=grad_accum,
        deterministic=True,
    )

    manifest.hyperparameters["numerical_policy"] = {
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "effective_precision": effective_precision,
    }
    manifest.save_json(manifest_path)
    logger.info("Starting PyTorch Lightning Trainer...")
    trainer.fit(model, train_loader, val_loader)

    observed = manifest.hyperparameters["observed_epochs"]
    if (
        not observed
        or len(observed) != len(manifest.epoch_history)
        or trainer.interrupted
    ):
        raise ValueError("Incomplete CRNN execution history")
    verify_manifest(h5_p, admitted)
    training_sources_path = None
    best_checkpoint = checkpoint_callback.best_model_path
    if save_top_k and (not best_checkpoint or not Path(best_checkpoint).is_file()):
        raise ValueError("Missing selected CRNN checkpoint")
    if best_checkpoint:
        manifest.best_checkpoint_path = str(Path(best_checkpoint).resolve())
        manifest.best_checkpoint_sha256 = compute_checkpoint_sha256(best_checkpoint)
        manifest.best_val_f1_frets = float(checkpoint_callback.best_model_score or 0.0)
        training_sources_path = (
            Path(best_checkpoint).resolve().with_suffix(".sources.json")
        )
        evidence = checkpoint_source_evidence(admitted, best_checkpoint)
        if evidence["checkpoint_sha256"] != manifest.best_checkpoint_sha256:
            raise ValueError("CRNN checkpoint changed during publication")
        evidence["observed_epochs"] = observed
        evidence["verification_run"] = verify_run
        write_json_atomic(
            training_sources_path, evidence, allow_nan=False, trailing_newline=True
        )
        manifest.hyperparameters["training_sources_path"] = str(training_sources_path)
        manifest.hyperparameters["training_sources_sha256"] = file_sha256(
            training_sources_path
        )

    manifest.save_json(manifest_path)
    logger.info(f"Training run completed. Manifest saved to {manifest_path}")

    return {
        "training_sources_path": str(training_sources_path)
        if training_sources_path
        else None,
        "run_id": run_id,
        "manifest_path": manifest_path,
        "best_checkpoint_path": manifest.best_checkpoint_path,
        "best_checkpoint_sha256": manifest.best_checkpoint_sha256,
        "best_val_f1_frets": manifest.best_val_f1_frets,
        "epoch_count": len(manifest.epoch_history),
    }


def main(*, runner: Callable[..., Any] | None = None) -> None:
    """Main CLI entrypoint for CRNN training."""
    parser = argparse.ArgumentParser(description="Train the GuitarTab CRNN Model.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument(
        "--h5-path", type=str, default=None, help="Path to HDF5 dataset."
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--positive-weight", type=float, default=None)
    parser.add_argument("--focal-gamma", type=float, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--manifest-path", type=str, default=None)
    parser.add_argument("--evaluation-manifest", type=str, default=None)
    parser.add_argument("--cover-training-tails", action="store_true", default=None)
    parser.add_argument(
        "--verify-run",
        action="store_true",
        help="Run short deterministic verification pass.",
    )

    args = parser.parse_args()

    # Load defaults from config if provided
    cfg: dict[str, Any] = {}
    if args.config:
        if not Path(args.config).is_file():
            parser.error("Requested training config does not exist")
        with open(args.config, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
            cfg = {} if loaded is None else loaded
    if not isinstance(cfg, dict) or any(
        not isinstance(cfg.get(section, {}), dict)
        for section in ("dataset", "training")
    ):
        parser.error("Training config and dataset/training sections must be mappings")

    ds_cfg = cfg.get("dataset", {})
    tr_cfg = cfg.get("training", {})
    if any(key in ds_cfg for key in ("train_ratio", "val_ratio", "test_ratio")):
        parser.error("Split ratios are no longer accepted; provide evaluation_manifest")

    h5_path = args.h5_path or ds_cfg.get("h5_path") or "test_dataset.h5"
    epochs = args.epochs if args.epochs is not None else tr_cfg.get("epochs", 50)
    batch_size = (
        args.batch_size if args.batch_size is not None else tr_cfg.get("batch_size", 64)
    )
    lr = (
        args.learning_rate
        if args.learning_rate is not None
        else tr_cfg.get("learning_rate", 1e-4)
    )
    workers = args.workers if args.workers is not None else tr_cfg.get("workers", 4)
    seed = args.seed if args.seed is not None else ds_cfg.get("seed", 42)
    pos_weight = (
        args.positive_weight
        if args.positive_weight is not None
        else tr_cfg.get("positive_weight", 10.0)
    )
    chk_dir = args.checkpoint_dir or tr_cfg.get("checkpoint_dir", "checkpoints")
    manifest_p = (
        args.manifest_path
        or tr_cfg.get("manifest_path")
        or str(Path(chk_dir) / "run_manifest.json")
    )

    train = run_training if runner is None else runner
    train(
        h5_path=h5_path,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
        workers=workers,
        seed=seed,
        positive_weight=pos_weight,
        fret_threshold=tr_cfg.get("fret_threshold", 0.5),
        onset_threshold=tr_cfg.get("onset_threshold", 0.5),
        onset_loss_weight=tr_cfg.get("onset_loss_weight", 1.0),
        fret_loss_weight=tr_cfg.get("fret_loss_weight", 1.0),
        focal_gamma=args.focal_gamma
        if args.focal_gamma is not None
        else tr_cfg.get("focal_gamma", 0.0),
        auxiliary_role=tr_cfg.get("auxiliary_role", "string_occupancy"),
        auxiliary_positive_weight=tr_cfg.get("auxiliary_positive_weight"),
        fret_ranking_weight=tr_cfg.get("fret_ranking_weight", 0.0),
        pitch_ranking_weight=tr_cfg.get("pitch_ranking_weight", 0.0),
        pitch_presence_weight=tr_cfg.get("pitch_presence_weight", 0.0),
        release_loss_weight=tr_cfg.get("release_loss_weight", 0.0),
        release_positive_weight=tr_cfg.get("release_positive_weight"),
        attack_loss_weight=tr_cfg.get("attack_loss_weight", 0.0),
        attack_positive_weight=tr_cfg.get("attack_positive_weight"),
        attack_ranking_weight=tr_cfg.get("attack_ranking_weight", 0.0),
        attack_ranking_margin=tr_cfg.get("attack_ranking_margin", 0.0),
        duration_weighting=tr_cfg.get("duration_weighting", False),
        cover_training_tails=args.cover_training_tails
        if args.cover_training_tails is not None
        else tr_cfg.get("cover_training_tails", False),
        pitch_ranking_open_midi=tr_cfg.get("pitch_ranking_open_midi"),
        precision=tr_cfg.get("precision", "bf16-mixed"),
        compile_model=tr_cfg.get("compile_model", False),
        freeze_cnn=tr_cfg.get("freeze_cnn", False),
        checkpoint_dir=chk_dir,
        save_top_k=tr_cfg.get("save_top_k", 3),
        early_stopping_patience=tr_cfg.get("early_stopping_patience", 10),
        live_metrics_path=tr_cfg.get("live_metrics_path", "gui/public/metrics.json"),
        manifest_path=manifest_p,
        verify_run=args.verify_run,
        evaluation_manifest_path=args.evaluation_manifest
        or ds_cfg.get("evaluation_manifest"),
        sequence_length=ds_cfg.get("sequence_length", 200),
        stride=ds_cfg.get("stride", 100),
    )


if __name__ == "__main__":
    main()
