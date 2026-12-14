from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytorch_lightning as pl

logger = logging.getLogger(__name__)


class LiveMetricsCallback(pl.Callback):
    """
    Callback that streams training metrics to a JSON file in the frontend's public directory.
    This enables a Vite/React application to poll the file and display real-time graphs.
    """

    def __init__(
        self,
        output_path: str = "gui/public/metrics.json",
        update_every_n_steps: int = 10,
    ) -> None:
        super().__init__()
        self.output_path = Path(output_path)
        self.update_every_n_steps = update_every_n_steps
        self.metrics_history: list[dict[str, Any]] = []

        # Ensure the directory exists
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Clear previous metrics on start
        self._write_metrics()

    def _write_metrics(self) -> None:
        try:
            with open(self.output_path, "w") as f:
                json.dump(self.metrics_history, f)
        except Exception as e:
            logger.error(f"Failed to write live metrics to {self.output_path}: {e}")

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        # Only log every N steps to avoid spamming the file system
        if batch_idx % self.update_every_n_steps != 0:
            return

        # Extract logged metrics (these are scalar tensors)
        logged_metrics = trainer.callback_metrics

        import time

        # Convert tensors to floats
        current_metrics: dict[str, Any] = {
            "step": trainer.global_step,
            "epoch": trainer.current_epoch,
            "total_steps": getattr(trainer, "estimated_stepping_batches", 0),
            "total_epochs": trainer.max_epochs,
            "timestamp": time.time(),
        }

        for key, value in logged_metrics.items():
            if isinstance(value, (int, float)):
                current_metrics[key] = value
            elif hasattr(value, "item"):
                current_metrics[key] = value.item()

        # We only want to log if we actually have train_loss
        if "train_loss" in current_metrics:
            self.metrics_history.append(current_metrics)
            self._write_metrics()

    def on_validation_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        if trainer.sanity_checking:
            return
        # Validation metrics are computed at the end of the epoch
        logged_metrics = trainer.callback_metrics

        current_metrics: dict[str, Any] = {
            "step": trainer.global_step,
            "epoch": trainer.current_epoch,
            "is_val": True,  # Marker for validation
        }

        for key, value in logged_metrics.items():
            if isinstance(value, (int, float)):
                current_metrics[key] = value
            elif hasattr(value, "item"):
                current_metrics[key] = value.item()

        self.metrics_history.append(current_metrics)
        self._write_metrics()
