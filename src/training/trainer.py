from __future__ import annotations

import logging
import math
from typing import Any

import pytorch_lightning as pl
import torch
from torch import nn

from src.ml.crnn_transcriber import (
    DEFAULT_NUM_STRINGS,
    FRET_SILENCE_CLASS_OFFSET,
    MAX_FRETS,
    N_BINS_CQT,
    GuitarTabCRNN,
    _compute_rnn_input_dim,
)
from src.models.checkpoint_state import (
    checkpoint_auxiliary_role,
    checkpoint_attack_enabled,
    checkpoint_release_enabled,
)
from src.training.metrics import match_onsets_one_to_one
from src.training.fret_ranking_loss import active_fret_cross_entropy
from src.training.pitch_presence_loss import pitch_presence_loss
from src.training.pitch_ranking_loss import (
    equal_pitch_ranking_loss,
    validate_pitch_ranking_policy,
)
from src.training.note_onset_targets import NOTE_ONSET_CONTRACT_VERSION

from src.training.note_release_targets import NOTE_RELEASE_CONTRACT_VERSION

from src.models.checkpoint_state import checkpoint_duration_weights
from src.training.duration_weighting import (
    DURATION_WEIGHT_VERSION,
    validate_duration_weights,
    duration_weighted_bce,
    weighted_bce,
)
from src.training.attack_ranking_loss import (
    ATTACK_RANKING_VERSION,
    attack_frame_ranking_loss,
    validate_attack_ranking_policy,
)
from src.training.attack_loss import (
    ATTACK_LOSS_VERSION,
    note_attack_loss,
    validate_attack_policy,
)
from src.training.note_attack_targets import NOTE_ATTACK_CONTRACT_VERSION

VALIDATION_METRIC_VERSION = "pooled-window-onsets-v1"

# Enable TensorFloat32 matrix multiplication precision for Ampere+ GPUs (e.g., RTX 5090)
torch.set_float32_matmul_precision("high")

logger = logging.getLogger(__name__)


class CRNNLightningModule(pl.LightningModule):
    """PyTorch Lightning module for training the GuitarTabCRNN.

    Handles transfer learning by optionally freezing the CNN encoder, compiles the model
    for faster execution, and computes dual-head Binary Cross Entropy loss
    for fret probabilities and the explicitly selected auxiliary role. The default
    remains string occupancy; note-start mode requires supplied annotation targets.

    Parameters
    ----------
    learning_rate : float, optional
        Learning rate for the optimizer. Default is 1e-4.
    compile_model : bool, optional
        If True, attempts to use `torch.compile` on the model in the setup step.
        Default is True.
    freeze_cnn : bool, optional
        If True, freezes the CNN encoder weights. Default is False.
    positive_weight : float, optional
        Positive class loss weight for BCEWithLogitsLoss. Default is 10.0.
    fret_threshold : float, optional
        Classification threshold for fret predictions. Default is 0.5.
    onset_threshold : float, optional
        Threshold for the selected auxiliary diagnostic. Default is 0.5.
    onset_loss_weight : float, optional
        Scalar weight for onset BCE loss. Default is 1.0.
    release_loss_weight : float, optional
        Enables a separate release head when positive; default is disabled.
    release_positive_weight : float, optional
        Explicit release BCE positive-class weight, required when enabled.
    attack_loss_weight : float, optional
        Enables independent string/fret start supervision; zero preserves legacy heads.
    attack_positive_weight : float, optional
        Explicit training-derived positive weight for the attack BCE.
    duration_weights : list[float], optional
        Training-only positive occupancy multipliers; validation stays unweighted.
    attack_ranking_weight : float, optional
        Optional same-frame attack discrimination term; default is zero.
    attack_ranking_margin : float, optional
        Nonnegative separation margin, zero when ranking is disabled.
    fret_loss_weight : float, optional
        Scalar weight for fret BCE loss. Default is 1.0.
    auxiliary_role : str, optional
        Historical string_occupancy or experimental note_start.
    auxiliary_positive_weight : float, optional
        Required positive-class weight for note_start; omitted for occupancy.
    fret_ranking_weight : float, optional
        Active-fret cross entropy added to fret BCE. Zero preserves the baseline.
    pitch_ranking_weight : float, optional
        Equal-pitch cross-string competition added to full BCE; default zero.
    pitch_presence_weight : float, optional
        Sounding-pitch union loss weight; zero disables, standard E model domain.
    pitch_ranking_open_midi : list[int], optional
        Explicit corpus tuning required when pitch ranking is enabled.
    focal_gamma : float, optional
        Focusing exponent for fret and auxiliary BCE. Zero keeps the baseline loss.
    """

    def __init__(
        self,
        learning_rate: float = 1e-4,
        compile_model: bool = True,
        freeze_cnn: bool = False,
        positive_weight: float = 10.0,
        fret_threshold: float = 0.5,
        onset_threshold: float = 0.5,
        onset_loss_weight: float = 1.0,
        fret_loss_weight: float = 1.0,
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
        duration_weights: list[float] | None = None,
        focal_gamma: float = 0.0,
    ) -> None:
        super().__init__()
        if (
            isinstance(focal_gamma, bool)
            or not isinstance(focal_gamma, (int, float))
            or not math.isfinite(focal_gamma)
            or focal_gamma < 0
        ):
            raise ValueError("Focal gamma must be finite and nonnegative")
        self.focal_gamma = focal_gamma
        if (
            isinstance(fret_ranking_weight, bool)
            or not isinstance(fret_ranking_weight, (int, float))
            or not math.isfinite(fret_ranking_weight)
            or fret_ranking_weight < 0
        ):
            raise ValueError("Fret ranking weight must be finite and nonnegative")
        self.fret_ranking_weight = fret_ranking_weight
        validate_pitch_ranking_policy(pitch_ranking_weight, pitch_ranking_open_midi)
        validate_pitch_ranking_policy(pitch_presence_weight, [40, 45, 50, 55, 59, 64])
        self.pitch_presence_weight = pitch_presence_weight
        self.pitch_ranking_weight = pitch_ranking_weight
        self.pitch_ranking_open_midi = pitch_ranking_open_midi
        if auxiliary_role not in ("string_occupancy", "note_start"):
            raise ValueError("Unsupported auxiliary role")
        if auxiliary_role == "note_start" and auxiliary_positive_weight is None:
            raise ValueError("Note-start training requires an explicit positive weight")
        if auxiliary_positive_weight is not None and (
            isinstance(auxiliary_positive_weight, bool)
            or not isinstance(auxiliary_positive_weight, (int, float))
            or not math.isfinite(auxiliary_positive_weight)
            or auxiliary_positive_weight <= 0
        ):
            raise ValueError("Auxiliary positive weight must be finite and positive")
        if (
            auxiliary_role == "string_occupancy"
            and auxiliary_positive_weight is not None
        ):
            raise ValueError(
                "Historical occupancy uses the existing shared positive weight"
            )
        if (
            isinstance(release_loss_weight, bool)
            or not isinstance(release_loss_weight, (int, float))
            or not math.isfinite(release_loss_weight)
            or release_loss_weight < 0
        ):
            raise ValueError("Release loss weight must be finite and nonnegative")
        self.release_head_enabled = release_loss_weight > 0
        if self.release_head_enabled:
            if auxiliary_role != "note_start":
                raise ValueError("Release training requires note-start supervision")
            if (
                isinstance(release_positive_weight, bool)
                or not isinstance(release_positive_weight, (int, float))
                or not math.isfinite(release_positive_weight)
                or release_positive_weight <= 0
            ):
                raise ValueError(
                    "Release training requires an explicit positive weight"
                )
        elif release_positive_weight is not None:
            raise ValueError("Disabled release training cannot specify positive weight")
        self.release_loss_weight = release_loss_weight
        self.release_positive_weight = release_positive_weight
        self.attack_head_enabled = validate_attack_policy(
            attack_loss_weight, attack_positive_weight
        )
        if self.attack_head_enabled and auxiliary_role != "note_start":
            raise ValueError("Attack training requires note-start supervision")
        self.attack_loss_weight = attack_loss_weight
        self.attack_positive_weight = attack_positive_weight
        self.attack_ranking_enabled = validate_attack_ranking_policy(
            attack_ranking_weight,
            attack_ranking_margin,
            attack_enabled=self.attack_head_enabled,
        )
        self.attack_ranking_weight = attack_ranking_weight
        self.attack_ranking_margin = attack_ranking_margin
        self.auxiliary_role = auxiliary_role
        self.auxiliary_positive_weight = auxiliary_positive_weight
        self.duration_weights = (
            list(validate_duration_weights(duration_weights))
            if duration_weights is not None
            else None
        )
        if self.duration_weights is not None and auxiliary_role != "note_start":
            raise ValueError("Duration weighting requires note-start supervision")
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        self.compile_model = compile_model
        self.fret_threshold = fret_threshold
        self.onset_threshold = onset_threshold
        self.onset_loss_weight = onset_loss_weight
        self.fret_loss_weight = fret_loss_weight
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 1
            for value in (fret_threshold, onset_threshold)
        ):
            raise ValueError("Diagnostic thresholds must be finite numbers in [0, 1]")
        self.validation_counts = torch.zeros(9, dtype=torch.float64)
        self.note_start_counts = torch.zeros(3, dtype=torch.float64)
        self.release_counts = torch.zeros(3, dtype=torch.float64)
        self.attack_counts = torch.zeros(3, dtype=torch.float64)
        self.validation_batches = torch.zeros((), dtype=torch.int64)

        rnn_input_dim = _compute_rnn_input_dim(N_BINS_CQT)
        head_options = {}
        if self.release_head_enabled:
            head_options["release_head_enabled"] = True
        if self.attack_head_enabled:
            head_options["attack_head_enabled"] = True
        self.crnn = GuitarTabCRNN(rnn_input_dim=rnn_input_dim, **head_options)

        if freeze_cnn:
            self._freeze_cnn()

        # Loss function for multi-label binary classification with pos_weight
        positive_weight_tensor = torch.tensor(positive_weight, dtype=torch.float32)
        self.register_buffer("positive_weight", positive_weight_tensor)
        self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=positive_weight_tensor)

        # Constants for slicing fret logits
        self.fret_start = FRET_SILENCE_CLASS_OFFSET
        self.fret_end = FRET_SILENCE_CLASS_OFFSET + MAX_FRETS

    def _fret_objective(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        duration_targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Retain full BCE while optionally ranking unambiguous active frets."""
        loss = (
            self._primary_bce(logits, labels.float())
            if duration_targets is None
            else duration_weighted_bce(
                logits,
                labels,
                duration_targets,
                positive_weight=self.hparams.positive_weight,
                focal_gamma=self.focal_gamma,
            )
        )
        if self.fret_ranking_weight:
            loss = loss + self.fret_ranking_weight * active_fret_cross_entropy(
                logits, labels
            )
        if self.pitch_ranking_weight:
            loss = loss + self.pitch_ranking_weight * equal_pitch_ranking_loss(
                logits, labels, open_midi=self.pitch_ranking_open_midi
            )
        if self.pitch_presence_weight:
            loss = loss + self.pitch_presence_weight * pitch_presence_loss(
                logits, labels, open_midi=[40, 45, 50, 55, 59, 64]
            )
        return loss

    def _unpack_batch(
        self, batch: tuple[torch.Tensor, ...], *, training: bool = True
    ) -> tuple[torch.Tensor, ...]:
        expected = (
            (3 if self.auxiliary_role == "note_start" else 2)
            + int(self.release_head_enabled)
            + int(self.attack_head_enabled)
        )
        duration_enabled = training and self.duration_weights is not None
        expected += int(duration_enabled)
        if len(batch) != expected:
            raise ValueError("Batch does not match the declared auxiliary role")
        duration_targets = batch[-1] if duration_enabled else None
        if duration_enabled:
            batch = batch[:-1]
        features, labels = batch[:2]
        if duration_targets is not None and (
            duration_targets.shape != labels.shape
            or not duration_targets.is_floating_point()
            or not torch.isfinite(duration_targets).all()
            or not torch.all(duration_targets[labels == 0] == 0)
            or not torch.all(
                (duration_targets[labels == 1] >= 0.25)
                & (duration_targets[labels == 1] <= 4)
            )
        ):
            raise ValueError("Duration targets must align with occupancy labels")
        if self.auxiliary_role == "string_occupancy":
            return features, labels, (labels.sum(dim=-1) > 0).float()
        targets = batch[2]
        if targets.shape != labels.shape[:-1] or not torch.all(
            (targets == 0) | (targets == 1)
        ):
            raise ValueError(
                "Note-start targets must be aligned binary string/frame values"
            )
        if self.release_head_enabled:
            releases = batch[3]
            if releases.shape != targets.shape or not torch.all(
                (releases == 0) | (releases == 1)
            ):
                raise ValueError(
                    "Release targets must be aligned binary string/frame values"
                )
        output = (features, labels, targets.float())
        if self.release_head_enabled:
            output += (releases.float(),)
        if self.attack_head_enabled:
            attacks = batch[-1]
            if attacks.shape != labels.shape or not torch.all(
                (attacks == 0) | (attacks == 1)
            ):
                raise ValueError(
                    "Attack targets must be aligned binary string/fret/frame values"
                )
            output += (attacks.float(),)
        if duration_targets is not None:
            output += (duration_targets,)
        return output

    def _primary_bce(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not self.focal_gamma:
            return self.bce_loss(logits, targets)
        return weighted_bce(
            logits, targets, self.positive_weight, focal_gamma=self.focal_gamma
        )

    def _auxiliary_loss(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        if self.auxiliary_role == "string_occupancy":
            return self._primary_bce(logits, targets)
        return weighted_bce(
            logits,
            targets,
            logits.new_tensor(self.auxiliary_positive_weight),
            focal_gamma=self.focal_gamma,
        )

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Reject resuming a checkpoint with a different auxiliary meaning."""
        if (
            checkpoint.get("hyper_parameters", {}).get("focal_gamma", 0.0)
            != self.focal_gamma
        ):
            raise ValueError("Checkpoint focal gamma does not match the trainer")
        if checkpoint_duration_weights(checkpoint) != self.duration_weights:
            raise ValueError("Checkpoint duration weights do not match the trainer")
        if checkpoint_attack_enabled(checkpoint) != self.attack_head_enabled:
            raise ValueError("Checkpoint attack head does not match the trainer")
        if self.attack_head_enabled and (
            checkpoint["attack_loss_weight"] != self.attack_loss_weight
            or checkpoint["attack_positive_weight"] != self.attack_positive_weight
        ):
            raise ValueError("Checkpoint attack loss does not match the trainer")
        if (
            checkpoint.get("attack_ranking_weight", 0.0) != self.attack_ranking_weight
            or checkpoint.get("attack_ranking_margin", 0.0)
            != self.attack_ranking_margin
        ):
            raise ValueError("Checkpoint attack ranking does not match the trainer")
        if checkpoint_release_enabled(checkpoint) != self.release_head_enabled:
            raise ValueError("Checkpoint release head does not match the trainer")
        role = checkpoint_auxiliary_role(checkpoint)
        if role != self.auxiliary_role:
            raise ValueError("Checkpoint auxiliary role does not match the trainer")
        if (
            role == "note_start"
            and checkpoint.get("auxiliary_target_contract")
            != NOTE_ONSET_CONTRACT_VERSION
        ):
            raise ValueError("Checkpoint note-start contract does not match")

    def _freeze_cnn(self) -> None:
        """Freeze the 5-layer TabCNN to preserve learned feature extraction."""
        for param in self.crnn.cnn.parameters():
            param.requires_grad = False

    def setup(self, stage: str | None = None) -> None:
        """Setup called at the beginning of fit/test."""
        if self.compile_model:
            try:
                self.crnn = torch.compile(self.crnn)  # type: ignore[assignment]
                logger.info("Successfully wrapped model with torch.compile")
            except Exception as e:
                logger.warning(
                    f"Failed to compile model (normal on Windows/testing setups): {e}"
                )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Forward pass through the underlying CRNN.

        Parameters
        ----------
        x : torch.Tensor
            CQT features of shape (batch, frames, bins).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            onset_logits: (batch, frames, num_strings)
            fret_logits: (batch, frames, num_strings, num_classes)
        """
        # CRNN expects (batch, bins, frames) so transpose frames & bins
        x_transposed = x.transpose(1, 2)
        return self.crnn(x_transposed)

    def training_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> torch.Tensor:
        """Single training step.

        Parameters
        ----------
        batch : tuple[torch.Tensor, torch.Tensor]
            (features, labels) where features is (batch, frames, bins)
            and labels is (batch, frames, strings, frets).
        batch_idx : int
            Index of the batch.

        Returns
        -------
        torch.Tensor
            Scalar loss tensor.
        """
        unpacked = self._unpack_batch(batch)
        duration_targets = unpacked[-1] if self.duration_weights is not None else None
        if duration_targets is not None:
            unpacked = unpacked[:-1]
        features, labels, onset_targets = unpacked[:3]
        outputs = self(features)
        if len(outputs) != 2 + int(self.release_head_enabled) + int(
            self.attack_head_enabled
        ):
            raise ValueError("Model outputs do not match declared heads")
        onset_logits, fret_logits = outputs[:2]

        fret_logits_sliced = fret_logits[
            :, :, :DEFAULT_NUM_STRINGS, self.fret_start : self.fret_end
        ]

        loss_onset = self._auxiliary_loss(onset_logits, onset_targets)
        loss_frets = self._fret_objective(fret_logits_sliced, labels, duration_targets)

        total_loss = (self.onset_loss_weight * loss_onset) + (
            self.fret_loss_weight * loss_frets
        )
        if self.release_head_enabled:
            loss_release = torch.nn.functional.binary_cross_entropy_with_logits(
                outputs[2],
                unpacked[3],
                pos_weight=outputs[2].new_tensor(self.release_positive_weight),
            )
            total_loss = total_loss + self.release_loss_weight * loss_release
        if self.attack_head_enabled:
            loss_attack = note_attack_loss(
                outputs[-1], unpacked[-1], positive_weight=self.attack_positive_weight
            )
            total_loss = total_loss + self.attack_loss_weight * loss_attack
            if self.attack_ranking_enabled:
                total_loss = (
                    total_loss
                    + self.attack_ranking_weight
                    * attack_frame_ranking_loss(
                        outputs[-1], unpacked[-1], margin=self.attack_ranking_margin
                    )
                )

        self.log("train_loss", total_loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train_loss_onset", loss_onset, on_step=True)
        self.log("train_loss_frets", loss_frets, on_step=True)
        if self.attack_head_enabled:
            self.log("train_loss_attack", loss_attack, on_step=True)
        if self.release_head_enabled:
            self.log("train_loss_release", loss_release, on_step=True)

        return total_loss

    def validation_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> torch.Tensor:
        """Single validation step.

        Parameters
        ----------
        batch : tuple[torch.Tensor, torch.Tensor]
            (features, labels) where features is (batch, frames, bins)
            and labels is (batch, frames, strings, frets).
        batch_idx : int
            Index of the batch.

        Returns
        -------
        torch.Tensor
            Scalar validation loss tensor.
        """
        unpacked = self._unpack_batch(batch, training=False)
        features, labels, onset_targets = unpacked[:3]
        outputs = self(features)
        if len(outputs) != 2 + int(self.release_head_enabled) + int(
            self.attack_head_enabled
        ):
            raise ValueError("Model outputs do not match declared heads")
        onset_logits, fret_logits = outputs[:2]

        fret_logits_sliced = fret_logits[
            :, :, :DEFAULT_NUM_STRINGS, self.fret_start : self.fret_end
        ]

        loss_onset = self._auxiliary_loss(onset_logits, onset_targets)
        loss_frets = self._fret_objective(fret_logits_sliced, labels)
        total_loss = (self.onset_loss_weight * loss_onset) + (
            self.fret_loss_weight * loss_frets
        )
        if self.release_head_enabled:
            loss_release = torch.nn.functional.binary_cross_entropy_with_logits(
                outputs[2],
                unpacked[3],
                pos_weight=outputs[2].new_tensor(self.release_positive_weight),
            )
            total_loss = total_loss + self.release_loss_weight * loss_release
        if self.attack_head_enabled:
            loss_attack = note_attack_loss(
                outputs[-1], unpacked[-1], positive_weight=self.attack_positive_weight
            )
            total_loss = total_loss + self.attack_loss_weight * loss_attack
            if self.attack_ranking_enabled:
                total_loss = (
                    total_loss
                    + self.attack_ranking_weight
                    * attack_frame_ranking_loss(
                        outputs[-1], unpacked[-1], margin=self.attack_ranking_margin
                    )
                )

        if (
            not torch.isfinite(onset_logits).all()
            or not torch.isfinite(fret_logits_sliced).all()
            or not torch.isfinite(total_loss)
        ):
            raise ValueError("Nonfinite validation output cannot select a checkpoint")
        if not torch.all((labels == 0) | (labels == 1)):
            raise ValueError("Validation labels must be binary")
        occupancy_preds = torch.sigmoid(onset_logits) >= self.onset_threshold
        fret_preds = torch.sigmoid(fret_logits_sliced) >= self.fret_threshold
        truth = labels.bool()
        occupancy_truth = onset_targets.bool()
        values = [
            (fret_preds & truth).sum(),
            (fret_preds & ~truth).sum(),
            (~fret_preds & truth).sum(),
            torch.zeros((), device=labels.device, dtype=torch.float64),
            torch.zeros((), device=labels.device, dtype=torch.float64),
            torch.zeros((), device=labels.device, dtype=torch.float64),
            (occupancy_preds & occupancy_truth).sum(),
            (occupancy_preds & ~occupancy_truth).sum(),
            (~occupancy_preds & occupancy_truth).sum(),
        ]
        for pred, target in zip(fret_preds, truth):
            pred_onsets = pred & ~torch.cat((torch.zeros_like(pred[:1]), pred[:-1]))
            target_onsets = target & ~torch.cat(
                (torch.zeros_like(target[:1]), target[:-1])
            )
            matched, _, _ = match_onsets_one_to_one(
                pred_onsets, target_onsets, tolerance_frames=1
            )
            values[3] += matched
            values[4] += pred_onsets.sum()
            values[5] += target_onsets.sum()
        if self.auxiliary_role == "note_start":
            for prediction, target in zip(occupancy_preds, occupancy_truth):
                matched, _, _ = match_onsets_one_to_one(
                    prediction.unsqueeze(-1), target.unsqueeze(-1), tolerance_frames=1
                )
                self.note_start_counts.add_(
                    self.note_start_counts.new_tensor(
                        [matched, prediction.sum().item(), target.sum().item()]
                    )
                )
        if self.release_head_enabled:
            if not torch.isfinite(outputs[2]).all():
                raise ValueError("Nonfinite release output cannot select a checkpoint")
            for prediction, target in zip(
                torch.sigmoid(outputs[2]) >= 0.5, unpacked[3].bool()
            ):
                matched, _, _ = match_onsets_one_to_one(
                    prediction.unsqueeze(-1), target.unsqueeze(-1), tolerance_frames=1
                )
                self.release_counts.add_(
                    self.release_counts.new_tensor(
                        [matched, prediction.sum().item(), target.sum().item()]
                    )
                )
        if self.attack_head_enabled:
            for prediction, target in zip(
                torch.sigmoid(outputs[-1]) >= 0.5, unpacked[-1].bool()
            ):
                matched, _, _ = match_onsets_one_to_one(
                    prediction, target, tolerance_frames=1
                )
                self.attack_counts.add_(
                    self.attack_counts.new_tensor(
                        [matched, prediction.sum().item(), target.sum().item()]
                    )
                )
        self.validation_counts.add_(torch.stack(values).to(self.validation_counts))
        self.validation_batches.add_(1)

        self.log(
            "val_loss",
            total_loss,
            prog_bar=True,
            on_epoch=True,
            batch_size=labels.shape[0] * labels.shape[1],
        )

        return total_loss

    def on_validation_epoch_start(self) -> None:
        """Clear count accumulators, including after Lightning sanity validation."""
        self.validation_counts = torch.zeros(9, dtype=torch.float64, device=self.device)
        self.note_start_counts = torch.zeros(3, dtype=torch.float64, device=self.device)
        self.release_counts = torch.zeros(3, dtype=torch.float64, device=self.device)
        self.attack_counts = torch.zeros(3, dtype=torch.float64, device=self.device)
        self.validation_batches = torch.zeros((), dtype=torch.int64, device=self.device)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Identify the validation metric semantics used for checkpoint selection."""
        checkpoint["attack_head_enabled"] = self.attack_head_enabled
        checkpoint["attack_target_contract"] = (
            NOTE_ATTACK_CONTRACT_VERSION if self.attack_head_enabled else None
        )
        checkpoint["attack_loss_contract"] = (
            ATTACK_LOSS_VERSION if self.attack_head_enabled else None
        )
        checkpoint["attack_head_shape"] = [6, 20] if self.attack_head_enabled else None
        checkpoint["attack_loss_weight"] = self.attack_loss_weight
        checkpoint["duration_weights"] = self.duration_weights
        checkpoint["duration_weight_contract"] = (
            DURATION_WEIGHT_VERSION if self.duration_weights is not None else None
        )
        checkpoint["duration_validation_objective"] = (
            "unweighted-existing-objective-v1"
            if self.duration_weights is not None
            else None
        )
        checkpoint["attack_positive_weight"] = self.attack_positive_weight
        checkpoint["attack_ranking_weight"] = self.attack_ranking_weight
        checkpoint["attack_ranking_margin"] = self.attack_ranking_margin
        checkpoint["attack_ranking_contract"] = (
            ATTACK_RANKING_VERSION if self.attack_ranking_enabled else None
        )
        checkpoint["release_head_enabled"] = self.release_head_enabled
        checkpoint["release_target_contract"] = (
            NOTE_RELEASE_CONTRACT_VERSION if self.release_head_enabled else None
        )
        checkpoint["auxiliary_role"] = self.auxiliary_role
        checkpoint["auxiliary_target_contract"] = (
            NOTE_ONSET_CONTRACT_VERSION
            if self.auxiliary_role == "note_start"
            else "string-occupancy-v1"
        )
        checkpoint["validation_metric_version"] = VALIDATION_METRIC_VERSION
        checkpoint["validation_onset_tolerance_frames"] = 1
        checkpoint["validation_scope"] = (
            "independent training windows; not serving qualification"
        )

    def on_validation_epoch_end(self) -> None:
        """Publish F1 from pooled epoch counts after reducing distributed workers."""
        counts = self.validation_counts.clone()
        note_counts = self.note_start_counts.clone()
        release_counts = self.release_counts.clone()
        attack_counts = self.attack_counts.clone()
        batches = self.validation_batches.clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(note_counts, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(
                release_counts, op=torch.distributed.ReduceOp.SUM
            )
            torch.distributed.all_reduce(
                attack_counts, op=torch.distributed.ReduceOp.SUM
            )
            torch.distributed.all_reduce(batches, op=torch.distributed.ReduceOp.SUM)
        if not batches.item():
            raise ValueError("Empty validation cannot select a checkpoint")
        frame_denom = 2 * counts[0] + counts[1] + counts[2]
        onset_denom = counts[4] + counts[5]
        occupancy_denom = 2 * counts[6] + counts[7] + counts[8]
        metrics = {
            "val_f1_frets": 2 * counts[0] / frame_denom
            if frame_denom
            else counts.new_zeros(()),
            "val_f1_onset": 2 * counts[3] / onset_denom
            if onset_denom
            else counts.new_zeros(()),
            "val_f1_string_occupancy": 2 * counts[6] / occupancy_denom
            if occupancy_denom
            else counts.new_zeros(()),
        }
        if self.auxiliary_role == "note_start":
            metrics["val_f1_note_start_frames"] = metrics.pop("val_f1_string_occupancy")
            denominator = note_counts[1] + note_counts[2]
            metrics["val_f1_note_start_1frame"] = (
                2 * note_counts[0] / denominator
                if denominator
                else counts.new_zeros(())
            )
        if self.release_head_enabled:
            denominator = release_counts[1] + release_counts[2]
            metrics["val_f1_note_release_1frame"] = (
                2 * release_counts[0] / denominator
                if denominator
                else counts.new_zeros(())
            )
        if self.attack_head_enabled:
            denominator = attack_counts[1] + attack_counts[2]
            metrics["val_f1_note_attack_1frame"] = (
                2 * attack_counts[0] / denominator
                if denominator
                else counts.new_zeros(())
            )
        for name, value in metrics.items():
            self.log(
                name,
                value,
                prog_bar=name != "val_f1_string_occupancy",
                on_step=False,
                on_epoch=True,
                sync_dist=False,
            )

    def configure_optimizers(self) -> Any:
        """Configure optimizer and learning rate scheduler.

        Returns
        -------
        Any
            Dictionary containing AdamW optimizer and ReduceLROnPlateau scheduler.
        """
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.parameters()), lr=self.learning_rate
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
            },
        }
