"""Tablature transcription metrics, deterministic per-song evaluation, and acceptance gates."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import json
import re
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field
import torch


ONSET_METRIC_VERSION = "max-cardinality-min-distance-v2"


class SongTablatureMetrics(BaseModel):
    """Deterministic tablature evaluation metrics for one song."""

    model_config = ConfigDict(extra="forbid")

    onset_metric_version: str | None = Field(
        default=None,
        description="Onset matcher version; absent for historical reports.",
    )

    song_id: str = Field(..., description="Unique song identifier.")
    string_fret_precision: float = Field(..., ge=0.0, le=1.0)
    string_fret_recall: float = Field(..., ge=0.0, le=1.0)
    string_fret_f1: float = Field(..., ge=0.0, le=1.0)
    onset_precision: float = Field(..., ge=0.0, le=1.0)
    onset_recall: float = Field(..., ge=0.0, le=1.0)
    onset_f1: float = Field(..., ge=0.0, le=1.0)
    onset_f1_25ms: float = Field(default=0.0, ge=0.0, le=1.0)
    onset_f1_50ms: float = Field(default=0.0, ge=0.0, le=1.0)
    onset_f1_100ms: float = Field(default=0.0, ge=0.0, le=1.0)
    pitch_precision: float = Field(default=0.0, ge=0.0, le=1.0)
    pitch_recall: float = Field(default=0.0, ge=0.0, le=1.0)
    pitch_f1: float = Field(default=0.0, ge=0.0, le=1.0)
    playability_violation_rate: float = Field(..., ge=0.0, le=1.0)
    false_additions_count: int = Field(..., ge=0)
    false_additions_rate: float = Field(default=0.0, ge=0.0)
    onset_regression_rate: float = Field(default=0.0, ge=0.0)
    total_predicted_notes: int = Field(..., ge=0)
    total_target_notes: int = Field(..., ge=0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    peak_vram_mb: float | None = Field(default=None, ge=0.0)
    confidence_score: float | None = Field(default=None, ge=0.0, le=1.0)


class CorpusEvaluationReport(BaseModel):
    """Evaluation report consolidating per-song evidence and acceptance decisions."""

    model_config = ConfigDict(extra="forbid")

    onset_metric_version: str | None = Field(
        default=None,
        description="Onset matcher version; absent for historical reports.",
    )

    model_id: str = Field(..., description="Model identifier under evaluation.")
    dataset_version: str = Field(default="1.0.0", description="Corpus version.")
    split: str = Field(default="test", description="Dataset split partition.")
    checkpoint_sha256: str | None = Field(
        default=None, description="Model checkpoint hash."
    )
    prompt_hash: str | None = Field(default=None, description="Prompt schema hash.")
    runtime_version: str = Field(
        default="pytorch", description="Runtime framework version."
    )
    aggregate_metrics: dict[str, float] = Field(
        default_factory=dict, description="Mean metrics across all songs in split."
    )
    confidence_intervals: dict[str, list[float]] = Field(
        default_factory=dict,
        description="Bootstrap 95% confidence intervals [lower, upper].",
    )
    baseline_comparisons: dict[str, dict[str, float]] = Field(
        default_factory=dict,
        description="Comparative metrics across reference baselines.",
    )
    calibration_summary: dict[str, Any] = Field(
        default_factory=dict,
        description="Expected calibration error and optimal fallback threshold.",
    )
    per_song_metrics: dict[str, SongTablatureMetrics] = Field(
        default_factory=dict, description="Song-level diagnostic breakdown."
    )
    decision: Literal["GO", "NO_GO", "NEEDS_IMPROVEMENT"] = Field(
        default="NEEDS_IMPROVEMENT", description="Release gate decision."
    )
    decision_reasons: list[str] = Field(
        default_factory=list, description="Rationale for release decision."
    )


def calculate_metrics(
    preds: torch.Tensor, targets: torch.Tensor, epsilon: float = 1e-8
) -> dict[str, float]:
    """Calculate precision, recall, and F1-score for binary tensors.

    Parameters
    ----------
    preds : torch.Tensor
        Binary predictions (0 or 1) of any shape.
    targets : torch.Tensor
        Binary ground-truth targets (0 or 1) of the same shape as preds.
    epsilon : float, optional
        Small constant to prevent division by zero, by default 1e-8.

    Returns
    -------
    dict[str, float]
        Dictionary containing 'precision', 'recall', and 'f1' float values.
    """
    preds_f = preds.float()
    targets_f = targets.float()

    tp = (preds_f * targets_f).sum()
    fp = (preds_f * (1.0 - targets_f)).sum()
    fn = ((1.0 - preds_f) * targets_f).sum()

    precision = tp / (tp + fp + epsilon)
    recall = tp / (tp + fn + epsilon)
    f1 = 2 * (precision * recall) / (precision + recall + epsilon)

    return {
        "precision": float(precision.item()),
        "recall": float(recall.item()),
        "f1": float(f1.item()),
    }


_Onset = TypeVar("_Onset", int, float)


def _match_sorted_onsets(
    predictions: list[_Onset], targets: list[_Onset], tolerance: _Onset
) -> list[tuple[_Onset, _Onset]]:
    """Find a maximum-size, minimum-distance monotone matching of sorted onsets.

    Sparse dynamic programming stores the best strictly earlier prediction
    prefix in a Fenwick tree. Updates are delayed until the next target so
    neither side can be reused. Equal scores prefer earlier-created states.
    Returns (prediction_frame, target_frame) pairs in chronological order.
    """
    nodes: list[tuple[int, Any, int, Any, Any]] = [(0, 0, 0, -1, -1)]
    tree = [0] * (len(predictions) + 1)

    def better(first: int, second: int) -> int:
        a, b = nodes[first], nodes[second]
        return first if (a[0], -a[1], -first) > (b[0], -b[1], -second) else second

    def query(stop: int) -> int:
        best = 0
        while stop > 0:
            best = better(best, tree[stop])
            stop -= stop & -stop
        return best

    for target in targets:
        pending = []
        lower = bisect_left(predictions, target - tolerance)
        upper = bisect_right(predictions, target + tolerance)
        for index in range(lower, upper):
            previous = query(index)
            count, distance, *_ = nodes[previous]
            nodes.append(
                (
                    count + 1,
                    distance + abs(predictions[index] - target),
                    previous,
                    predictions[index],
                    target,
                )
            )
            pending.append((index + 1, len(nodes) - 1))
        for index, node in pending:
            while index < len(tree):
                tree[index] = better(tree[index], node)
                index += index & -index

    result: list[tuple[_Onset, _Onset]] = []
    node = query(len(predictions))
    while node:
        _, _, previous, prediction, target = nodes[node]
        result.append((prediction, target))
        node = previous
    return result[::-1]


def match_onsets_one_to_one(
    onset_predictions: torch.Tensor,
    onset_targets: torch.Tensor,
    tolerance_frames: int = 1,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Perform deterministic one-to-one onset matching per (string, fret).

    Maximize the number of pairs within *tolerance_frames*, then minimize
    total absolute temporal displacement with deterministic tie-breaking.
    Each target and prediction is matched at most once.

    Args:
        onset_predictions: Binary or boolean tensor of shape ``(frames, strings, frets)``.
        onset_targets: Binary or boolean tensor of shape ``(frames, strings, frets)``.
        tolerance_frames: Maximum allowable frame displacement for matching.

    Returns:
        A tuple of ``(true_positives, matched_predictions, matched_targets)``, where
        ``matched_predictions`` and ``matched_targets`` are boolean tensors indicating
        which onsets were successfully paired.
    """
    if onset_predictions.shape != onset_targets.shape or onset_predictions.ndim != 3:
        raise ValueError("onset tensors must share shape (frames, strings, frets)")
    if tolerance_frames < 0:
        raise ValueError("tolerance_frames must be non-negative")

    bool_preds = onset_predictions.bool()
    bool_targets = onset_targets.bool()

    matched_predictions = torch.zeros_like(bool_preds)
    matched_targets = torch.zeros_like(bool_targets)

    target_indices = bool_targets.nonzero(as_tuple=False).tolist()
    pred_indices = bool_preds.nonzero(as_tuple=False).tolist()

    if not target_indices or not pred_indices:
        return 0, matched_predictions, matched_targets

    targets_by_channel: dict[tuple[int, int], list[int]] = {}
    for f, s, fr in target_indices:
        targets_by_channel.setdefault((s, fr), []).append(f)

    preds_by_channel: dict[tuple[int, int], list[int]] = {}
    for f, s, fr in pred_indices:
        preds_by_channel.setdefault((s, fr), []).append(f)

    total_tp = 0
    matched_t_list: list[list[int]] = []
    matched_p_list: list[list[int]] = []

    for (s, fr), t_frames in targets_by_channel.items():
        p_frames = preds_by_channel.get((s, fr))
        if not p_frames:
            continue

        for p_f, t_f in _match_sorted_onsets(p_frames, t_frames, tolerance_frames):
            matched_t_list.append([t_f, s, fr])
            matched_p_list.append([p_f, s, fr])
            total_tp += 1

    if total_tp > 0:
        t_idx = torch.tensor(
            matched_t_list, device=onset_targets.device, dtype=torch.long
        )
        p_idx = torch.tensor(
            matched_p_list, device=onset_predictions.device, dtype=torch.long
        )
        matched_targets[t_idx[:, 0], t_idx[:, 1], t_idx[:, 2]] = True
        matched_predictions[p_idx[:, 0], p_idx[:, 1], p_idx[:, 2]] = True

    return total_tp, matched_predictions, matched_targets


def tablature_metrics(
    predictions: torch.Tensor, targets: torch.Tensor, onset_tolerance_frames: int = 1
) -> dict[str, float]:
    """Calculate exact string/fret, onset, and playability metrics.

    Args:
        predictions: Binary tensor shaped ``(frames, strings, frets)``.
        targets: Ground-truth tensor with the same shape.
        onset_tolerance_frames: Maximum onset displacement counted as a match.

    Returns:
        Exact note metrics, onset F1, and the fraction of invalid frames.
    """
    if predictions.shape != targets.shape or predictions.ndim != 3:
        raise ValueError("tablature tensors must share shape (frames, strings, frets)")

    binary_predictions = predictions.bool()
    binary_targets = targets.bool()
    metrics = calculate_metrics(binary_predictions, binary_targets)

    onset_predictions = binary_predictions & ~torch.cat(
        (torch.zeros_like(binary_predictions[:1]), binary_predictions[:-1]), dim=0
    )
    onset_targets = binary_targets & ~torch.cat(
        (torch.zeros_like(binary_targets[:1]), binary_targets[:-1]), dim=0
    )

    onset_tp, _, _ = match_onsets_one_to_one(
        onset_predictions, onset_targets, tolerance_frames=onset_tolerance_frames
    )

    total_pred_onsets = float(onset_predictions.sum().item())
    total_target_onsets = float(onset_targets.sum().item())

    onset_precision = onset_tp / total_pred_onsets if total_pred_onsets > 0.0 else 0.0
    onset_recall = onset_tp / total_target_onsets if total_target_onsets > 0.0 else 0.0
    onset_f1 = (
        2 * onset_precision * onset_recall / (onset_precision + onset_recall)
        if (onset_precision + onset_recall) > 0.0
        else 0.0
    )

    notes_per_string = binary_predictions.sum(dim=-1)
    multi_fret = (notes_per_string > 1).any(dim=-1)
    fret_grid = torch.arange(predictions.shape[-1], device=predictions.device)
    active_frets = binary_predictions * fret_grid
    highest = active_frets.max(dim=-1).values.max(dim=-1).values
    masked = torch.where(binary_predictions, fret_grid, predictions.shape[-1])
    lowest = masked.min(dim=-1).values.min(dim=-1).values
    fret_span = torch.where(lowest == predictions.shape[-1], 0, highest - lowest)
    invalid_frames = multi_fret | (fret_span > 5)

    return {
        "string_fret_precision": metrics["precision"],
        "string_fret_recall": metrics["recall"],
        "string_fret_f1": metrics["f1"],
        "onset_f1": onset_f1,
        "playability_violation_rate": float(invalid_frames.float().mean().item()),
    }


def windowed_tablature_metrics(
    predictions: torch.Tensor, targets: torch.Tensor, onset_tolerance_frames: int = 1
) -> dict[str, float]:
    """Pool frame and onset counts without matching across independent windows."""
    if predictions.shape != targets.shape or predictions.ndim not in (3, 4):
        raise ValueError("Windowed tensors must share shape (windows, frames, 6, 20)")
    if predictions.shape[-2:] != (6, 20) or not predictions.numel():
        raise ValueError(
            "Windowed tensors must contain frames with six strings and 20 frets"
        )
    if (
        isinstance(onset_tolerance_frames, bool)
        or not isinstance(onset_tolerance_frames, int)
        or onset_tolerance_frames < 0
    ):
        raise ValueError("Onset tolerance must be a nonnegative integer")
    for tensor in (predictions, targets):
        if not torch.all((tensor == 0) | (tensor == 1)):
            raise ValueError("Windowed metrics require binary tensors")
    pred_windows = predictions.unsqueeze(0) if predictions.ndim == 3 else predictions
    target_windows = targets.unsqueeze(0) if targets.ndim == 3 else targets
    exact = calculate_metrics(predictions, targets)
    matched = predicted = reference = 0
    invalid_rate = 0.0
    for pred, target in zip(pred_windows.bool(), target_windows.bool()):
        pred_onsets = pred & ~torch.cat((torch.zeros_like(pred[:1]), pred[:-1]))
        target_onsets = target & ~torch.cat((torch.zeros_like(target[:1]), target[:-1]))
        count, _, _ = match_onsets_one_to_one(
            pred_onsets, target_onsets, onset_tolerance_frames
        )
        matched += count
        predicted += int(pred_onsets.sum())
        reference += int(target_onsets.sum())
        invalid_rate += tablature_metrics(pred, target, onset_tolerance_frames)[
            "playability_violation_rate"
        ]
    return {
        "string_fret_precision": exact["precision"],
        "string_fret_recall": exact["recall"],
        "string_fret_f1": exact["f1"],
        "onset_f1": 2 * matched / (predicted + reference)
        if predicted + reference
        else 0.0,
        "playability_violation_rate": invalid_rate / len(pred_windows),
    }


def compute_onset_f1_at_tolerance(
    onset_predictions: torch.Tensor,
    onset_targets: torch.Tensor,
    tolerance_frames: int = 1,
) -> float:
    """Compute onset F1 at a specific frame tolerance."""
    if onset_predictions.shape != onset_targets.shape or onset_predictions.ndim != 3:
        raise ValueError("onset tensors must share shape (frames, strings, frets)")
    if tolerance_frames < 0:
        raise ValueError("tolerance_frames must be non-negative")

    onset_tp, _, _ = match_onsets_one_to_one(
        onset_predictions, onset_targets, tolerance_frames=tolerance_frames
    )

    total_pred = float(onset_predictions.bool().sum().item())
    total_target = float(onset_targets.bool().sum().item())

    if total_pred == 0.0 or total_target == 0.0 or onset_tp == 0:
        return 0.0

    prec = onset_tp / total_pred
    rec = onset_tp / total_target
    return float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0


def compute_pitch_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    tuning: list[int] | None = None,
) -> dict[str, float]:
    """Compute precision, recall, and F1 collapsed onto MIDI pitches."""
    standard_tuning = tuning or [40, 45, 50, 55, 59, 64]
    frames, strings, frets = predictions.shape

    pred_pitch = torch.zeros((frames, 128), dtype=torch.bool, device=predictions.device)
    target_pitch = torch.zeros((frames, 128), dtype=torch.bool, device=targets.device)

    for s in range(strings):
        base_pitch = standard_tuning[s]
        for fr in range(frets):
            midi_pitch = base_pitch + fr
            if midi_pitch < 128:
                pred_pitch[:, midi_pitch] |= predictions[:, s, fr].bool()
                target_pitch[:, midi_pitch] |= targets[:, s, fr].bool()

    return calculate_metrics(pred_pitch, target_pitch)


def compute_bootstrap_confidence_interval(
    values: list[float],
    num_bootstrap: int = 500,
    ci: float = 0.95,
    seed: int = 42,
) -> list[float]:
    """Compute empirical bootstrap confidence interval for a metric list."""
    if not values:
        return [0.0, 0.0]
    if len(values) == 1:
        v = round(float(values[0]), 4)
        return [v, v]

    import numpy as np

    rng = np.random.default_rng(seed)
    arr = np.array(values, dtype=np.float32)
    indices = rng.integers(0, len(arr), size=(num_bootstrap, len(arr)))
    sample_means = np.mean(arr[indices], axis=1)

    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(sample_means, alpha * 100))
    upper = float(np.percentile(sample_means, (1.0 - alpha) * 100))
    return [round(lower, 4), round(upper, 4)]


def evaluate_song_tablature(
    song_id: str,
    predictions: torch.Tensor,
    targets: torch.Tensor,
    onset_tolerance_frames: int = 1,
    latency_ms: float | None = None,
    peak_vram_mb: float | None = None,
    confidence_score: float | None = None,
) -> SongTablatureMetrics:
    """Produce deterministic evaluation metrics for a single song."""
    if predictions.shape != targets.shape or predictions.ndim != 3:
        raise ValueError(
            "predictions and targets must have shape (frames, strings, frets)"
        )

    binary_predictions = predictions.bool()
    binary_targets = targets.bool()
    raw_metrics = calculate_metrics(binary_predictions, binary_targets)

    onset_predictions = binary_predictions & ~torch.cat(
        (torch.zeros_like(binary_predictions[:1]), binary_predictions[:-1]), dim=0
    )
    onset_targets = binary_targets & ~torch.cat(
        (torch.zeros_like(binary_targets[:1]), binary_targets[:-1]), dim=0
    )

    onset_tp, matched_predictions, matched_targets = match_onsets_one_to_one(
        onset_predictions, onset_targets, tolerance_frames=onset_tolerance_frames
    )

    total_pred_onsets = int(onset_predictions.sum().item())
    total_target_onsets = int(onset_targets.sum().item())

    onset_precision = (
        onset_tp / float(total_pred_onsets) if total_pred_onsets > 0 else 0.0
    )
    onset_recall = (
        onset_tp / float(total_target_onsets) if total_target_onsets > 0 else 0.0
    )
    onset_f1 = (
        2 * onset_precision * onset_recall / (onset_precision + onset_recall)
        if (onset_precision + onset_recall) > 0.0
        else 0.0
    )

    onset_f1_25ms = compute_onset_f1_at_tolerance(
        onset_predictions, onset_targets, tolerance_frames=1
    )
    onset_f1_50ms = compute_onset_f1_at_tolerance(
        onset_predictions, onset_targets, tolerance_frames=2
    )
    onset_f1_100ms = compute_onset_f1_at_tolerance(
        onset_predictions, onset_targets, tolerance_frames=4
    )

    pitch_metrics = compute_pitch_metrics(binary_predictions, binary_targets)

    false_additions = int((onset_predictions & ~matched_predictions).sum().item())
    false_additions_rate = false_additions / max(1.0, float(total_pred_onsets))
    missed_onsets = int((onset_targets & ~matched_targets).sum().item())
    onset_regression_rate = missed_onsets / max(1.0, float(total_target_onsets))

    notes_per_string = binary_predictions.sum(dim=-1)
    multi_fret = (notes_per_string > 1).any(dim=-1)
    fret_grid = torch.arange(predictions.shape[-1], device=predictions.device)
    active_frets = binary_predictions * fret_grid
    highest = active_frets.max(dim=-1).values.max(dim=-1).values
    masked = torch.where(binary_predictions, fret_grid, predictions.shape[-1])
    lowest = masked.min(dim=-1).values.min(dim=-1).values
    fret_span = torch.where(lowest == predictions.shape[-1], 0, highest - lowest)
    invalid_frames = multi_fret | (fret_span > 5)

    return SongTablatureMetrics(
        onset_metric_version=ONSET_METRIC_VERSION,
        song_id=song_id,
        string_fret_precision=raw_metrics["precision"],
        string_fret_recall=raw_metrics["recall"],
        string_fret_f1=raw_metrics["f1"],
        onset_precision=onset_precision,
        onset_recall=onset_recall,
        onset_f1=onset_f1,
        onset_f1_25ms=onset_f1_25ms,
        onset_f1_50ms=onset_f1_50ms,
        onset_f1_100ms=onset_f1_100ms,
        pitch_precision=pitch_metrics["precision"],
        pitch_recall=pitch_metrics["recall"],
        pitch_f1=pitch_metrics["f1"],
        playability_violation_rate=float(invalid_frames.float().mean().item()),
        false_additions_count=false_additions,
        false_additions_rate=round(false_additions_rate, 4),
        onset_regression_rate=round(onset_regression_rate, 4),
        total_predicted_notes=total_pred_onsets,
        total_target_notes=total_target_onsets,
        latency_ms=latency_ms,
        peak_vram_mb=peak_vram_mb,
        confidence_score=confidence_score,
    )


def evaluate_corpus_predictions(
    per_song_data: dict[str, tuple[torch.Tensor, torch.Tensor]],
    model_id: str,
    split: str = "test",
    checkpoint_sha256: str | None = None,
    baseline_report: CorpusEvaluationReport | None = None,
    min_f1_improvement: float = 0.03,
    max_playability_increase: float = 0.0,
) -> CorpusEvaluationReport:
    """Evaluate a batch of song predictions and determine the release gate decision."""
    if not per_song_data:
        raise ValueError("per_song_data cannot be empty")

    per_song_metrics: dict[str, SongTablatureMetrics] = {}
    for song_id, (preds, targets) in per_song_data.items():
        per_song_metrics[song_id] = evaluate_song_tablature(song_id, preds, targets)

    n_songs = len(per_song_metrics)
    mean_sf_f1 = sum(m.string_fret_f1 for m in per_song_metrics.values()) / n_songs
    mean_onset_f1 = sum(m.onset_f1 for m in per_song_metrics.values()) / n_songs
    mean_onset_25ms = sum(m.onset_f1_25ms for m in per_song_metrics.values()) / n_songs
    mean_onset_50ms = sum(m.onset_f1_50ms for m in per_song_metrics.values()) / n_songs
    mean_onset_100ms = (
        sum(m.onset_f1_100ms for m in per_song_metrics.values()) / n_songs
    )
    mean_pitch_f1 = sum(m.pitch_f1 for m in per_song_metrics.values()) / n_songs
    mean_playability = (
        sum(m.playability_violation_rate for m in per_song_metrics.values()) / n_songs
    )
    mean_false_additions_rate = (
        sum(m.false_additions_rate for m in per_song_metrics.values()) / n_songs
    )
    mean_onset_regression_rate = (
        sum(m.onset_regression_rate for m in per_song_metrics.values()) / n_songs
    )

    sf_f1_list = [m.string_fret_f1 for m in per_song_metrics.values()]
    onset_f1_list = [m.onset_f1 for m in per_song_metrics.values()]
    playability_list = [m.playability_violation_rate for m in per_song_metrics.values()]

    confidence_intervals = {
        "string_fret_f1": compute_bootstrap_confidence_interval(sf_f1_list),
        "onset_f1": compute_bootstrap_confidence_interval(onset_f1_list),
        "playability_violation_rate": compute_bootstrap_confidence_interval(
            playability_list
        ),
    }

    aggregate = {
        "mean_string_fret_f1": float(round(mean_sf_f1, 4)),
        "mean_onset_f1": float(round(mean_onset_f1, 4)),
        "mean_onset_f1_25ms": float(round(mean_onset_25ms, 4)),
        "mean_onset_f1_50ms": float(round(mean_onset_50ms, 4)),
        "mean_onset_f1_100ms": float(round(mean_onset_100ms, 4)),
        "mean_pitch_f1": float(round(mean_pitch_f1, 4)),
        "mean_playability_violation_rate": float(round(mean_playability, 4)),
        "mean_false_additions_rate": float(round(mean_false_additions_rate, 4)),
        "mean_onset_regression_rate": float(round(mean_onset_regression_rate, 4)),
    }

    decision: Literal["GO", "NO_GO", "NEEDS_IMPROVEMENT"] = "GO"
    reasons: list[str] = []

    baseline_comparisons: dict[str, dict[str, float]] = {}
    if baseline_report is not None:
        base_sf_f1 = baseline_report.aggregate_metrics.get("mean_string_fret_f1", 0.0)
        base_playability = baseline_report.aggregate_metrics.get(
            "mean_playability_violation_rate", 0.0
        )
        base_onset_f1 = baseline_report.aggregate_metrics.get("mean_onset_f1", 0.0)

        baseline_comparisons[baseline_report.model_id] = {
            "baseline_string_fret_f1": base_sf_f1,
            "f1_gain": float(round(mean_sf_f1 - base_sf_f1, 4)),
            "baseline_playability_violation_rate": base_playability,
            "playability_diff": float(round(mean_playability - base_playability, 4)),
        }
        if baseline_report.onset_metric_version == ONSET_METRIC_VERSION:
            baseline_comparisons[baseline_report.model_id].update(
                baseline_onset_f1=base_onset_f1,
                onset_f1_diff=float(round(mean_onset_f1 - base_onset_f1, 4)),
            )
        else:
            decision = "NO_GO"
            reasons.append(
                "Baseline onset metric version is absent or incompatible; "
                "regenerate it before comparing onset scores."
            )

        f1_gain = mean_sf_f1 - base_sf_f1
        if f1_gain < min_f1_improvement:
            decision = "NO_GO"
            reasons.append(
                f"F1 gain ({f1_gain:+.4f}) is below the required improvement threshold (+{min_f1_improvement:.4f})"
            )

        playability_diff = mean_playability - base_playability
        if playability_diff > max_playability_increase:
            decision = "NO_GO"
            reasons.append(
                f"Playability violation rate increased by {playability_diff:+.4f} relative to baseline"
            )

    if not reasons:
        reasons.append("Model satisfies all acceptance criteria.")

    return CorpusEvaluationReport(
        onset_metric_version=ONSET_METRIC_VERSION,
        model_id=model_id,
        split=split,
        checkpoint_sha256=checkpoint_sha256,
        aggregate_metrics=aggregate,
        confidence_intervals=confidence_intervals,
        baseline_comparisons=baseline_comparisons,
        per_song_metrics=per_song_metrics,
        decision=decision,
        decision_reasons=reasons,
    )


def parse_thinking_response(text: str) -> tuple[str, str]:
    """Extract `<think>...</think>` reasoning blocks and isolate the JSON output payload."""
    if not text:
        return "", ""

    think_pattern = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
    match = think_pattern.search(text)

    if match:
        reasoning = match.group(1).strip()
        json_payload = think_pattern.sub("", text).strip()
    else:
        reasoning = ""
        json_payload = text.strip()

    code_block_pattern = re.compile(
        r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE
    )
    code_match = code_block_pattern.search(json_payload)
    if code_match:
        json_payload = code_match.group(1).strip()

    return reasoning, json_payload


def evaluate_thinking_generation(
    completion: str,
) -> dict[str, Any]:
    """Evaluate model completion by separating thinking reasoning logic from JSON output."""
    reasoning, json_str = parse_thinking_response(completion)
    has_reasoning = len(reasoning) > 0

    json_data: Any = None
    is_valid_json = False

    if json_str:
        try:
            json_data = json.loads(json_str)
            is_valid_json = True
        except (json.JSONDecodeError, TypeError):
            is_valid_json = False

    mode_collapsed = not has_reasoning or not is_valid_json

    return {
        "has_reasoning": has_reasoning,
        "reasoning": reasoning,
        "json_payload": json_str,
        "json_data": json_data,
        "is_valid_json": is_valid_json,
        "mode_collapsed": mode_collapsed,
    }
