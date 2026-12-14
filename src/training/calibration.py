from __future__ import annotations

from collections.abc import Sequence
import math
from numbers import Real
from typing import Any

import numpy as np
import torch

from src.training.metrics import windowed_tablature_metrics


def calibrate_thresholds(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    thresholds: list[float] | np.ndarray | None = None,
    onset_tolerance_frames: int = 1,
) -> dict[str, float]:
    """Find the optimal binary decision thresholds on validation data.

    Evaluates exact string-fret F1 and onset F1 across candidate thresholds
    without reading or leaking test partition ground-truth.

    Args:
        probabilities: Tensor of predicted probabilities of shape (frames, 6, 20)
            or (batch, frames, 6, 20).
        targets: Binary ground truth tensor of matching shape.
        thresholds: Candidate decision thresholds to evaluate.
        onset_tolerance_frames: Frame tolerance for onset matching.

    Returns:
        Dictionary containing optimal fret_threshold, onset_threshold,
        and corresponding validation metrics.
    """
    if thresholds is None:
        thresholds = [float(x) for x in np.linspace(0.1, 0.9, 17)]

    if len(thresholds) == 0:
        raise ValueError("At least one calibration threshold is required")
    if (
        not torch.isfinite(probabilities).all()
        or not ((probabilities >= 0) & (probabilities <= 1)).all()
    ):
        raise ValueError("Calibration probabilities must be finite and in [0, 1]")

    best_fret_threshold = 0.5
    best_fret_f1 = -1.0
    best_onset_f1 = -1.0
    best_playability = 1.0

    for thresh in thresholds:
        thresh = _confidence_number(thresh)
        bin_preds = (probabilities >= thresh).float()
        metrics = windowed_tablature_metrics(
            bin_preds,
            targets,
            onset_tolerance_frames=onset_tolerance_frames,
        )
        sf_f1 = metrics["string_fret_f1"]
        o_f1 = metrics["onset_f1"]
        playability = metrics["playability_violation_rate"]

        # Optimize primary metric: exact string-fret F1, breaking ties with onset F1
        if sf_f1 > best_fret_f1 or (
            abs(sf_f1 - best_fret_f1) < 1e-6 and o_f1 > best_onset_f1
        ):
            best_fret_f1 = sf_f1
            best_onset_f1 = o_f1
            best_playability = playability
            best_fret_threshold = float(thresh)

    # Secondary threshold search for onset probabilities if evaluated independently
    best_onset_threshold = best_fret_threshold

    return {
        "fret_threshold": best_fret_threshold,
        "onset_threshold": best_onset_threshold,
        "best_string_fret_f1": best_fret_f1,
        "best_onset_f1": best_onset_f1,
        "best_playability_violation_rate": best_playability,
    }


def apply_calibrated_predictions(
    fret_probs: torch.Tensor,
    fret_threshold: float = 0.5,
) -> torch.Tensor:
    """Binarize probability tensors using calibrated threshold.

    Args:
        fret_probs: Predicted probabilities tensor.
        fret_threshold: Calibrated decision threshold.

    Returns:
        Binary float tensor of same shape as fret_probs.
    """
    return (fret_probs >= fret_threshold).float()


CONFIDENCE_EVALUATION_VERSION = "explicit-confidence-fixed-policy-v1"


def _confidence_number(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError("Confidence and thresholds must be finite numbers in [0, 1]")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(
            "Confidence and thresholds must be finite numbers in [0, 1]"
        ) from exc
    if not 0 <= num <= 1 or not math.isfinite(num):
        raise ValueError("Confidence and thresholds must be finite numbers in [0, 1]")
    return num


def _binary_target(value: Any) -> int:
    if not isinstance(value, (Real, bool, np.bool_)) or value not in (0, 1):
        raise ValueError("Correctness targets must be explicit binary values")
    return 1 if value == 1 else 0


def compute_expected_calibration_error(
    probabilities: torch.Tensor | np.ndarray | Sequence[float],
    targets: torch.Tensor | np.ndarray | Sequence[int | float],
    n_bins: int = 10,
) -> dict[str, Any]:
    """Measure calibration on aligned explicit scores; empty evidence is unavailable."""
    if (
        isinstance(n_bins, bool)
        or not isinstance(n_bins, int)
        or not 1 <= n_bins <= 10000
    ):
        raise ValueError("n_bins must be an integer between 1 and 10000")
    if isinstance(probabilities, torch.Tensor):
        probabilities = probabilities.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
    raw_probs = np.asarray(probabilities, dtype=object)
    raw_targets = np.asarray(targets, dtype=object)
    if raw_probs.shape != raw_targets.shape:
        raise ValueError("Confidence and target shapes must match")
    probs = np.array([_confidence_number(v) for v in raw_probs.flat])
    corrects = np.array([_binary_target(v) for v in raw_targets.flat])
    if not len(probs):
        return {
            "ece": None,
            "mce": None,
            "sample_count": 0,
            "bin_accuracies": [],
            "bin_confidences": [],
            "bin_counts": [],
        }
    boundaries = np.linspace(0, 1, n_bins + 1)
    accuracies: list[float | None] = []
    confidences: list[float | None] = []
    counts: list[int] = []
    ece = 0.0
    mce = 0.0
    for i in range(n_bins):
        selected = (probs >= boundaries[i]) & (
            probs <= boundaries[i + 1] if i == n_bins - 1 else probs < boundaries[i + 1]
        )
        count = int(selected.sum())
        counts.append(count)
        if not count:
            accuracies.append(None)
            confidences.append(None)
            continue
        accuracy = float(corrects[selected].mean())
        confidence = float(probs[selected].mean())
        error = abs(accuracy - confidence)
        accuracies.append(accuracy)
        confidences.append(confidence)
        ece += count / len(probs) * error
        mce = max(mce, error)
    return {
        "ece": ece,
        "mce": mce,
        "sample_count": len(probs),
        "bin_accuracies": accuracies,
        "bin_confidences": confidences,
        "bin_counts": counts,
    }


def evaluate_confidence_policy(
    samples: list[dict[str, Any]],
    threshold: float = 0.75,
) -> dict[str, Any]:
    """Evaluate a fixed threshold against raw adapter correctness without fitting."""
    threshold = _confidence_number(threshold)
    scores: list[float] = []
    targets: list[int] = []
    for sample in samples:
        target = _binary_target(sample.get("is_correct"))
        score = sample.get("confidence")
        if score is None:
            continue
        scores.append(_confidence_number(score))
        targets.append(target)
    retained = [target for score, target in zip(scores, targets) if score >= threshold]
    count = len(samples)
    return {
        "contract_version": CONFIDENCE_EVALUATION_VERSION,
        "threshold": threshold,
        "threshold_fitted": False,
        "total_count": count,
        "unavailable_confidence_count": count - len(scores),
        "retained_count": len(retained),
        "fallback_count": count - len(retained),
        "retained_ratio": len(retained) / count if count else None,
        "fallback_ratio": (count - len(retained)) / count if count else None,
        "retained_accuracy": sum(retained) / len(retained) if retained else None,
        **compute_expected_calibration_error(scores, targets),
    }


def calibrate_confidence_threshold(
    predictions_with_confidence: list[dict[str, Any]],
    default_threshold: float = 0.75,
    candidate_thresholds: list[float] | None = None,
    *,
    split: str,
) -> dict[str, Any]:
    """Fit on explicitly designated validation samples using raw adapter correctness.

    The caller must prove split provenance separately. This API checks the declared
    split and cannot establish recording independence or musical qualification.
    """
    if split != "validation":
        raise ValueError("Confidence threshold fitting requires the validation split")
    default = evaluate_confidence_policy(predictions_with_confidence, default_threshold)
    candidates = (
        [float(x) for x in np.linspace(0.5, 0.95, 10)]
        if candidate_thresholds is None
        else candidate_thresholds
    )
    if not candidates:
        raise ValueError("At least one candidate threshold is required")
    candidates = sorted({_confidence_number(v) for v in candidates})
    if not default["sample_count"]:
        return {
            **default,
            "optimal_threshold": default["threshold"],
            "fit_split": split,
            "fit_status": "insufficient_evidence",
        }
    policies = [
        evaluate_confidence_policy(predictions_with_confidence, v) for v in candidates
    ]
    best = max(
        policies,
        key=lambda p: 1.5 * (p["retained_accuracy"] or 0.0) + 0.5 * p["retained_ratio"],
    )
    return {
        **best,
        "optimal_threshold": best["threshold"],
        "threshold_fitted": True,
        "fit_split": split,
        "fit_status": "fitted",
        "selection_objective": "1.5 * retained_accuracy + 0.5 * retained_ratio",
        "candidate_thresholds": candidates,
    }


def safe_fallback_selector(
    crnn_prediction: Any,
    gemma_prediction: Any,
    confidence_score: float | None,
    confidence_threshold: float = 0.75,
    is_valid_json: bool = True,
) -> tuple[Any, str]:
    """Retain the baseline unless JSON validity and explicit confidence admit an edit."""
    threshold = _confidence_number(confidence_threshold)
    if is_valid_json is not True:
        return crnn_prediction, "FALLBACK_MALFORMED_JSON"
    if confidence_score is None:
        return crnn_prediction, "FALLBACK_UNAVAILABLE_CONFIDENCE"
    try:
        score = _confidence_number(confidence_score)
    except ValueError:
        return crnn_prediction, "FALLBACK_INVALID_CONFIDENCE"
    if score < threshold:
        return (
            crnn_prediction,
            f"FALLBACK_LOW_CONFIDENCE_{round(score, 3)}_LT_{threshold}",
        )
    return gemma_prediction, "RETAINED_GEMMA"
