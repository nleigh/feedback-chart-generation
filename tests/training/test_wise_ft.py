"""Verify WiSE-FT blending and EMA weight policies on plain state dicts."""

from __future__ import annotations

import warnings

import pytest
import torch

from src.training.wise_ft import EMAWeights, interpolate_wise_ft


class _WeightTracker(torch.nn.Module):
    """Minimal parameter-and-buffer model for EMA policy checks."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(3))
        self.register_buffer("step", torch.zeros(1))


def _state(weight: torch.Tensor) -> dict[str, torch.Tensor]:
    return {"weight": weight}


def test_blend_uses_complementary_weights() -> None:
    """Blend with (1 - alpha) pretrained weight and alpha finetuned weight."""
    base = _state(torch.tensor([1.0, 2.0]))
    fine = _state(torch.tensor([3.0, 4.0]))
    blended = interpolate_wise_ft(base, fine, 0.25)
    assert torch.allclose(blended["weight"], torch.tensor([1.5, 2.5]))
    assert torch.equal(interpolate_wise_ft(base, fine, 0.0)["weight"], base["weight"])


@pytest.mark.parametrize("alpha", [-0.1, 1.5, float("nan"), float("inf")])
def test_alpha_bounds_are_enforced(alpha: float) -> None:
    """Reject alpha values outside the closed unit interval."""
    base = _state(torch.tensor([1.0]))
    fine = _state(torch.tensor([3.0]))
    with pytest.raises(ValueError, match="alpha must be in"):
        interpolate_wise_ft(base, fine, alpha, allow_unblended=True)


def test_unblended_weights_warn_before_promotion() -> None:
    """Warn that alpha=1.0 requires dense-polyphony validation."""
    base = _state(torch.tensor([1.0]))
    fine = _state(torch.tensor([3.0]))
    with pytest.warns(UserWarning, match="dense-polyphony"):
        result = interpolate_wise_ft(base, fine, 1.0)
    assert torch.equal(result["weight"], fine["weight"])


def test_allow_unblended_silences_the_guard() -> None:
    """Keep validated pipelines free of the unblended-weights warning."""
    base = _state(torch.tensor([1.0]))
    fine = _state(torch.tensor([3.0]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        result = interpolate_wise_ft(base, fine, 1.0, allow_unblended=True)
    assert caught == []
    assert torch.equal(result["weight"], fine["weight"])


def test_strict_mode_rejects_key_mismatch() -> None:
    """Require identical state-dict keys before blending."""
    with pytest.raises(ValueError, match="keys differ"):
        interpolate_wise_ft(_state(torch.tensor([1.0])), {}, 0.7)


def test_strict_mode_rejects_shape_mismatch() -> None:
    """Require matching tensor shapes for every shared key."""
    base = {"weight": torch.tensor([1.0, 2.0])}
    fine = {"weight": torch.tensor([3.0, 4.0, 5.0])}
    with pytest.raises(ValueError, match="shape differs"):
        interpolate_wise_ft(base, fine, 0.7)


def test_lenient_mode_falls_back_to_finetuned() -> None:
    """Copy finetuned weights when lenient blending cannot interpolate."""
    fine = {"weight": torch.tensor([3.0, 4.0])}
    missing = interpolate_wise_ft({}, fine, 0.7, strict=False)
    assert torch.equal(missing["weight"], fine["weight"])
    base = {"weight": torch.tensor([1.0, 2.0, 3.0])}
    mismatched = interpolate_wise_ft(base, fine, 0.7, strict=False)
    assert torch.equal(mismatched["weight"], fine["weight"])


def test_identical_state_passes_through_untouched() -> None:
    """Clone unchanged weights instead of blending equal tensors in place."""
    base = _state(torch.tensor([2.0]))
    fine = _state(torch.tensor([2.0]))
    result = interpolate_wise_ft(base, fine, 0.7)
    assert torch.equal(result["weight"], fine["weight"])
    assert result["weight"] is not fine["weight"]
    assert torch.equal(fine["weight"], base["weight"])


def test_integer_buffers_pass_through() -> None:
    """Never blend discrete counters; keep the finetuned value verbatim."""
    identical = {"num_batches_tracked": torch.tensor([5], dtype=torch.int64)}
    kept = interpolate_wise_ft(identical, identical, 0.7)
    assert kept["num_batches_tracked"].dtype == torch.int64
    assert torch.equal(kept["num_batches_tracked"], identical["num_batches_tracked"])
    advanced = {"num_batches_tracked": torch.tensor([9], dtype=torch.int64)}
    result = interpolate_wise_ft(identical, advanced, 0.7)
    assert torch.equal(result["num_batches_tracked"], advanced["num_batches_tracked"])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_dtypes_are_preserved(dtype: torch.dtype) -> None:
    """Blend in float32 and cast the result back to the source dtype."""
    base = _state(torch.tensor([1.0], dtype=dtype))
    fine = _state(torch.tensor([3.0], dtype=dtype))
    blended = interpolate_wise_ft(base, fine, 0.5)
    assert blended["weight"].dtype == dtype
    assert float(blended["weight"]) == pytest.approx(2.0)


@pytest.mark.parametrize("decay", [1.0, -0.5, float("nan")])
def test_ema_decay_must_stay_in_range(decay: float) -> None:
    """Reject decay values that would freeze or overshoot the average."""
    with pytest.raises(ValueError, match="decay must be in"):
        EMAWeights(_WeightTracker(), decay=decay)


def test_default_decay_matches_pipeline_policy() -> None:
    """Default to the verified 0.995 specialist-training decay."""
    assert EMAWeights(_WeightTracker()).decay == 0.995


def test_ema_converges_toward_current_parameters() -> None:
    """Move the average by (1 - decay) toward the current weights."""
    averaged = _WeightTracker()
    current = _WeightTracker()
    current.weight.data.fill_(4.0)
    ema = EMAWeights(averaged, decay=0.5)
    ema.update(current)
    assert torch.allclose(averaged.weight.data, torch.full((3,), 2.0))
    ema.update(current)
    assert torch.allclose(averaged.weight.data, torch.full((3,), 3.0))


def test_ema_copies_mutable_buffers() -> None:
    """Replace averaged buffers with the current model's buffers each step."""
    averaged = _WeightTracker()
    current = _WeightTracker()
    current.step.fill_(7.0)
    EMAWeights(averaged, decay=0.5).update(current)
    assert torch.equal(averaged.step, torch.tensor([7.0]))
