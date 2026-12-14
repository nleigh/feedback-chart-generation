from __future__ import annotations

# ruff: noqa: E402
import pytest
import torch

pytest.importorskip("pytorch_lightning")

from src.training.trainer import CRNNLightningModule


def test_crnn_freezing():
    module = CRNNLightningModule(compile_model=False)

    # A newly initialized encoder must remain trainable.
    for param in module.crnn.cnn.parameters():
        assert param.requires_grad is True

    # Check Transformer parameters are trainable
    for param in module.crnn.transformer.parameters():
        assert param.requires_grad is True

    # Check FC parameters are trainable
    for param in module.crnn.onset_fc.parameters():
        assert param.requires_grad is True
    for param in module.crnn.fret_fc.parameters():
        assert param.requires_grad is True


def test_crnn_explicit_pretrained_freezing():
    module = CRNNLightningModule(compile_model=False, freeze_cnn=True)
    assert all(not param.requires_grad for param in module.crnn.cnn.parameters())


def test_crnn_training_step():
    module = CRNNLightningModule(compile_model=False)

    # Create dummy batch
    batch_size = 2
    frames = 100
    bins = 168

    features = torch.rand((batch_size, frames, bins))
    labels = torch.randint(0, 2, (batch_size, frames, 6, 20)).float()

    batch = (features, labels)

    loss = module.training_step(batch, batch_idx=0)

    assert isinstance(loss, torch.Tensor)
    assert loss.dim() == 0  # Scalar
    assert not torch.isnan(loss)
    assert loss.requires_grad is True


def test_configure_optimizers():
    module = CRNNLightningModule(compile_model=False)
    opt_dict = module.configure_optimizers()

    assert isinstance(opt_dict, dict)
    optimizer = opt_dict["optimizer"]

    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.defaults["lr"] == 1e-4

    # Ensure optimizer only contains trainable parameters
    trainable_params = list(filter(lambda p: p.requires_grad, module.parameters()))
    opt_params = optimizer.param_groups[0]["params"]

    assert len(trainable_params) == len(opt_params)
