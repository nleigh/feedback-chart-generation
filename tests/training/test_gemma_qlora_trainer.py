from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.training.gemma_fixture import DummyGemmaModel
from src.training.evidence_mode import RealEvidenceUnavailableError

from src.training.gemma_qlora_trainer import (
    GemmaQLoRAConfig,
    GemmaQLoRATrainer,
    create_bitsandbytes_config,
    create_peft_config,
)


class TestGemmaQLoRAConfig:
    """Tests for GemmaQLoRAConfig parameters and configuration generators."""

    def test_default_config(self) -> None:
        config = GemmaQLoRAConfig()
        assert config.r == 32
        assert config.lora_alpha == 32
        assert config.use_4bit is True
        assert config.bnb_4bit_quant_type == "nf4"
        assert config.bnb_4bit_compute_dtype == "bfloat16"
        assert config.lr_scheduler_type == "cosine"
        assert config.warmup_ratio == 0.03
        assert config.weight_decay == 0.01
        assert config.gradient_checkpointing is True
        assert config.target_modules == [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]

    def test_from_and_to_dict(self) -> None:
        config = GemmaQLoRAConfig(r=16, learning_rate=1e-4)
        data = config.to_dict()
        assert data["r"] == 16
        assert data["learning_rate"] == 1e-4
        restored = GemmaQLoRAConfig.from_dict(data)
        assert restored.r == 16
        assert restored.learning_rate == 1e-4

    def test_from_yaml(self, tmp_path: pytest.TempPathFactory) -> None:
        from pathlib import Path

        yaml_content = """
lora:
  r: 16
  lora_alpha: 32
quantization:
  use_4bit: true
  bnb_4bit_quant_type: "nf4"
training:
  learning_rate: 0.0001
  lr_scheduler_type: "linear"
"""
        yaml_file = Path(str(tmp_path)) / "test_config.yaml"
        yaml_file.write_text(yaml_content, encoding="utf-8")

        config = GemmaQLoRAConfig.from_yaml(yaml_file)
        assert config.r == 16
        assert config.lora_alpha == 32
        assert config.learning_rate == 0.0001
        assert config.lr_scheduler_type == "linear"

    def test_from_yaml_missing_raises(self, tmp_path: pytest.TempPathFactory) -> None:
        from pathlib import Path

        missing = Path(str(tmp_path)) / "missing.yaml"
        with pytest.raises(FileNotFoundError, match="Configuration file not found"):
            GemmaQLoRAConfig.from_yaml(missing)

    def test_create_bitsandbytes_config(self) -> None:
        config = GemmaQLoRAConfig(use_4bit=True, bnb_4bit_compute_dtype="float16")
        bnb_cfg = create_bitsandbytes_config(config)
        assert bnb_cfg is not None

    def test_create_bitsandbytes_config_invalid_dtype(self) -> None:
        config = GemmaQLoRAConfig(bnb_4bit_compute_dtype="invalid_dtype")
        with pytest.raises(ValueError, match="Invalid bnb_4bit_compute_dtype"):
            create_bitsandbytes_config(config)

    def test_create_bitsandbytes_config_mock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sys
        import types

        mock_transformers = types.ModuleType("transformers")
        mock_transformers.BitsAndBytesConfig = lambda **kwargs: kwargs  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "transformers", mock_transformers)

        config = GemmaQLoRAConfig()
        result = create_bitsandbytes_config(config)
        assert result["load_in_4bit"] is True

    def test_create_peft_config(self) -> None:
        config = GemmaQLoRAConfig(r=8, lora_alpha=16)
        peft_cfg = create_peft_config(config)
        assert peft_cfg is not None

    def test_create_peft_config_mock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import sys
        import types

        mock_peft = types.ModuleType("peft")
        mock_peft.LoraConfig = lambda **kwargs: kwargs  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "peft", mock_peft)

        config = GemmaQLoRAConfig(r=8)
        result = create_peft_config(config)
        assert result["r"] == 8


class TestGemmaQLoRATrainer:
    """Tests for GemmaQLoRATrainer execution and step computation."""

    def test_trainer_initialization(self) -> None:
        config = GemmaQLoRAConfig(learning_rate=1e-4)
        trainer = GemmaQLoRATrainer(
            config=config, model=DummyGemmaModel(), simulation=True
        )
        assert trainer.config.learning_rate == 1e-4
        assert isinstance(trainer.model, DummyGemmaModel)

    def test_training_step_dummy_data(self) -> None:
        trainer = GemmaQLoRATrainer(model=DummyGemmaModel(), simulation=True)
        with pytest.raises(
            RealEvidenceUnavailableError, match="explicit training batch"
        ):
            trainer.step()

    def test_training_step_custom_batch(self) -> None:
        trainer = GemmaQLoRATrainer(model=DummyGemmaModel(), simulation=True)
        batch = {
            "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
            "labels": torch.tensor([[1, 2, 3], [4, 5, 6]]),
        }
        loss = trainer.step(batch)
        assert isinstance(loss, float)
        assert loss > 0.0

    def test_training_step_missing_loss_raises_error(self) -> None:
        class ModelWithoutLoss(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.param = torch.nn.Parameter(torch.tensor([1.0]))

            def forward(self, **kwargs: torch.Tensor) -> dict[str, torch.Tensor]:
                return {"logits": torch.tensor([1.0])}

        trainer = GemmaQLoRATrainer(model=ModelWithoutLoss())
        with pytest.raises(
            RuntimeError, match="Model output does not contain a loss tensor"
        ):
            trainer.step(
                {"input_ids": torch.tensor([[1]]), "labels": torch.tensor([[1]])}
            )

    def test_train_smoke_execution(self) -> None:
        trainer = GemmaQLoRATrainer(model=DummyGemmaModel(), simulation=True)
        result = trainer.train_smoke(
            num_steps=10,
            overfit_batch={
                "input_ids": torch.tensor([[1, 2, 3]]),
                "labels": torch.tensor([[1, 2, 3]]),
            },
        )
        assert result["steps"] == 10
        assert result["gradients_flowing"] is True
        assert isinstance(result["losses"], list)
        assert len(result["losses"]) == 10
        assert "final_lr" in result

    def test_save_adapter_files(self, tmp_path: Path) -> None:
        save_dir = tmp_path / "adapter_test"
        trainer = GemmaQLoRATrainer(model=DummyGemmaModel(), simulation=True)
        with pytest.raises(
            RealEvidenceUnavailableError, match="Simulation cannot export"
        ):
            trainer.save_adapter(save_dir)
        assert not save_dir.exists()

    def test_missing_model_never_uses_fixture(self) -> None:
        with pytest.raises(RealEvidenceUnavailableError, match="explicit model"):
            GemmaQLoRATrainer()

    def test_smoke_requires_explicit_batch(self) -> None:
        trainer = GemmaQLoRATrainer(model=DummyGemmaModel(), simulation=True)
        with pytest.raises(RealEvidenceUnavailableError, match="explicit smoke batch"):
            trainer.train_smoke()
