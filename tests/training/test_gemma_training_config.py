from __future__ import annotations

from pathlib import Path

import yaml

import pytest
from src.training.evidence_mode import RealEvidenceUnavailableError

from scripts.train_gemma import (
    run_smoke_training,
    run_standard_training,
    run_sweep_training,
)
from src.training.gemma_qlora_trainer import GemmaQLoRAConfig


class TestGemmaTrainingConfig:
    """Tests for repository Gemma QLoRA configuration files and parser."""

    def test_load_production_config(self) -> None:
        config_path = Path("configs/gemma_qlora.yaml")
        assert config_path.is_file()

        config = GemmaQLoRAConfig.from_yaml(config_path)
        assert config.r == 32
        assert config.lora_alpha == 32
        assert config.lora_dropout == 0.05
        assert len(config.target_modules) == 7
        assert "gate_proj" in config.target_modules
        assert "up_proj" in config.target_modules
        assert "down_proj" in config.target_modules
        assert config.use_4bit is True
        assert config.bnb_4bit_quant_type == "nf4"
        assert config.learning_rate == 2.0e-4
        assert config.lr_scheduler_type == "cosine"
        assert config.warmup_ratio == 0.03
        assert config.weight_decay == 0.01
        assert config.gradient_checkpointing is True

    def test_yaml_sweep_boundaries(self) -> None:
        config_path = Path("configs/gemma_qlora.yaml")
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))

        assert "sweep" in raw
        sweep = raw["sweep"]
        assert sweep["ranks"] == [8, 16, 32]
        assert sweep["alphas"] == [16, 32, 64]
        assert sweep["learning_rates"] == [1.0e-4, 2.0e-4, 5.0e-4]
        assert sweep["dropouts"] == [0.01, 0.05, 0.10]
        assert sweep["metric"] == "val_string_fret_f1"
        assert sweep["goal"] == "maximize"

    def test_yaml_hardware_profiles(self) -> None:
        config_path = Path("configs/gemma_qlora.yaml")
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))

        assert "hardware_profiles" in raw
        assert "rtx5090" in raw["hardware_profiles"]
        profile = raw["hardware_profiles"]["rtx5090"]
        assert profile["vram_gb"] == 31.84
        assert profile["compute_dtype"] == "bfloat16"
        assert profile["per_device_train_batch_size"] == 2
        assert profile["gradient_accumulation_steps"] == 4
        assert profile["gradient_checkpointing"] is True
        assert profile["use_4bit"] is True

    def test_yaml_prompt_and_dataset_settings(self) -> None:
        config_path = Path("configs/gemma_qlora.yaml")
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))

        assert "prompt" in raw
        assert raw["prompt"]["include_reasoning"] is False
        assert raw["prompt"]["response_format"] == "json"

        assert "dataset" in raw
        assert raw["dataset"]["train_ratio"] == 0.70
        assert raw["dataset"]["val_ratio"] == 0.15
        assert raw["dataset"]["test_ratio"] == 0.15
        assert raw["dataset"]["seed"] == 42


class TestTrainGemmaCLI:
    """Reject legacy training before any output is created."""

    @pytest.mark.parametrize("mode", ["smoke", "standard", "sweep"])
    def test_real_training_unavailable(self, tmp_path: Path, mode: str) -> None:
        out = tmp_path / "output"
        with pytest.raises(RealEvidenceUnavailableError):
            if mode == "smoke":
                run_smoke_training(out, device="cpu")
            elif mode == "standard":
                run_standard_training(GemmaQLoRAConfig(), output_dir=out, device="cpu")
            else:
                run_sweep_training(Path("unused.yaml"), out, device="cpu")
        assert not out.exists()

    def test_explicit_simulation_cannot_export_adapter(self, tmp_path: Path) -> None:
        report = run_smoke_training(tmp_path, max_steps=2, simulate=True)
        assert report["status"] == "SIMULATED"
        assert report["production_eligible"] is False
        assert report["device"] == "cpu"
        assert report["steps"] == 2
        assert list(tmp_path.rglob("*.json")) == [
            tmp_path / "simulation" / "unqualified_training.json"
        ]
        assert not list(tmp_path.rglob("adapter*"))

    def test_sweep_never_selects_adapter(self, tmp_path: Path) -> None:
        report = run_sweep_training(
            Path("unused.yaml"), tmp_path, num_runs=2, simulate=True
        )
        assert report["status"] == "SIMULATED"
        assert len(report["trials"]) == 2
        assert "best_candidate" not in report
        assert not list(tmp_path.rglob("adapter*"))
