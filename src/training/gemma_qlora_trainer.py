from __future__ import annotations

from dataclasses import asdict, dataclass, field
import logging
from pathlib import Path
from typing import Any

import torch

from src.training.evidence_mode import RealEvidenceUnavailableError
from torch import nn
import yaml

logger = logging.getLogger(__name__)


@dataclass
class GemmaQLoRAConfig:
    """Configuration data class for Gemma QLoRA fine-tuning parameters.

    Attributes
    ----------
    r : int
        LoRA attention dimension rank. Default: 32.
    lora_alpha : int
        Alpha parameter for LoRA scaling. Default: 32.
    lora_dropout : float
        Dropout probability for LoRA layers. Default: 0.05.
    target_modules : list[str]
        List of module names to apply LoRA to. Default: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ].
    use_4bit : bool
        Whether to enable 4-bit quantization via BitsAndBytes. Default: True.
    bnb_4bit_compute_dtype : str
        Compute dtype for 4-bit base models ("float16" or "bfloat16"). Default: "bfloat16".
    bnb_4bit_quant_type : str
        Quantization data type ("fp4" or "nf4"). Default: "nf4".
    use_nested_quant : bool
        Whether to enable nested quantization (double quant). Default: True.
    learning_rate : float
        Initial learning rate for AdamW optimizer. Default: 2e-4.
    lr_scheduler_type : str
        Learning rate schedule ("cosine", "linear", or "constant"). Default: "cosine".
    warmup_ratio : float
        Fraction of total training steps for linear learning rate warmup. Default: 0.03.
    weight_decay : float
        Weight decay penalty for non-bias optimizer parameters. Default: 0.01.
    gradient_checkpointing : bool
        Whether activation checkpointing is enabled to reduce peak VRAM. Default: True.
    per_device_train_batch_size : int
        Batch size per GPU/CPU for training. Default: 2.
    gradient_accumulation_steps : int
        Number of update steps to accumulate before performing a backward pass. Default: 4.
    max_seq_length : int
        Maximum sequence length for tokenization. Default: 4096.
    output_dir : str
        Directory to save model checkpoints. Default: "./results".
    """

    r: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    use_nested_quant: bool = True
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    gradient_checkpointing: bool = True
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 4096
    output_dir: str = "./results"

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to dictionary representation.

        Returns
        -------
        dict[str, Any]
            Dictionary containing all configuration fields.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GemmaQLoRAConfig:
        """Create configuration instance from dictionary.

        Parameters
        ----------
        data : dict[str, Any]
            Dictionary containing configuration fields.

        Returns
        -------
        GemmaQLoRAConfig
            Instantiated configuration object.
        """
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_data = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered_data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> GemmaQLoRAConfig:
        """Load configuration from YAML configuration file.

        Parameters
        ----------
        path : str | Path
            Path to YAML configuration file.

        Returns
        -------
        GemmaQLoRAConfig
            Instantiated configuration object.
        """
        yaml_path = Path(path)
        if not yaml_path.is_file():
            msg = f"Configuration file not found: {yaml_path}"
            raise FileNotFoundError(msg)

        content = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        flat_config: dict[str, Any] = {}

        if "quantization" in content and isinstance(content["quantization"], dict):
            flat_config.update(content["quantization"])
        if "lora" in content and isinstance(content["lora"], dict):
            flat_config.update(content["lora"])
        if "training" in content and isinstance(content["training"], dict):
            flat_config.update(content["training"])

        for k, v in content.items():
            if not isinstance(v, dict):
                flat_config[k] = v

        return cls.from_dict(flat_config)


def create_bitsandbytes_config(config: GemmaQLoRAConfig) -> Any:
    """Create a BitsAndBytesConfig object for 4-bit model quantization.

    Parameters
    ----------
    config : GemmaQLoRAConfig
        QLoRA hyperparameter configuration.

    Returns
    -------
    Any
        Initialized `BitsAndBytesConfig` instance or fallback configuration dictionary.
    """
    if not hasattr(torch, config.bnb_4bit_compute_dtype):
        msg = f"Invalid bnb_4bit_compute_dtype '{config.bnb_4bit_compute_dtype}'. Must be a valid torch attribute (e.g. 'float16', 'bfloat16')."
        raise ValueError(msg)

    compute_dtype = getattr(torch, config.bnb_4bit_compute_dtype)

    try:
        from transformers import BitsAndBytesConfig

        return BitsAndBytesConfig(
            load_in_4bit=config.use_4bit,
            bnb_4bit_quant_type=config.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=config.use_nested_quant,
        )
    except ImportError:
        logger.warning(
            "transformers.BitsAndBytesConfig unavailable, falling back to dict config."
        )
        return {
            "load_in_4bit": config.use_4bit,
            "bnb_4bit_quant_type": config.bnb_4bit_quant_type,
            "bnb_4bit_compute_dtype": compute_dtype,
            "bnb_4bit_use_double_quant": config.use_nested_quant,
        }


def create_peft_config(config: GemmaQLoRAConfig) -> Any:
    """Create a Peft LoraConfig for target model modules.

    Parameters
    ----------
    config : GemmaQLoRAConfig
        QLoRA hyperparameter configuration.

    Returns
    -------
    Any
        Initialized `LoraConfig` instance or fallback configuration dictionary.
    """
    try:
        from peft import LoraConfig

        return LoraConfig(
            r=config.r,
            lora_alpha=config.lora_alpha,
            target_modules=config.target_modules,
            lora_dropout=config.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
    except ImportError:
        logger.warning("peft.LoraConfig unavailable, falling back to dict config.")
        return {
            "r": config.r,
            "lora_alpha": config.lora_alpha,
            "target_modules": config.target_modules,
            "lora_dropout": config.lora_dropout,
            "bias": "none",
            "task_type": "CAUSAL_LM",
        }


class GemmaQLoRATrainer:
    """Manager for setting up and executing Gemma QLoRA fine-tuning steps."""

    def __init__(
        self,
        config: GemmaQLoRAConfig | None = None,
        model: nn.Module | None = None,
        device: str = "cpu",
        total_steps: int = 100,
        *,
        simulation: bool = False,
    ) -> None:
        """Initialize GemmaQLoRATrainer with config, target model, and device.

        Parameters
        ----------
        config : GemmaQLoRAConfig | None, optional
            Trainer configuration instance (default: default GemmaQLoRAConfig).
        model : nn.Module | None, optional
            Explicit PyTorch model; fixtures must opt into simulation.
        device : str, optional
            Target device for model placement (default: 'cpu').
        total_steps : int, optional
            Expected total steps for scheduler horizon (default: 100).
        """
        if not isinstance(simulation, bool):
            raise ValueError("simulation must be boolean")
        if model is None:
            raise RealEvidenceUnavailableError(
                "An explicit model is required; no dummy fallback"
            )
        self.simulation = simulation
        self.config = config or GemmaQLoRAConfig()
        self.device = torch.device(
            device if torch.cuda.is_available() or device == "cpu" else "cpu"
        )
        self.model = model.to(self.device)
        self.bnb_config = create_bitsandbytes_config(self.config)
        self.peft_config = create_peft_config(self.config)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        self.total_steps = max(total_steps, 1)
        self.warmup_steps = max(1, int(self.total_steps * self.config.warmup_ratio))
        self.global_step = 0

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, self.total_steps - self.warmup_steps),
            eta_min=1e-6,
        )

    def step(self, dummy_batch: dict[str, torch.Tensor] | None = None) -> float:
        """Execute a single training step (forward + backward + optimizer step).

        Parameters
        ----------
        dummy_batch : dict[str, torch.Tensor] | None, optional
            Input batch containing ``"input_ids"`` and ``"labels"``.

        Returns
        -------
        float
            Loss scalar value from the training step.
        """
        if dummy_batch is None:
            raise RealEvidenceUnavailableError("An explicit training batch is required")
        dummy_batch = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in dummy_batch.items()
        }

        self.model.train()
        self.optimizer.zero_grad()

        outputs = self.model(**dummy_batch)
        loss = outputs.get("loss")
        if loss is None:
            msg = "Model output does not contain a loss tensor"
            raise RuntimeError(msg)

        loss.backward()
        self.optimizer.step()

        self.global_step += 1
        if self.global_step > self.warmup_steps:
            self.scheduler.step()

        return float(loss.item())

    def get_current_lr(self) -> float:
        """Retrieve current optimizer learning rate.

        Returns
        -------
        float
            Current learning rate float value.
        """
        return float(self.optimizer.param_groups[0]["lr"])

    def train_smoke(
        self, num_steps: int = 20, overfit_batch: dict[str, torch.Tensor] | None = None
    ) -> dict[str, Any]:
        """Execute smoke training over a fixed batch and verify gradient flow and loss decrease.

        Parameters
        ----------
        num_steps : int, optional
            Number of optimization steps (default: 20).
        overfit_batch : dict[str, torch.Tensor] | None, optional
            Explicit batch to overfit on; missing batches fail.

        Returns
        -------
        dict[str, Any]
            Dictionary containing losses, peak VRAM, gradient norm, and check status.
        """
        if overfit_batch is None:
            raise RealEvidenceUnavailableError("An explicit smoke batch is required")
        else:
            overfit_batch = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in overfit_batch.items()
            }

        losses: list[float] = []
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        for _ in range(num_steps):
            loss = self.step(overfit_batch)
            losses.append(loss)

        total_norm = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                param_norm = p.grad.detach().data.norm(2)
                total_norm += param_norm.item() ** 2
        grad_norm = total_norm**0.5

        peak_vram_mb = 0.0
        if self.device.type == "cuda":
            peak_vram_mb = float(
                torch.cuda.max_memory_allocated(self.device) / (1024**2)
            )

        return {
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "losses": losses,
            "steps": num_steps,
            "grad_norm": grad_norm,
            "peak_vram_mb": peak_vram_mb,
            "overfit_success": bool(losses[-1] < losses[0]),
            "gradients_flowing": bool(grad_norm > 0.0),
            "final_lr": self.get_current_lr(),
        }

    def save_adapter(self, output_dir: str | Path) -> Path:
        """Save adapter weights and config to output directory.

        Parameters
        ----------
        output_dir : str | Path
            Directory path where adapter files will be written.

        Returns
        -------
        Path
            Resolved output directory path.
        """
        if self.simulation:
            raise RealEvidenceUnavailableError(
                "Simulation cannot export a production adapter"
            )
        from peft import PeftModel

        if not isinstance(self.model, PeftModel):
            raise RealEvidenceUnavailableError(
                "Adapter export requires an explicit PEFT model"
            )
        out_p = Path(output_dir)
        self.model.save_pretrained(out_p, safe_serialization=True)
        return out_p

    def load_adapter(
        self, adapter_dir: str | Path, device: str | None = None
    ) -> nn.Module:
        """Load adapter checkpoint weights into trainer model and configure for inference.

        Parameters
        ----------
        adapter_dir : str | Path
            Directory containing adapter checkpoint files.
        device : str | None, optional
            Target device for loading model weights.

        Returns
        -------
        nn.Module
            Model configured with loaded adapter weights in evaluation mode.
        """
        target_device = device or str(self.device)
        self.model = load_trained_adapter(
            adapter_dir=adapter_dir,
            model=self.model,
            device=target_device,
        )
        return self.model


def load_trained_adapter(
    adapter_dir: str | Path,
    model: nn.Module | None = None,
    device: str = "cpu",
) -> nn.Module:
    """Load adapter checkpoint weights from Safetensors or PyTorch binary.

    Parameters
    ----------
    adapter_dir : str | Path
        Directory containing saved adapter files.
    model : nn.Module | None, optional
        Explicit target model instance; missing models fail before reading weights.
    device : str, optional
        Target compute device.

    Returns
    -------
    nn.Module
        Loaded model in eval mode.

    Raises
    ------
    FileNotFoundError
        If no valid adapter weights file exists in adapter_dir.
    ValueError
        If loaded state dict fails integrity checks.
    """
    if model is None:
        raise RealEvidenceUnavailableError(
            "Adapter loading requires an explicit base model"
        )
    out_p = Path(adapter_dir)
    if not out_p.is_dir():
        msg = f"Adapter directory not found: {out_p}"
        raise FileNotFoundError(msg)

    safetensors_path = out_p / "adapter_model.safetensors"
    bin_path = out_p / "adapter_model.bin"

    state_dict: dict[str, torch.Tensor] = {}

    if safetensors_path.is_file():
        try:
            from safetensors.torch import load_file

            state_dict = load_file(str(safetensors_path), device=device)
        except ImportError:
            logger.warning("safetensors unavailable, falling back to bin checkpoint")

    if not state_dict and bin_path.is_file():
        state_dict = torch.load(bin_path, map_location=device, weights_only=True)

    if not state_dict:
        msg = f"No valid adapter checkpoint found in {out_p} (expected adapter_model.safetensors or adapter_model.bin)"
        raise FileNotFoundError(msg)

    if not isinstance(state_dict, dict) or len(state_dict) == 0:
        msg = f"Corrupt or empty adapter state dict in {out_p}"
        raise ValueError(msg)

    target_model = model.to(torch.device(device))
    target_model.load_state_dict(state_dict, strict=True)
    target_model.eval()
    return target_model
