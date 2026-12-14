from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from src.training.evidence_mode import require_simulation_opt_in
from src.training.gemma_fixture import DummyGemmaModel
from src.training.gemma_qlora_trainer import GemmaQLoRAConfig, GemmaQLoRATrainer


def simulate_training(
    *, simulate: bool, max_steps: int = 3, config: GemmaQLoRAConfig | None = None
) -> dict[str, Any]:
    """Measure CPU toy-network losses without producing model qualification."""
    require_simulation_opt_in(simulate=simulate, require_real_evidence=False)
    if isinstance(max_steps, bool) or not isinstance(max_steps, int):
        raise ValueError("max_steps must be an integer")
    if not 1 <= max_steps <= 100:
        raise ValueError("Simulation requires 1 through 100 steps")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = DummyGemmaModel()
        trainer = GemmaQLoRATrainer(
            config=config,
            model=model,
            device="cpu",
            total_steps=max_steps,
            simulation=True,
        )
        tokens = torch.randint(1, 50, (1, 16))
        measurements = trainer.train_smoke(
            num_steps=max_steps,
            overfit_batch={"input_ids": tokens, "labels": tokens.clone()},
        )
    return {
        "schema_version": "gemma-fixture-training-v1",
        "status": "SIMULATED",
        "evidence_mode": "simulation",
        "production_eligible": False,
        "decision": "NOT_EVALUATED",
        "device": "cpu",
        "model": "toy-network; not Gemma or QLoRA",
        "steps": max_steps,
        "toy_measurements": measurements,
    }


def write_simulation_report(output_dir: Path, report: dict[str, Any]) -> Path:
    """Write a fresh fixture report separately from adapter and run manifests."""
    if (
        report.get("evidence_mode") != "simulation"
        or report.get("production_eligible") is not False
    ):
        raise ValueError("Only unqualified simulation reports may be written")
    destination = output_dir / "simulation"
    destination.mkdir(parents=True, exist_ok=False)
    path = destination / "unqualified_training.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path
