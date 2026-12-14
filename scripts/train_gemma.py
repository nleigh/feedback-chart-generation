from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.evidence_mode import (  # noqa: E402
    RealEvidenceUnavailableError,
    require_simulation_opt_in,
)
from src.training.gemma_qlora_trainer import GemmaQLoRAConfig  # noqa: E402
from src.training.gemma_simulation import (  # noqa: E402
    simulate_training,
    write_simulation_report,
)
from src.training.hyperparameter_sweep import run_hyperparameter_sweep  # noqa: E402


def run_smoke_training(
    output_dir: Path,
    config: GemmaQLoRAConfig | None = None,
    max_steps: int = 20,
    device: str = "cuda:0",
    profile: str = "rtx5090",
    *,
    simulate: bool = False,
) -> dict[str, Any]:
    """Run an explicit CPU fixture without producing a Gemma adapter."""
    report = simulate_training(simulate=simulate, max_steps=max_steps, config=config)
    report["mode"] = "smoke_fixture"
    path = write_simulation_report(output_dir, report)
    return {**report, "simulation_report_path": str(path.resolve())}


def run_standard_training(
    config: GemmaQLoRAConfig,
    split: str = "train",
    dataset_path: Path | None = None,
    output_dir: Path | None = None,
    max_steps: int = 20,
    device: str = "cuda:0",
    profile: str = "rtx5090",
) -> dict[str, Any]:
    """Reject production training until real model/data and evaluation are admitted."""
    raise RealEvidenceUnavailableError(
        "Real Gemma training is unavailable: no admitted model/data backend and "
        "adapter-bound measured evaluation exist. No adapter or manifest was written. "
        "Use --simulate --smoke only for CPU fixture development."
    )


def run_sweep_training(
    config_path: Path,
    output_dir: Path,
    num_runs: int = 3,
    device: str = "cuda:0",
    profile: str = "rtx5090",
    *,
    simulate: bool = False,
) -> dict[str, Any]:
    """Write unranked simulation trials without selecting or exporting an adapter."""
    require_simulation_opt_in(simulate=simulate, require_real_evidence=False)
    sweep_config = None
    if config_path.is_file():
        document = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(document, dict) or not isinstance(
            document.get("sweep", {}), dict
        ):
            raise ValueError(
                "Expected a mapping for the simulation sweep configuration"
            )
        sweep = document.get("sweep", {})
        sweep_config = {
            "parameters": {
                key: {"values": sweep[source]}
                for key, source in (
                    ("r", "ranks"),
                    ("lora_alpha", "alphas"),
                    ("learning_rate", "learning_rates"),
                    ("lora_dropout", "dropouts"),
                )
                if source in sweep
            }
        }
    trials = run_hyperparameter_sweep(
        sweep_config=sweep_config, num_runs=num_runs, simulate=True
    )
    report = {
        "schema_version": "gemma-fixture-sweep-v1",
        "status": "SIMULATED",
        "evidence_mode": "simulation",
        "production_eligible": False,
        "decision": "NOT_EVALUATED",
        "device": "cpu",
        "mode": "sweep_fixture",
        "trials": trials,
    }
    path = write_simulation_report(output_dir, report)
    return {**report, "simulation_report_path": str(path.resolve())}


def main() -> None:
    """Contain unavailable Gemma training; expose explicit CPU fixture development."""
    parser = argparse.ArgumentParser(
        description="Gemma training admission and CPU fixtures"
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--split", choices=["train", "validation", "test"], default="train"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--sweep", action="store_true")
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--require-real-evidence", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/simulations/gemma"))
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--num-runs", type=int, default=3)
    parser.add_argument("--profile", default="rtx5090")
    parser.add_argument("--rank", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        require_simulation_opt_in(
            simulate=args.simulate,
            require_real_evidence=args.require_real_evidence,
        )
        if args.dataset or args.model:
            parser.error("CPU simulation cannot consume a real dataset or model")
        if not (args.smoke or args.sweep):
            parser.error("Simulation requires --smoke or --sweep")
        if args.device != "cpu":
            parser.error("Simulation is CPU-only")
        if args.rank is not None:
            parser.error(
                "The toy fixture does not apply LoRA rank; no Gemma training occurred"
            )
        config = (
            GemmaQLoRAConfig.from_yaml(args.config)
            if args.config
            else GemmaQLoRAConfig()
        )
        if args.learning_rate is not None:
            config.learning_rate = args.learning_rate
        if args.smoke:
            summary = run_smoke_training(
                output_dir=args.output,
                config=config,
                max_steps=args.max_steps,
                device="cpu",
                simulate=True,
            )
        else:
            summary = run_sweep_training(
                config_path=args.config or Path("configs/gemma_qlora.yaml"),
                output_dir=args.output,
                num_runs=args.num_runs,
                device="cpu",
                simulate=True,
            )
    except (RealEvidenceUnavailableError, ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
