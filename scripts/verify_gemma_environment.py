from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import torch


def inspect_environment() -> dict[str, Any]:
    """Return a machine-readable Gemma training readiness report."""
    cuda = torch.cuda.is_available()
    device = torch.cuda.get_device_properties(0) if cuda else None
    vram_gb = device.total_memory / 1024**3 if device else 0.0
    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda_available": cuda,
        "cuda_runtime": torch.version.cuda,
        "gpu": device.name if device else None,
        "vram_gb": round(vram_gb, 2),
        "bf16_supported": bool(cuda and torch.cuda.is_bf16_supported()),
        "training_12b_qlora_ready": bool(
            cuda and vram_gb >= 28.0 and torch.cuda.is_bf16_supported()
        ),
    }


def main() -> int:
    """Write the hardware report and return nonzero when 12B QLoRA is unavailable."""
    parser = argparse.ArgumentParser(description="Verify local Gemma hardware support")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--profile",
        type=str,
        default="rtx5090",
        help="Target hardware profile (e.g. rtx5090).",
    )
    args = parser.parse_args()
    report = inspect_environment()
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(f"{rendered}\n", encoding="utf-8")
    return 0 if report["training_12b_qlora_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
