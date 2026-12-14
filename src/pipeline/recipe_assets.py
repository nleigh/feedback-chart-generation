"""Local inputs used by chart subprocesses outside the installed source tree."""

from __future__ import annotations

import os
from pathlib import Path

from src.config import PROJECT_ROOT, resolve_models_dir, resolve_tart_trial
from src.utils.model_bootstrap import MODEL_SPECS


def chart_assets() -> dict[str, Path]:
    """Identify installed checkpoints, backend scripts and inference settings."""
    models = resolve_models_dir()
    upstream = resolve_tart_trial() / "upstream"
    interpreter = "env/Scripts/python.exe" if os.name == "nt" else "env/bin/python"
    candidates = {
        "models": (
            models,
            [
                *(spec.rel_path for spec in MODEL_SPECS),
                "guitar-separation/bs-roformer/BS-Roformer-SW.yaml",
                "muscriptor-finetuned/v3_1200/config.json",
                "tart-finetuned/wise_ft_val_summary.json",
                "tart-finetuned/stage1/stage1_training_summary.json",
                "tart-finetuned/stage1/best_stage1.pth",
                "tart-finetuned/audiofret/audiofret_active.pt",
                "tart-finetuned/audiofret/audiofret_muscriptor_active.pt",
                "tart-finetuned/audiofret/audiofret_wise35.pt",
                "tart-finetuned/audiofret/best_audiofret.pt",
            ],
        ),
        "project": (
            PROJECT_ROOT,
            [
                "src/ml/audiofret_vocabulary.py",
                "scripts/tart_transcribe.py",
                "skills/chart-guitar-passages/scripts/candidates.py",
            ],
        ),
        "trial": (upstream.parent, [interpreter]),
        "upstream": (
            upstream,
            [
                "predict.py",
                "models/string-fret/audiofret.pt",
                "t5_fretting_transformer/universal_tokenizer/tokenizer.json",
                *(
                    p.relative_to(upstream).as_posix()
                    for pattern in (
                        "models/audio_to_midi/*.pth",
                        "pipeline_utils/**/*.py",
                    )
                    for p in sorted(upstream.glob(pattern))
                ),
            ],
        ),
    }
    return {
        f"{group}/{name}": root / name
        for group, (root, names) in candidates.items()
        for name in names
        if (root / name).is_file()
    }
