"""Isolated specialist workflow entry point for application jobs."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    """Run one trusted job configuration and persist atomic stage updates."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.config import get_env
    from src.pipeline.preset_loader import PipelinePresetConfig
    from src.pipeline.registry import use_pipeline
    from src.pipeline.song_workflow import chart_song

    config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    work_dir = Path(config["work_dir"])

    def progress(stage: str) -> None:
        temporary = work_dir / "progress.tmp"
        temporary.write_text(json.dumps({"stage": stage}), encoding="utf-8")
        temporary.replace(work_dir / "progress.json")

    recipe_data = config.get("pipeline_config")
    options = config.get("model_options", {})
    if recipe_data is not None:
        recipe = PipelinePresetConfig.model_validate(recipe_data)
        pipeline = recipe.pipeline_config()
        options = {
            "drums_mode": recipe.drums_mode,
            "piano_mode": recipe.piano_mode,
            "karaoke_mode": recipe.karaoke_mode,
        }
    else:
        pipeline = PipelinePresetConfig().pipeline_config()

    with use_pipeline(pipeline):
        chart_song(
            Path(config["audio_path"]),
            work_dir=work_dir,
            output_dir=Path(config["output_dir"]),
            title=config["title"],
            artist=config["artist"],
            qa_mode=config["qa_mode"],
            vlm_base_url=get_env("VLM_BASE_URL", "http://127.0.0.1:8080/v1"),
            melody_mode=config.get("melody_mode", "instrument"),
            compact_grips=config.get("compact_grips", False),
            progress_callback=progress,
            **options,
        )


if __name__ == "__main__":
    main()
