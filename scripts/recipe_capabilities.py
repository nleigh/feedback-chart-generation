"""Report registered recipe choices without loading optional model runtimes."""

from __future__ import annotations

import json

from src.pipeline.preset_loader import BUILTIN_PRESETS, load_preset


def capability_rows() -> list[dict[str, object]]:
    """Resolve every recipe and keep unobserved qualification fields unknown."""
    rows = []
    for name in BUILTIN_PRESETS:
        recipe = load_preset(name)
        config = recipe.pipeline_config()
        rows.append(
            {
                "preset": name,
                "ingestor": config.ingestor,
                "separator": config.separator,
                "pitch": config.pitch_transcriber,
                "corroborator": config.corroborator,
                "decoder": config.fret_decoder,
                "technique": config.technique_classifier,
                "exporters": list(config.exporters),
                "qa": recipe.qa_mode,
                "registered": True,
                "installed": None,
                "exercised": None,
                "musically_evaluated": None,
                "eligible_for_default_change": False,
            }
        )
    return rows


if __name__ == "__main__":
    print(json.dumps(capability_rows(), indent=2))
