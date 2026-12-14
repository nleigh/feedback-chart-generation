"""Run the separator in its own interpreter, with a file-only interface."""

from __future__ import annotations

import json
from pathlib import Path
import sys


def main() -> None:
    """Write the exact list of generated files after successful inference."""
    from audio_separator.separator import Separator

    source, checkpoint, directory = map(Path, sys.argv[1:])
    separator = Separator(
        output_dir=str(directory),
        model_file_dir=str(checkpoint.parent),
        output_format="WAV",
    )
    separator.load_model(model_filename=checkpoint.name)
    outputs = separator.separate(str(source))
    (directory / "outputs.json").write_text(
        json.dumps([Path(p).name for p in outputs]), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
