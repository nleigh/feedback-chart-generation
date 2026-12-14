"""Exercise an isolated CPU separator on a generated stereo reference."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import soundfile as sf

from src.audio.multimodal_stem_fusion import (
    discover_roformer_guitar_checkpoint,
    separate_guitar_stem_with_roformer_if_available,
)
from src.pipeline.stem_cache import decoded_digest


def main() -> None:
    """Require six valid outputs and a verified repeat hit on the exact input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    ckpt = args.checkpoint or discover_roformer_guitar_checkpoint()
    if not ckpt or not os.environ.get("SEPARATOR_PYTHON"):
        parser.error("Provide SEPARATOR_PYTHON and a local SW checkpoint")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        for path in (ckpt, ckpt.with_suffix(".yaml")):
            shutil.copyfile(path, folder / path.name)
        source = folder / "fixture.wav"
        t = np.arange(44100 * 4) / 44100
        audio = np.stack([np.sin(2 * np.pi * f * t) * 0.2 for f in (110, 220)], axis=1)
        sf.write(source, audio, 44100)
        for cached in (False, True):
            _, report = separate_guitar_stem_with_roformer_if_available(
                source, folder / "out", checkpoint_path=folder / ckpt.name
            )
            if (
                report.get("cached") is not cached
                or len(report.get("outputs", [])) != 6
            ):
                raise RuntimeError("Unexpected cache or stem result")
        print(
            json.dumps(
                dict(
                    backend=report["backend"],
                    version=report["separator_version"],
                    stems=6,
                    frames=len(audio),
                    channels=2,
                    pcm=decoded_digest(source),
                    reuse_verified=True,
                )
            )
        )


if __name__ == "__main__":
    main()
