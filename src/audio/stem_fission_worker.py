"""Isolated Stem Fission inference using SoundFile for both decoding and encoding."""

from __future__ import annotations

import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import sys


def identity() -> dict[str, str]:
    """Fingerprint the isolated runtime without allocating GPU memory."""
    spec = util.find_spec("stem_fission")
    if not spec or not spec.origin:
        raise RuntimeError("Install stem-fission in the dedicated environment")
    root = Path(spec.origin).parent
    result = {
        name: metadata.version(name)
        for name in ("numpy", "soundfile", "torch", "torchaudio", "stem-fission")
    }
    result["python"] = sys.version
    for path in sorted(root.rglob("*.py")):
        result[path.relative_to(root).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return result


def run(mix: Path, output: Path, weights: Path) -> None:
    """Write sample-aligned stereo estimates at the input rate."""
    import numpy as np
    import soundfile as sf

    info = sf.info(mix)
    if info.channels not in {1, 2} or info.frames <= 0:
        raise ValueError("Stem Fission needs nonempty mono or stereo audio")
    if info.frames > 600 * info.samplerate:
        raise ValueError("Use chart-long for audio over ten minutes")
    samples, rate = sf.read(mix, dtype="float32", always_2d=True)
    if not np.isfinite(samples).all():
        raise ValueError("Invalid input samples")

    from stem_fission import StemSeparator
    import torch

    model = StemSeparator.from_pretrained(
        "v1-Large",
        quality="highest",
        device="cuda",
        dtype=torch.float32,
        weights_dir=weights,
    )
    stems = model.separate(torch.from_numpy(samples.T.copy()), rate)
    for name in ("bass", "vocals", "drums", "other"):
        data = stems[name].cpu().numpy().T
        if data.shape != (len(samples), 2) or not np.isfinite(data).all():
            raise ValueError(f"Invalid Stem Fission output for {name}")
        sf.write(output / f"{name}.wav", data, rate, subtype="FLOAT")


def check_runtime() -> None:
    """Check the worker dependencies and GPU availability without loading weights."""
    from stem_fission import StemSeparator
    import torch

    if not callable(StemSeparator.from_pretrained) or not torch.cuda.is_available():
        raise RuntimeError("Stem Fission requires a working CUDA environment")


if __name__ == "__main__":
    if sys.argv[1:] == ["--identity"]:
        print(json.dumps(identity(), sort_keys=True))
    elif sys.argv[1:] == ["--check-runtime"]:
        check_runtime()
    else:
        run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
