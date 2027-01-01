"""Run the separator in its own interpreter, with a file-only interface."""

from __future__ import annotations

import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import sys


def runner_identity() -> dict[str, str]:
    """Fingerprint the isolated interpreter and separator sources without loading models."""
    spec = util.find_spec("audio_separator")
    if spec is None or not spec.origin:
        return {}
    root = Path(spec.origin).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.suffix not in {".py", ".json", ".yaml", ".yml", ".onnx"}:
            continue
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    with Path(sys.executable).open("rb") as stream:
        executable = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {
        "package": metadata.version("audio-separator"),
        "sources": digest.hexdigest(),
        "python": sys.version,
        "executable": executable,
    }
    for name in (
        "numpy",
        "soundfile",
        "torch",
        "torchaudio",
        "onnxruntime",
        "onnxruntime-gpu",
        "librosa",
        "pydub",
    ):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = "absent"
    return result


def main() -> None:
    """Write the exact list of generated files after successful inference."""
    if sys.argv[1:] == ["--identity"]:
        print(json.dumps(runner_identity(), sort_keys=True))
        return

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
