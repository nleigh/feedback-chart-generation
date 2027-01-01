"""Run Meta's four-stem separator in a dedicated CUDA process."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from src.config import PROJECT_ROOT, get_env, resolve_models_dir
from src.utils.atomic_io import write_json_atomic
from src.utils.hashing import file_sha256

DIGESTS = {
    "bass": "ebeedc44bbda1b64a4640c20b218326ae4bb34ce2ac99e070b604f1d72b54f5d",
    "drums": "d6cba0a7d0a549e09a0ade99a0e9678b76b4d3e05b6840b868324fe23a35fac2",
    "encoder": "8045edcdb23bb2c459b9a8ffc6d4654a3938d0bc255d7e64f1b551ba56318269",
    "vocals": "9b7b98a72ad7f755ece33f4487fbeaedb1675a5706ea5548097a0d4332ce6331",
}
STEMS = ("vocals", "bass", "drums", "other")
WORKER = Path(__file__).with_name("stem_fission_worker.py")


def _python() -> Path:
    binary = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    default = PROJECT_ROOT / ".venv-stem-fission" / binary
    return Path(get_env("STEM_FISSION_PYTHON") or default).absolute()


def _weights() -> dict[Path, str]:
    root = resolve_models_dir() / "stem-fission"
    return {
        root / f"stem-fission-v1-Large-{key}-{digest[:8]}.pt": digest
        for key, digest in DIGESTS.items()
    }


def available() -> bool:
    """Check the interpreter and local weight inventory without importing torch."""
    return _python().is_file() and all(path.is_file() for path in _weights())


def verified_identity() -> dict[str, object]:
    """Bind cached estimates to verified model files, runtime and inference code."""
    if not available():
        raise RuntimeError("Install the Stem Fission environment and v1-Large weights")
    for path, digest in _weights().items():
        if file_sha256(path) != digest:
            raise ValueError(
                f"Stem Fission checkpoint failed SHA-256 verification: {path}"
            )
    runtime = subprocess.check_output(
        [str(_python()), "-I", str(WORKER), "--identity"],
        stderr=subprocess.PIPE,
        timeout=30,
    )
    return {
        "model": "v1-Large",
        "quality": "highest",
        "dtype": "float32",
        "weights": DIGESTS,
        "worker": file_sha256(WORKER),
        "runtime": json.loads(runtime),
    }


def preflight_problems() -> list[str]:
    """Check the selected worker and local weights without running inference."""
    if not available():
        return [
            "Configure STEM_FISSION_PYTHON and install all four v1-Large checkpoints"
        ]
    try:
        verified_identity()
        subprocess.run(
            [str(_python()), "-I", str(WORKER), "--check-runtime"],
            check=True,
            capture_output=True,
            timeout=30,
        )
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return [
            "Check the Stem Fission checkpoint digests and isolated CUDA environment"
        ]
    return []


def separate(mix: Path, output: Path) -> dict[str, Path]:
    """Reuse verified estimates or publish four fresh stereo float WAV files."""
    identity = verified_identity()
    source = file_sha256(mix)
    output.mkdir(parents=True, exist_ok=True)
    paths = {name: output / f"{name}.wav" for name in STEMS}
    receipt = output / "stem_fission.json"
    if mix.resolve() in {path.resolve() for path in (*paths.values(), receipt)}:
        raise ValueError("Stem output would overwrite the input")

    def evidence(folder: Path) -> dict[str, object]:
        return {
            "input_sha256": source,
            "separator": identity,
            "stems": {
                key: file_sha256(folder / dest.name) for key, dest in paths.items()
            },
        }

    try:
        if json.loads(receipt.read_text(encoding="utf-8")) == evidence(output):
            return paths
    except (OSError, ValueError):
        pass
    with TemporaryDirectory(dir=output) as tmp:
        subprocess.run(
            [
                str(_python()),
                "-I",
                str(WORKER),
                str(mix),
                tmp,
                str(resolve_models_dir() / "stem-fission"),
            ],
            check=True,
        )
        record = evidence(Path(tmp))
        if file_sha256(mix) != source or verified_identity() != identity:
            raise ValueError(
                "Input or separator changed during Stem Fission separation"
            )
        for target in paths.values():
            (Path(tmp) / target.name).replace(target)
        write_json_atomic(receipt, record)
    return paths


def compare_roformer(mix: Path, output: Path) -> dict[str, dict[str, Path]]:
    """Run Roformer on the original mix, Other, and the unity-gain Bass + Other sum."""
    import soundfile as sf

    from src.audio.multimodal_stem_fusion import (
        separate_guitar_stem_with_roformer_if_available,
    )

    combined = output / "bass_other.wav"
    if mix.resolve() == combined.resolve():
        raise ValueError("Combined output would overwrite the input")
    stems = separate(mix, output)
    other, rate = sf.read(stems["other"], always_2d=True)
    bass, bass_rate = sf.read(stems["bass"], always_2d=True)
    if bass_rate != rate or other.shape != bass.shape or other.shape[1] != 2:
        raise ValueError("Expected aligned stereo Bass and Other tracks")
    sf.write(combined, bass + other, rate, subtype="FLOAT")
    routes = {"direct": mix, "other": stems["other"], "bass_other": combined}
    results: dict[str, dict[str, Path]] = {}
    for name, source in routes.items():
        guitar, meta = separate_guitar_stem_with_roformer_if_available(
            source, output / "roformer" / name
        )
        paths = meta.get("stems_map")
        if not guitar or not isinstance(paths, dict) or "piano" not in paths:
            raise RuntimeError(f"Roformer guitar and piano unavailable for {name}")
        results[name] = {"guitar": guitar, "piano": Path(paths["piano"])}
    return results


def main() -> None:
    """Separate a local recording without starting a chart job."""
    from src.utils.gpu_lock import acquire_gpu_lock

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--compare-roformer",
        action="store_true",
        help="Compare raw guitar and piano from the mix, Other, and Bass + Other",
    )
    args = parser.parse_args()
    with acquire_gpu_lock("stem_fission"):
        if args.compare_roformer:
            result = compare_roformer(args.mix, args.output)
            print(json.dumps(result, default=str, indent=2))
            return
        for path in separate(args.mix, args.output).values():
            print(path)


def companions(mix: Path, work_dir: Path) -> dict[str, Path]:
    """Keep the residual out of six-stem charts because it includes guitar and piano."""
    stems = separate(mix, work_dir / "stem_fission_stems")
    return {key: stems[key] for key in ("vocals", "bass", "drums")}


if __name__ == "__main__":
    main()
