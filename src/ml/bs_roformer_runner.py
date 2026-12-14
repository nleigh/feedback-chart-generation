from __future__ import annotations

from importlib import import_module
from importlib.metadata import distribution, version
import json
import math
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from src.ml.separator_backend import validate_separator_outputs
from src.pipeline.stem_cache import file_digest

SW_MODEL = "roformer-model-bs-roformer-sw-by-jarredou"
SW_CHECKPOINT_SHA256 = (
    "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e"
)
SW_CONFIG_SHA256 = "f9fada9f94e5ba2d2e4600196299459294bc5f532b314c209cc156ac63e4329b"
SOURCES = frozenset({"bass", "drums", "other", "vocals", "guitar", "piano"})


def _runtime_receipt() -> dict[str, Any]:
    package = distribution("bs-roformer-infer")
    return {
        "versions": {
            name: version(name)
            for name in ("bs-roformer-infer", "torch", "numpy", "scipy", "soundfile")
        },
        "wrapper_files": {
            str(path).replace("\\", "/"): file_digest(str(package.locate_file(path)))
            for path in package.files or []
            if str(path).replace("\\", "/").startswith("bs_roformer/")
            and path.suffix in {".py", ".toml", ".yaml"}
        },
        "adapter_sha256": file_digest(__file__),
    }


def _session(**kwargs: Any) -> Any:
    if version("bs-roformer-infer") != "0.1.6":
        raise RuntimeError("This adapter requires reviewed bs-roformer-infer 0.1.6.")
    return import_module("bs_roformer").BSRoformerSession(**kwargs)


class BSRoformerAdapter:
    """Run the pinned six-stem SW checkpoint through a local lifecycle session.

    Model loading is lazy. Both artifacts must exist locally and match their
    reviewed digests. No automatic checkpoint resolution/download is requested.
    A separate artifact-bound usage decision is required; this class cannot
    establish the truth or legal authority of that external review.
    """

    def __init__(
        self,
        *,
        checkpoint_path: str | Path,
        config_path: str | Path,
        usage_receipt_path: str | Path,
        output_dir: str | Path,
        device: str = "cpu",
    ) -> None:
        self.checkpoint = Path(checkpoint_path).resolve()
        self.config = Path(config_path).resolve()
        self.usage_receipt = Path(usage_receipt_path).resolve()
        self.output_dir = Path(output_dir).resolve()
        if (
            device != "cpu"
            and device != "cuda"
            and not (device.startswith("cuda:") and device[5:].isdigit())
        ):
            raise ValueError("Select an explicit CPU or CUDA device.")
        self.device = device
        self._session: Any = None
        self.last_receipt: dict[str, Any] | None = None

    def _admit(self) -> dict[str, str]:
        usage_bytes = self.usage_receipt.read_bytes()
        usage = json.loads(usage_bytes)
        if (
            not isinstance(usage, dict)
            or usage.get("schema") != "checkpoint-usage-v1"
            or usage.get("checkpoint_sha256") != SW_CHECKPOINT_SHA256
            or usage.get("decision") != "approved"
            or not isinstance(usage.get("allowed_uses"), list)
            or "local_research" not in usage["allowed_uses"]
            or any(
                not isinstance(usage.get(key), str) or not usage[key].strip()
                for key in ("reviewer", "evidence_url", "terms")
            )
        ):
            raise ValueError(
                "SW checkpoint usage has not been admitted for local research."
            )
        from hashlib import sha256

        hashes = {
            "checkpoint_sha256": file_digest(self.checkpoint),
            "config_sha256": file_digest(self.config),
            "usage_receipt_sha256": sha256(usage_bytes).hexdigest(),
        }
        if (
            hashes["checkpoint_sha256"] != SW_CHECKPOINT_SHA256
            or hashes["config_sha256"] != SW_CONFIG_SHA256
        ):
            raise ValueError(
                "SW checkpoint or configuration differs from reviewed artifacts."
            )
        return hashes

    def release(self) -> None:
        """Release an existing session, including a partially failed load."""
        if self._session is not None:
            self._session.release()
            self._session = None

    def separate(self, audio_path: str) -> dict[str, str]:
        """Convert one input, run SW, validate named stems and derive backing.

        Outputs and their receipt remain in a unique directory for downstream
        consumers. Failed runs retain diagnostic files but have no receipt.
        Direct callers own GPU scheduling; GPUWorker supplies serialization.
        """
        self.last_receipt = None
        self.release()
        artifacts = self._admit()
        runtime = _runtime_receipt()
        source = Path(audio_path).resolve()
        source_hash = file_digest(source)
        audio, rate = sf.read(source, dtype="float32", always_2d=True)
        if (
            len(audio) < 2
            or audio.shape[1] not in (1, 2)
            or not np.isfinite(audio).all()
        ):
            raise ValueError(
                "SW requires finite mono/stereo input with at least two samples."
            )
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        if rate != 44100:
            factor = math.gcd(rate, 44100)
            audio = resample_poly(audio, 44100 // factor, rate // factor, axis=0)
        if not np.isfinite(audio).all():
            raise ValueError("Resampled SW input contains nonfinite values.")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        run = Path(tempfile.mkdtemp(prefix="bs-sw-", dir=self.output_dir))
        try:
            with tempfile.TemporaryDirectory(prefix="input-", dir=run) as input_dir:
                staged = Path(input_dir) / "input.wav"
                sf.write(staged, audio, 44100, subtype="FLOAT")
                self._session = _session(
                    model_name=SW_MODEL,
                    model_path=self.checkpoint,
                    config_path=self.config,
                    checkpoint_sha256=SW_CHECKPOINT_SHA256,
                    device=self.device,
                    backend="torch",
                    progress=False,
                )
                self._session.load()
                manifest = self._session.infer(
                    input_dir, store_dir=run, output_format="wav_float32"
                )
                outputs = manifest.as_dict()["outputs"]
                stems = {}
                seen = set()
                for item in outputs:
                    name = item["output_id"]
                    path = Path(item["output_path"]).resolve()
                    if (
                        name not in SOURCES | {"instrumental"}
                        or name in seen
                        or Path(item["input_path"]).resolve() != staged.resolve()
                        or path.parent != run.resolve()
                    ):
                        raise ValueError(
                            "Unexpected SW output manifest identity or path."
                        )
                    seen.add(name)
                    if name in SOURCES:
                        stems[name] = str(path)
                if set(stems) != SOURCES:
                    raise ValueError("SW did not return all six sources.")
                backing = np.zeros_like(audio, dtype=np.float64)
                for name, stem_path in stems.items():
                    samples, sample_rate = sf.read(
                        stem_path, dtype="float32", always_2d=True
                    )
                    if (
                        sample_rate != 44100
                        or samples.shape != audio.shape
                        or not np.isfinite(samples).all()
                    ):
                        raise ValueError(
                            "SW output waveform violates the converted input contract."
                        )
                    if name != "guitar":
                        backing += samples
                peak = float(np.max(np.abs(backing)))
                if peak > 0:
                    backing *= 10 ** (-1 / 20) / peak
                backing_path = run / "backing.wav"
                sf.write(backing_path, backing, 44100, subtype="FLOAT")
                stems["backing"] = str(backing_path)
                validate_separator_outputs(str(source), stems)
            if (
                self._admit() != artifacts
                or file_digest(source) != source_hash
                or _runtime_receipt() != runtime
            ):
                raise ValueError("SW artifacts or input changed during inference.")
            receipt = {
                "schema": "bs-roformer-run-v1",
                "model": SW_MODEL,
                "artifacts": artifacts,
                "runtime": runtime,
                "input_sha256": source_hash,
                "device": self.device,
                "preprocessing": "mono-stereo-scipy-polyphase-44100-v1",
                "stems": {
                    name: {"path": path, "sha256": file_digest(path)}
                    for name, path in stems.items()
                },
                "production_qualified": False,
            }
        finally:
            self.release()
        (run / "receipt.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )
        self.last_receipt = receipt
        return stems
