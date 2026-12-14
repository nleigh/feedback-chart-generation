"""Model checkpoint inventory, SHA-256 verification, and on-demand download helper.

Pure standard-library implementation so `feedback-chart-generation setup-models`
works even inside a minimal core wheel installation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any
from urllib import request as url_request

from src.config import get_env, resolve_models_dir


@dataclass(frozen=True)
class ModelSpec:
    """Declarative metadata for one pipeline checkpoint or asset."""

    id: str
    rel_path: str
    profile: str
    approx_mb: float
    description: str


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="bs_roformer_sw",
        rel_path="guitar-separation/bs-roformer/BS-Roformer-SW.ckpt",
        profile="core",
        approx_mb=667.0,
        description="6-stem BS-Roformer-SW separator checkpoint",
    ),
    ModelSpec(
        id="tart_stage1",
        rel_path="tart-finetuned/stage1/best_stage1_wise.pth",
        profile="core",
        approx_mb=94.2,
        description="Fine-tuned Kong Stage-1 pitch detector",
    ),
    ModelSpec(
        id="tart_audiofret",
        rel_path="tart-finetuned/audiofret/audiofret_wise70.pt",
        profile="core",
        approx_mb=77.3,
        description="WiSE-FT (alpha=0.70) AudioFret T5 string/fret decoder",
    ),
    ModelSpec(
        id="muscriptor_lora_v3_1200",
        rel_path="muscriptor-finetuned/v3_1200/model.safetensors",
        profile="core",
        approx_mb=2610.0,
        description="Role-aware MuScriptor-Large v3_1200 LoRA corroborator",
    ),
    ModelSpec(
        id="lead_rhythm_role",
        rel_path="tart-finetuned/lead_rhythm_role.json",
        profile="core",
        approx_mb=0.01,
        description="Lead vs. Rhythm stereo role classifier weights",
    ),
    ModelSpec(
        id="technique_head",
        rel_path="tart-finetuned/technique_head.json",
        profile="core",
        approx_mb=0.02,
        description="Zero-VRAM NeuralGuitarTechniqueHead weights",
    ),
    ModelSpec(
        id="beat_this",
        rel_path="beat-this/beat_this-final0.ckpt",
        profile="optional",
        approx_mb=77.3,
        description="Beat This! neural beat and downbeat tracker",
    ),
    ModelSpec(
        id="yourmt3",
        rel_path="yourmt3/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops/last.ckpt",
        profile="optional",
        approx_mb=535.5,
        description="YourMT3+ fallback polyphonic corroborator",
    ),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_models(
    models_dir: Path | None = None,
    *,
    profile: str = "all",
    compute_sha256: bool = False,
) -> dict[str, Any]:
    """Return presence, byte sizes, and optional SHA-256 digests for all models."""
    root = (models_dir or resolve_models_dir()).resolve()
    entries: list[dict[str, Any]] = []
    missing_core: list[str] = []
    for spec in MODEL_SPECS:
        if profile != "all" and spec.profile != profile:
            continue
        target = root / spec.rel_path
        exists = target.is_file()
        size_bytes = target.stat().st_size if exists else 0
        row: dict[str, Any] = {
            **asdict(spec),
            "path": str(target),
            "installed": exists,
            "size_bytes": size_bytes,
        }
        if compute_sha256 and exists:
            row["sha256"] = _sha256_file(target)
        entries.append(row)
        if spec.profile == "core" and not exists:
            missing_core.append(spec.id)
    return {
        "models_dir": str(root),
        "core_ready": profile in {"all", "core"} and not missing_core,
        "missing_core": missing_core,
        "models": entries,
    }


def download_model_file(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    timeout_sec: float = 120.0,
) -> Path:
    """Download a model artifact atomically and verify optional SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers: dict[str, str] = {"User-Agent": "feedback-chart-generation/0.1"}
    token = get_env("HF_TOKEN")
    req = url_request.Request(url, headers=headers)
    if token and url.startswith("https://huggingface.co/"):
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    with tempfile.NamedTemporaryFile(
        dir=str(dest.parent), suffix=".download.tmp", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        h = hashlib.sha256()
        with url_request.urlopen(req, timeout=timeout_sec) as resp, tmp_path.open(
            "wb"
        ) as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
        actual = h.hexdigest()
        if expected_sha256 and actual.lower() != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
            )
        os.replace(tmp_path, dest)
        return dest
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _read_lock(path: Path) -> tuple[str, str, dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("Expected a version 1 model lock")
    repo, revision, hashes = (data.get(key) for key in ("repo", "revision", "sha256"))
    if (
        not isinstance(repo, str)
        or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo, re.ASCII)
        or any(component in {".", ".."} for component in repo.split("/"))
    ):
        raise ValueError("Model lock must name a Hugging Face owner/repo")
    if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Model lock needs a full lowercase Git commit for revision")
    known = {spec.id for spec in MODEL_SPECS}
    if not isinstance(hashes, dict) or any(
        key not in known
        or not isinstance(value, str)
        or not re.fullmatch(r"[a-f0-9]{64}", value)
        for key, value in hashes.items()
    ):
        raise ValueError("Model lock contains an unknown model ID or invalid SHA-256")
    return repo, revision, hashes


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `feedback-chart-generation setup-models`."""
    parser = argparse.ArgumentParser(
        prog="feedback-chart-generation setup-models",
        description="Inspect, verify, or download specialist model checkpoints.",
    )
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument(
        "--profile",
        choices=("all", "core", "optional"),
        default="all",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify selected checkpoint files against a trusted model lock.",
    )
    parser.add_argument(
        "--sha256",
        action="store_true",
        help="Include SHA-256 digests for installed checkpoints.",
    )
    parser.add_argument(
        "--lock", type=Path, help="Trusted version 1 checkpoint lock JSON."
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Optional Hugging Face repo ID (owner/repo) to download missing checkpoints from.",
    )
    args = parser.parse_args(argv)
    models_root = args.models_dir or resolve_models_dir()

    if (args.verify or args.hf_repo) and args.lock is None:
        parser.error("--verify and downloads require --lock")
    hashes: dict[str, str] = {}
    if args.lock is not None:
        try:
            repo, revision, hashes = _read_lock(args.lock)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if args.hf_repo and args.hf_repo != repo:
            parser.error("--hf-repo must match the repository in the lock")
        base = f"https://huggingface.co/{repo}/resolve/{revision}"
        for spec in MODEL_SPECS:
            if not (args.hf_repo and args.profile in ("all", spec.profile)):
                continue
            digest = hashes.get(spec.id)
            if not digest:
                if spec.profile == "core":
                    parser.error(f"Model lock is missing a digest for {spec.id}")
                continue
            dest = models_root / spec.rel_path
            if dest.is_file():
                if _sha256_file(dest) != digest:
                    parser.error(
                        f"Installed checkpoint does not match the lock: {spec.id}"
                    )
                continue
            download_model_file(f"{base}/{spec.rel_path}", dest, expected_sha256=digest)

    report = inspect_models(
        models_root, profile=args.profile, compute_sha256=args.sha256 or args.verify
    )
    unverified = []
    if args.lock is not None:
        report["model_lock"] = {"repo": repo, "revision": revision}
    if args.verify:
        for entry in report["models"]:
            expected = hashes.get(entry["id"])
            if (
                entry["profile"] == "optional"
                and args.profile == "all"
                and not expected
            ):
                continue
            entry["verified"] = bool(expected and entry.get("sha256") == expected)
            if not entry["verified"]:
                unverified.append(entry["id"])
        report["unverified"] = unverified
        report["core_ready"] = args.profile != "optional" and not any(
            entry["profile"] == "core" and not entry.get("verified")
            for entry in report["models"]
        )
    print(json.dumps(report, indent=2))
    if unverified:
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
