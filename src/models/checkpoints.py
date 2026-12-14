from __future__ import annotations

import json
import os
from pathlib import Path


def require_production_crnn_checkpoint(
    checkpoint_path: str | None = None,
    *,
    allow_random_init_for_testing: bool = False,
    require_qualified: bool | None = None,
) -> str | None:
    """Require a runtime-compatible artifact before production ingestion or inference.

    Explicit test injection is not exposed by CLI/API/worker entrypoints.
    Diagnostics waive quality only, never contract or checkpoint identity.
    """
    contract = os.environ.get("CRNN_MODEL_CONTRACT")
    if allow_random_init_for_testing and not contract:
        return require_crnn_checkpoint(
            checkpoint_path, allow_random_init_for_testing=True
        )
    if not contract:
        raise ValueError("CRNN_MODEL_CONTRACT is required for production inference")
    from src.models.crnn_contract import admit_crnn_contract

    artifact = admit_crnn_contract(
        contract,
        require_qualified=(
            os.environ.get("CRNN_ALLOW_UNQUALIFIED_DIAGNOSTICS") != "1"
            if require_qualified is None
            else require_qualified
        ),
    )
    selected = (
        checkpoint_path
        if checkpoint_path is not None
        else os.environ.get("CRNN_CHECKPOINT_PATH")
    )
    if selected is not None and Path(selected).resolve() != artifact.checkpoint_path:
        raise ValueError("Selected checkpoint differs from CRNN_MODEL_CONTRACT")
    if allow_random_init_for_testing:
        raise ValueError("Artifact inference cannot use random test models")
    return str(artifact.checkpoint_path)


def resolve_default_crnn_checkpoint(
    checkpoints_dir: str | Path | None = None,
) -> str | None:
    """Resolve the default CRNN checkpoint path from env, manifest, or standard locations.

    Preference order: ``CRNN_CHECKPOINT_PATH`` env, the manifest's
    ``selected_checkpoint`` (when the file exists), qualified
    ``ranked_candidates`` entries that exist on disk, ``crnn_baseline.pt``,
    any ``*.ckpt``/``*.pt`` file, then well-known ``MODELS_DIR`` files.
    """
    if os.environ.get("CRNN_MODEL_CONTRACT"):
        return require_crnn_checkpoint(os.environ.get("CRNN_CHECKPOINT_PATH"))
    env_path = os.environ.get("CRNN_CHECKPOINT_PATH")
    if env_path is not None:
        if not env_path or not os.path.isfile(env_path):
            raise FileNotFoundError(
                f"Configured CRNN checkpoint is not a file: {env_path}"
            )
        return env_path

    if checkpoints_dir is None:
        project_root = Path(__file__).resolve().parent.parent.parent
        checkpoints_dir = project_root / "checkpoints"
    else:
        checkpoints_dir = Path(checkpoints_dir)

    manifest_path = checkpoints_dir / "selected_checkpoint.json"
    if manifest_path.is_file():
        try:
            with open(manifest_path, encoding="utf-8") as f:
                data = json.load(f)
            candidate = data.get("selected_checkpoint")
            if candidate and os.path.isfile(candidate):
                return str(Path(candidate).resolve())
            ranked = data.get("ranked_candidates") or []
            qualified = [c for c in ranked if c.get("qualified")]
            for pool in (qualified, ranked):
                for entry in pool:
                    path = entry.get("path") if isinstance(entry, dict) else None
                    if path and os.path.isfile(path):
                        return str(Path(path).resolve())
        except Exception:
            pass

    baseline = checkpoints_dir / "crnn_baseline.pt"
    if baseline.is_file():
        return str(baseline.resolve())

    if checkpoints_dir.is_dir():
        for ext in ("*.ckpt", "*.pt"):
            for p in checkpoints_dir.glob(ext):
                if p.is_file():
                    return str(p.resolve())

    from src.config import resolve_model_search_dirs

    for ai_models in resolve_model_search_dirs():
        if ai_models.is_dir():
            for candidate_name in ("crnn_baseline.pt", "crnn.pt"):
                cand = ai_models / candidate_name
                if cand.is_file():
                    return str(cand.resolve())

    return None


def require_crnn_checkpoint(
    checkpoint_path: str | None = None,
    *,
    allow_random_init_for_testing: bool = False,
) -> str | None:
    """Require existing weights; random initialization needs an explicit test opt-in.

    File admission establishes availability, not checkpoint quality or provenance.
    An explicitly configured missing path never falls back to different weights.
    """
    contract_path = os.environ.get("CRNN_MODEL_CONTRACT")
    if contract_path:
        from src.models.crnn_contract import admit_crnn_contract

        artifact = admit_crnn_contract(
            contract_path,
            require_qualified=os.environ.get("CRNN_ALLOW_UNQUALIFIED_DIAGNOSTICS")
            != "1",
        )
        if (
            checkpoint_path is not None
            and Path(checkpoint_path).resolve() != artifact.checkpoint_path
        ):
            raise ValueError("Selected checkpoint differs from CRNN_MODEL_CONTRACT")
        return str(artifact.checkpoint_path)
    resolved = checkpoint_path
    if resolved is None:
        resolved = resolve_default_crnn_checkpoint()
    if resolved is None:
        if allow_random_init_for_testing:
            return None
        raise ValueError(
            "A CRNN checkpoint is required; random production inference is disabled"
        )
    if not resolved or not Path(resolved).is_file():
        raise FileNotFoundError(f"Configured CRNN checkpoint is not a file: {resolved}")
    return resolved
