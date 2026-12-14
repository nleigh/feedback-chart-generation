"""Centralized, dependency-free path and runtime configuration resolvers.

All model, native server, GPU lock, and optional library directories resolve
from environment variables first (with lightweight `.env` fallback when unset),
then probe standard local or container mounts before falling back to user cache
directories. Keeping this module restricted to the Python standard library
ensures the minimal core distribution wheel imports without optional extras.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_WINDOWS_CONVENTIONAL_DRIVES: tuple[str, ...] = ("E", "C", "D")
_DOTENV_CACHE: dict[str, str] | None = None


def _load_dotenv_defaults() -> dict[str, str]:
    """Parse simple KEY=VALUE entries from repository `.env` without overriding OS env."""
    global _DOTENV_CACHE
    if _DOTENV_CACHE is not None:
        return _DOTENV_CACHE

    parsed: dict[str, str] = {}
    env_file = PROJECT_ROOT / ".env"
    if env_file.is_file():
        try:
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip("'\"")
                if key:
                    parsed[key] = value
        except OSError:
            pass
    _DOTENV_CACHE = parsed
    return parsed


def get_env(name: str, default: str = "") -> str:
    """Return a stripped environment variable value, consulting `.env` if unset."""
    direct = os.environ.get(name, "").strip()
    if direct:
        return direct
    dotenv_val = _load_dotenv_defaults().get(name, "").strip()
    if dotenv_val:
        return dotenv_val
    return default


def default_user_cache_dir() -> Path:
    """Return the platform-appropriate user cache root for model artifacts."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA", "").strip()
        root = Path(base) if base else (Path.home() / "AppData" / "Local")
        return root / "feedback-chart-generation"
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    root = Path(xdg) if xdg else (Path.home() / ".cache")
    return root / "feedback-chart-generation"


def resolve_models_dir() -> Path:
    """Resolve the primary AI models directory across local, Docker, and CI hosts."""
    for env_key in ("RS_MODELS_DIR", "MODELS_DIR"):
        configured = get_env(env_key)
        if configured:
            return Path(configured)

    if os.name == "nt":
        for drive in _WINDOWS_CONVENTIONAL_DRIVES:
            candidate = Path(f"{drive}:/AI/models")
            if candidate.is_dir():
                return candidate
    else:
        container_models = Path("/models")
        if container_models.is_dir():
            return container_models

    repo_models = PROJECT_ROOT / "data" / "models"
    if repo_models.is_dir():
        return repo_models

    return default_user_cache_dir() / "models"


def resolve_model_search_dirs(subdir: str = "") -> tuple[Path, ...]:
    """Return ordered, deduplicated model search directories for checkpoint discovery."""
    roots: list[Path] = []
    for env_key in ("RS_MODELS_DIR", "MODELS_DIR"):
        configured = get_env(env_key)
        if configured:
            roots.append(Path(configured))

    if os.name == "nt":
        for drive in _WINDOWS_CONVENTIONAL_DRIVES:
            candidate = Path(f"{drive}:/AI/models")
            if candidate.is_dir():
                roots.append(candidate)
    else:
        container_models = Path("/models")
        if container_models.is_dir():
            roots.append(container_models)

    roots.append(default_user_cache_dir() / "models")

    deduped: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        target = root / subdir if subdir else root
        norm = os.path.normcase(str(target))
        if norm not in seen:
            seen.add(norm)
            deduped.append(target)
    return tuple(deduped)


def resolve_llama_server_executable() -> Path:
    """Resolve the native `llama-server` executable path."""
    explicit = get_env("LLAMA_SERVER_BIN")
    if explicit:
        return Path(explicit)

    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    ai_tools = get_env("AI_TOOLS_DIR")
    if ai_tools:
        return Path(ai_tools) / "llama-server" / exe_name

    on_path = shutil.which("llama-server")
    if on_path:
        return Path(on_path)

    if os.name == "nt":
        for drive in ("C", "E", "D"):
            candidate = Path(f"{drive}:/AI/llama-server/{exe_name}")
            if candidate.is_file():
                return candidate

    return default_user_cache_dir() / "bin" / exe_name


def resolve_llm_model_path(filename: str = "gemma-4-12b-it-Q8_0.gguf") -> Path:
    """Resolve a GGUF model or projector path across configured model directories."""
    if filename == "gemma-4-12b-it-Q8_0.gguf":
        explicit = get_env("LLM_MODEL_PATH")
        if explicit:
            return Path(explicit)

    for directory in resolve_model_search_dirs():
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return resolve_models_dir() / filename


def resolve_startup_launchers_dir() -> Path:
    """Resolve an optional directory containing local native server launcher scripts."""
    explicit = get_env("AI_TOOLS_DIR")
    if explicit:
        return Path(explicit) / "startup-launchers"
    if os.name == "nt":
        for drive in ("C", "E", "D"):
            candidate = Path(f"{drive}:/AI/startup-launchers")
            if candidate.is_dir():
                return candidate
    return default_user_cache_dir() / "startup-launchers"


def resolve_tart_trial() -> Path:
    """Locate the locally provisioned TART checkout and its platform environment."""
    configured = get_env("FEEDBACK_TART_TRIAL") or get_env("RS_TART_TRIAL")
    return (
        Path(configured).resolve()
        if configured
        else PROJECT_ROOT / "scratch/tart-trial"
    )
