"""Toolkit configuration: environment variables, config file, and defaults."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

MODELS_DIR_DEFAULT = str(Path.home() / "models")
LLAMA_SWAP_API_DEFAULT = "http://localhost:8888"
LLAMA_SWAP_CONFIG_DEFAULT = "/opt/llama-swap/config.yaml"
DOWNLOADS_DIR_DEFAULT = str(Path.home() / "models" / "downloads")


@lru_cache(maxsize=1)
def get_models_dir() -> str:
    """Return the local models directory.

    Priority: TOOLKIT_MODELS_DIR env var > config file > ~/models
    """
    return _resolve_path("TOOLKIT_MODELS_DIR", MODELS_DIR_DEFAULT)


@lru_cache(maxsize=1)
def get_llama_swap_api() -> str:
    """Return the llama-swap API base URL.

    Priority: TOOLKIT_LLAMA_SWAP_API env var > config file > http://localhost:8888
    """
    env = os.environ.get("TOOLKIT_LLAMA_SWAP_API", "").strip()
    if env:
        return env.rstrip("/")
    return LLAMA_SWAP_API_DEFAULT


@lru_cache(maxsize=1)
def get_llama_swap_config_path() -> str:
    """Return the llama-swap config file path.

    Priority: TOOLKIT_LLAMA_SWAP_CONFIG env var > config file > /opt/llama-swap/config.yaml
    """
    env = os.environ.get("TOOLKIT_LLAMA_SWAP_CONFIG", "").strip()
    if env:
        return env
    return LLAMA_SWAP_CONFIG_DEFAULT


@lru_cache(maxsize=1)
def get_downloads_dir() -> str:
    """Return the downloads directory for new model files.

    Priority: TOOLKIT_DOWNLOADS_DIR env var > config file > ~/models/downloads
    """
    return _resolve_path("TOOLKIT_DOWNLOADS_DIR", DOWNLOADS_DIR_DEFAULT)


@lru_cache(maxsize=1)
def get_bench_results_dir() -> str:
    """Return the directory for storing benchmark results.

    Priority: TOOLKIT_BENCH_RESULTS_DIR env var > config file > ~/.toolkit/benchmarks
    """
    default = str(Path.home() / ".toolkit" / "benchmarks")
    return _resolve_path("TOOLKIT_BENCH_RESULTS_DIR", default)


def _resolve_path(env_var: str, default: str) -> str:
    """Resolve a path from env var or use default, expanding ~ and resolving symlinks."""
    env = os.environ.get(env_var, "").strip()
    if not env:
        env = default
    path = Path(env).expanduser()
    try:
        path = path.resolve(strict=False)
    except OSError:
        pass
    return str(path)


@lru_cache(maxsize=1)
def get_config_file_path() -> Optional[str]:
    """Return the config file path if it exists.

    Searches in order:
    1. ~/.toolkit.toml
    2. ./toolkit.toml
    3. ./.toolkit.toml
    """
    candidates = [
        Path.home() / ".toolkit.toml",
        Path.cwd() / "toolkit.toml",
        Path.cwd() / ".toolkit.toml",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return None
