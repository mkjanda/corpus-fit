"""Read configuration from the process environment, then repo-root env files.

A non-empty process environment value wins. Otherwise the loader reads the
repository-root ``.env.local``, then ``.env``. File values are never copied
into ``os.environ`` and are not printed.
"""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]


def read_env_value(path: Path, key: str) -> str | None:
    if not path.is_file():
        return None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() == key:
            return value.strip().strip("'").strip('"')
    return None


def env_setting(key: str, default: str) -> str:
    """Return ``key`` from the environment, then ``.env.local``, then ``.env``."""
    env_value = os.environ.get(key)
    if env_value:
        return env_value
    for candidate in (_REPO_ROOT / ".env.local", _REPO_ROOT / ".env"):
        loaded = read_env_value(candidate, key)
        if loaded:
            return loaded
    return default
