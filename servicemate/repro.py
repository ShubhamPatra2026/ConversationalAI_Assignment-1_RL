"""Reproducibility details written to the log at the start of every run (OI-10).

`env_info()` returns the Python version, OS, versions of the packages the
project uses, and the git commit of the code that produced the numbers.
The model id, provider, endpoint and generation settings are logged next to
it by the caller (Settings.public_dict()). It is computed once per process.
"""
from __future__ import annotations

import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ("streamlit", "pandas", "requests", "python-dotenv", "pytest", "tiktoken")


def _pkg_version(name: str) -> str | None:
    try:
        from importlib.metadata import PackageNotFoundError, version
        try:
            return version(name)
        except PackageNotFoundError:
            return None
    except Exception:  # pragma: no cover
        return None


def _git(*args: str) -> str | None:
    try:
        # --no-optional-locks: a read must never leave an index.lock behind
        p = subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=10)
        return p.stdout.strip() if p.returncode == 0 else None
    except Exception:
        return None


@lru_cache(maxsize=1)
def env_info() -> dict:
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "python": platform.python_version(),
        "python_impl": platform.python_implementation(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "packages": {p: _pkg_version(p) for p in PACKAGES},
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),   # True = uncommitted changes to tracked files
        "argv0": Path(sys.argv[0]).name if sys.argv and sys.argv[0] else None,
    }
