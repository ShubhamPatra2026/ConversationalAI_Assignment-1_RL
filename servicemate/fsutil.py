"""File-system helpers that also work on Windows.

On Windows a file that is still open (e.g. an SQLite database with a live
connection) cannot be deleted. All code closes its connections explicitly
(ServiceMate.close()); reset_dir() additionally retries for a moment and, if a
file is still locked, stops with a clear message instead of failing silently.
"""
from __future__ import annotations

import gc
import shutil
import time
from pathlib import Path


def reset_dir(path, retries: int = 6) -> Path:
    path = Path(path)
    last = None
    for attempt in range(retries):
        try:
            if path.exists():
                shutil.rmtree(path)
            path.mkdir(parents=True, exist_ok=True)
            return path
        except OSError as e:          # PermissionError / WinError 32 "file is being used by another process"
            last = e
            gc.collect()              # release any connection object that is no longer referenced
            time.sleep(0.25 * (attempt + 1))
    raise RuntimeError(f"Cannot reset folder {path}: {last}. A file inside it is still open - "
                       "close the Streamlit app or any other Python window using it, then try again.")
