"""Structured JSONL logger.

Every LLM call, tool call, memory operation, guard decision and turn is one
JSON object per line. Report numbers are produced by eval/report_from_log.py
from this file, so every figure is traceable to a log line (run_id + seq).

Personal details are removed before writing (privacy.redact_obj).
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .privacy import redact_obj

_LOCK = threading.Lock()


class JsonlLogger:
    def __init__(self, path: str, run_id: str | None = None, run_tag: str = "interactive"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.run_tag = run_tag
        self.seq = 0
        self.context: dict = {}   # session_id, member hash, session_date, case_id …
        # callable returning extra sensitive terms (the member's stored / pending memory
        # values). Every string in every event is redacted against them (Task 4d).
        self.redact_terms = None

    def set_context(self, **kw):
        self.context.update({k: v for k, v in kw.items()})

    def log(self, event: str, **payload) -> dict:
        try:
            terms = [t for t in (self.redact_terms() if callable(self.redact_terms) else []) if t]
        except Exception:
            terms = []
        with _LOCK:
            self.seq += 1
            rec = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "run_id": self.run_id,
                "run_tag": self.run_tag,
                "seq": self.seq,
                "event": event,
                **redact_obj(self.context, terms),
                **redact_obj(payload, terms),
            }
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            return rec


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.ms = round((time.perf_counter() - self.t0) * 1000, 2)
