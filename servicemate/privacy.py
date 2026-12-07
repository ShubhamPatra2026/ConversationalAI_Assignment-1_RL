"""Privacy helpers (Task 4d).

Rules implemented in code:
  * Personal details never reach the log: member ids are hashed, free text is
    redacted (emails, phone numbers, names that the customer gave us, card-like
    numbers) and memory *values* are replaced by a short hash.
  * Every database / memory query is scoped by member_id (see db.py, memory.py).
"""
from __future__ import annotations

import hashlib
import re

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s-]{8,}\d)(?!\w)")
_CARD = re.compile(r"\b(?:\d[ -]?){13,16}\b")
_NAME_INTRO = re.compile(r"\b((?i:my name is|i am|i'm|this is))\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)")


_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
SAFE_KEYS = {"ts", "session_date", "date", "preview_date", "valid_from", "due_date", "new_due", "old_due",
             "pickup_deadline", "created", "run_id", "seq", "idempotency_key", "event", "run_tag", "case_id",
             "tool", "purpose", "model", "provider", "section", "intent", "pattern", "stage"}


def _keep_dates(repl: str):
    """Do not mistake ISO dates (2026-12-15) or ids for phone/card numbers."""
    def f(m):
        txt = m.group(0)
        return txt if _DATE.search(txt) else repl
    return f


def hash_id(value: str, salt: str = "servicemate-v20") -> str:
    if value is None:
        return "anon"
    return "h_" + hashlib.sha256((salt + str(value)).encode()).hexdigest()[:10]


def redact(text: str | None, extra_terms: list[str] | None = None) -> str:
    """Remove personal details from free text before it is logged."""
    if not text:
        return ""
    t = _EMAIL.sub("<EMAIL>", text)
    t = _CARD.sub(_keep_dates("<NUMBER>"), t)
    t = _PHONE.sub(_keep_dates("<PHONE>"), t)
    t = _NAME_INTRO.sub(lambda m: f"{m.group(1)} <NAME>", t)
    for term in extra_terms or []:
        if term and len(term) >= 3:
            t = re.sub(re.escape(term), "<PII>", t, flags=re.I)
    return t


def redact_obj(obj, extra_terms: list[str] | None = None):
    """Recursively redact strings inside dict/list payloads."""
    if isinstance(obj, str):
        return redact(obj, extra_terms)
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in SAFE_KEYS:
                out[k] = v
            elif k in {"member_id", "customer_id"} and isinstance(v, str):
                out[k] = hash_id(v)
            elif k in {"name", "full_name", "email", "phone"}:
                out[k] = "<PII>"
            else:
                out[k] = redact_obj(v, extra_terms)
        return out
    if isinstance(obj, list):
        return [redact_obj(x, extra_terms) for x in obj]
    return obj
