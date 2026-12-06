"""Versioned business-rules engine (Special Challenge 5 - Changing Rules).

Design
------
* Rules live in data/rules.json, NOT in the prompt or in code constants.
  Each rule has a list of versions, each with an inclusive `valid_from` date.
* `RuleBook.get(rule_id, on_date)` returns the version valid on that date
  (latest version whose valid_from <= date).
* The *session date* is an explicit input of every session (UI date picker /
  CLI flag). It is passed to every tool; the LLM never decides which version
  applies - code does. The prompt only receives a `snapshot(session_date)`.
* Each rule declares an `anchor`:
    - session_date : the version valid on the session date is used
                     (cancellation fee, renewal limit, loan period …)
    - accrual_day  : used for fines - each overdue day is charged at the rate
                     valid on THAT day, so a rate change is never applied
                     retroactively. This was the main design decision the
                     challenge forced on us (see README / report Task 6).
* Every answer that uses a rule carries a citation like
  `RESERVATION_CANCEL_FEE@v2 (valid from 2026-12-15)` which is logged.
* `upcoming(on_date)` lists rule changes in the next N days so the assistant can
  warn customers ("from 15 Dec the fee becomes ₹10").
* `validate()` refuses malformed rule files (duplicate / unsorted dates,
  missing first version) - checked at start-up and by unit tests.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from .config import DATA_DIR

RULES_PATH = DATA_DIR / "rules.json"


def to_date(d) -> date:
    if isinstance(d, date):
        return d
    return date.fromisoformat(str(d)[:10])


@dataclass(frozen=True)
class RuleValue:
    rule_id: str
    version: str
    value: float | int
    valid_from: date
    valid_to: date | None          # exclusive end (start of next version) or None
    unit: str
    description: str

    @property
    def citation(self) -> str:
        return f"{self.rule_id}@{self.version} (valid from {self.valid_from.isoformat()})"


class RuleError(ValueError):
    pass


class RuleBook:
    def __init__(self, path: str | Path = RULES_PATH):
        self.path = Path(path)
        if not self.path.exists():  # e.g. fresh SM_DATA_DIR -> copy the shipped rule file
            import shutil
            from .config import ROOT
            self.path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / "data" / "rules.json", self.path)
        self.reload()

    # ------------------------------------------------------------------ loading
    def reload(self):
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.rules = {r["id"]: r for r in raw["rules"]}
        self.validate()

    def validate(self):
        for rid, r in self.rules.items():
            vs = r.get("versions") or []
            if not vs:
                raise RuleError(f"{rid}: no versions")
            dates = [to_date(v["valid_from"]) for v in vs]
            if dates != sorted(dates):
                raise RuleError(f"{rid}: versions must be sorted by valid_from")
            if len(set(dates)) != len(dates):
                raise RuleError(f"{rid}: two versions start on the same date")
            if r.get("anchor", "session_date") not in {"session_date", "accrual_day"}:
                raise RuleError(f"{rid}: unknown anchor {r.get('anchor')}")

    def save(self):
        self.validate()
        data = {"_comment": "Versioned library rules", "rules": list(self.rules.values())}
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def add_version(self, rule_id: str, valid_from: str, value, note: str = "") -> RuleValue:
        """Admin operation: publish a new rule version (used from the UI)."""
        r = self.rules[rule_id]
        vf = to_date(valid_from)
        if any(to_date(v["valid_from"]) == vf for v in r["versions"]):
            raise RuleError("A version already starts on that date")
        n = len(r["versions"]) + 1
        r["versions"].append({"version": f"v{n}", "valid_from": vf.isoformat(), "value": value, "note": note})
        r["versions"].sort(key=lambda v: v["valid_from"])
        self.validate()
        self.save()
        return self.get(rule_id, vf)

    # ------------------------------------------------------------------ queries
    def get(self, rule_id: str, on_date) -> RuleValue:
        if rule_id not in self.rules:
            raise RuleError(f"Unknown rule {rule_id}")
        r = self.rules[rule_id]
        d = to_date(on_date)
        chosen, nxt = None, None
        for v in r["versions"]:
            if to_date(v["valid_from"]) <= d:
                chosen = v
            elif nxt is None:
                nxt = v
        if chosen is None:
            raise RuleError(f"{rule_id}: no version valid on {d}")
        return RuleValue(
            rule_id=rule_id,
            version=chosen["version"],
            value=chosen["value"],
            valid_from=to_date(chosen["valid_from"]),
            valid_to=to_date(nxt["valid_from"]) if nxt else None,
            unit=r.get("unit", ""),
            description=r.get("description", ""),
        )

    def value(self, rule_id: str, on_date):
        return self.get(rule_id, on_date).value

    def snapshot(self, on_date, topics: list[str] | None = None) -> list[RuleValue]:
        return [
            self.get(rid, on_date)
            for rid, r in self.rules.items()
            if topics is None or r.get("topic") in topics
        ]

    def snapshot_text(self, on_date, topics: list[str] | None = None) -> str:
        lines = [f"Rules valid on {to_date(on_date).isoformat()}:"]
        for rv in self.snapshot(on_date, topics):
            lines.append(f"- {rv.rule_id}={rv.value} {rv.unit} [{rv.version}] : {rv.description}")
        return "\n".join(lines)

    def upcoming(self, on_date, within_days: int = 30) -> list[dict]:
        d = to_date(on_date)
        out = []
        for rid, r in self.rules.items():
            cur = self.get(rid, d)
            for v in r["versions"]:
                vf = to_date(v["valid_from"])
                if d < vf <= d + timedelta(days=within_days):
                    out.append({
                        "rule_id": rid, "from": vf.isoformat(), "old": cur.value,
                        "new": v["value"], "unit": r.get("unit", ""), "version": v["version"],
                        "description": r.get("description", ""),
                    })
        return sorted(out, key=lambda x: x["from"])

    def topic_of(self, rule_id: str) -> str:
        return self.rules[rule_id].get("topic", "")

    # ------------------------------------------------------------ fine maths
    def compute_overdue_fine(self, due_date, until_date, session_date=None) -> dict:
        """Fine for one item overdue from (due_date, until_date].

        Each overdue day uses FINE_PER_DAY valid on that day (accrual_day
        anchor). The per-item cap uses the version valid on the session date.
        Returns amount and a per-version breakdown for explanation / logging.
        """
        due, until = to_date(due_date), to_date(until_date)
        session = to_date(session_date or until_date)
        breakdown: dict[str, dict] = {}
        day = due + timedelta(days=1)
        while day <= until:
            rv = self.get("FINE_PER_DAY", day)
            b = breakdown.setdefault(rv.version, {"rate": rv.value, "days": 0, "valid_from": rv.valid_from.isoformat()})
            b["days"] += 1
            day += timedelta(days=1)
        raw = sum(b["rate"] * b["days"] for b in breakdown.values())
        cap = self.get("FINE_CAP_PER_ITEM", session)
        amount = min(raw, cap.value)
        citations = [f"FINE_PER_DAY@{v}" for v in breakdown] + [cap.citation]
        return {
            "overdue_days": sum(b["days"] for b in breakdown.values()),
            "raw_amount": raw,
            "cap": cap.value,
            "amount": amount,
            "capped": raw > cap.value,
            "breakdown": breakdown,
            "citations": citations,
        }


_DEFAULT: RuleBook | None = None


def default_rulebook() -> RuleBook:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = RuleBook()
    return _DEFAULT
