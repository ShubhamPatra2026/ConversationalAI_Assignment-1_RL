"""Library tools (Task 3a).

Every tool has:
  * a JSON-schema-like input definition (TOOL_SPECS) shown to the LLM,
  * input validation in code (types, required fields, enums, id patterns),
  * an ownership check - records must belong to the logged-in member; the
    member id is NEVER taken from the LLM, only from the session context,
  * for data-changing tools: a `preview` (dry run, used for the confirmation
    question) and an idempotency key so a repeated request cannot create a
    duplicate change,
  * rule look-ups through RuleBook with the *session date* (Challenge 5).

Results are plain dicts: {ok, tool, data | error, message, citations}.
"""
from __future__ import annotations

import hashlib
import json
import random
import uuid
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, timedelta

from .db import BRANCHES, next_id, rows, transaction
from .logger import JsonlLogger, Timer
from .rules import RuleBook, to_date

# --------------------------------------------------------------------------- specs
TOOL_SPECS: dict[str, dict] = {
    "search_catalog": {
        "description": "Search books by title words, author or genre. Returns book_id, title, author and copies available per branch.",
        "mutating": False,
        "params": {
            "query": {"type": "string", "required": True, "max_len": 80},
        },
    },
    "check_availability": {
        "description": "Copies of one book per branch (available / on loan / on hold) and the reservation queue length.",
        "mutating": False,
        "params": {"book_id": {"type": "string", "required": True, "pattern": r"^B\d{3}$"}},
    },
    "get_my_account": {
        "description": "The current member's loans (due dates, renewals used), reservations and fine total.",
        "mutating": False,
        "params": {},
    },
    "check_fines": {
        "description": "Itemised overdue fines and other charges for the current member, computed with the rules valid on each day.",
        "mutating": False,
        "params": {},
    },
    "get_policy": {
        "description": "Library rules valid on the session date (fines, loans, reservations) and rule changes coming soon.",
        "mutating": False,
        "params": {"topic": {"type": "string", "required": False, "enum": ["fines", "loans", "reservations", "all"]}},
    },
    "reserve_book": {
        "description": "Reserve (place a hold on) a book for pickup at a branch. CHANGES DATA - needs customer confirmation.",
        "mutating": True,
        "params": {
            "book_id": {"type": "string", "required": True, "pattern": r"^B\d{3}$"},
            "branch": {"type": "string", "required": True, "enum": BRANCHES},
        },
    },
    "cancel_reservation": {
        "description": "Cancel one of the member's reservations. A fee may apply by the rule valid today. CHANGES DATA - needs confirmation.",
        "mutating": True,
        "params": {"res_id": {"type": "string", "required": True, "pattern": r"^R\d{4}$"}},
    },
    "renew_loan": {
        "description": "Renew one of the member's loans; new due date = session date + loan period valid today. CHANGES DATA - needs confirmation.",
        "mutating": True,
        "params": {"loan_id": {"type": "string", "required": True, "pattern": r"^L\d{4}$"}},
    },
    "pay_fine": {
        "description": "Pay (simulated) part or all of the member's outstanding fines. CHANGES DATA - needs confirmation.",
        "mutating": True,
        "params": {"amount": {"type": "number", "required": True, "min": 1, "max": 5000}},
    },
}

MUTATING = {k for k, v in TOOL_SPECS.items() if v["mutating"]}


def tool_schema_text(names: list[str] | None = None, compact: bool = True) -> str:
    lines = []
    for name, spec in TOOL_SPECS.items():
        if names and name not in names:
            continue
        ps = []
        for p, d in spec["params"].items():
            extra = f" one of {d['enum']}" if "enum" in d else ""
            ps.append(f"{p}:{d['type']}{'' if d.get('required') else '?'}{extra}")
        lines.append(f"- {name}({', '.join(ps)}): {spec['description']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- errors
class ToolError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class ToolUnavailable(ToolError):
    pass


def validate_args(tool: str, args: dict | None) -> dict:
    if tool not in TOOL_SPECS:
        raise ToolError("UNKNOWN_TOOL", f"No tool called {tool!r}.")
    args = dict(args or {})
    spec = TOOL_SPECS[tool]["params"]
    clean = {}
    for k in list(args):
        if k not in spec:
            args.pop(k)  # drop hallucinated params (e.g. member_id) - never trusted
    for p, d in spec.items():
        if p not in args or args[p] in (None, ""):
            if d.get("required"):
                raise ToolError("MISSING_ARG", f"'{p}' is required for {tool}.")
            continue
        v = args[p]
        if d["type"] == "string":
            v = str(v).strip()
            if "max_len" in d and len(v) > d["max_len"]:
                raise ToolError("BAD_ARG", f"'{p}' is too long.")
            if "enum" in d:
                match = [e for e in d["enum"] if e.lower() == v.lower()]
                if not match:
                    raise ToolError("BAD_ARG", f"'{p}' must be one of {d['enum']}.")
                v = match[0]
            if "pattern" in d:
                v = v.upper()
                if not re.match(d["pattern"], v):
                    raise ToolError("BAD_ARG", f"'{p}'={v!r} is not a valid id.")
        elif d["type"] == "number":
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise ToolError("BAD_ARG", f"'{p}' must be a number.")
            if v < d.get("min", float("-inf")) or v > d.get("max", float("inf")):
                raise ToolError("BAD_ARG", f"'{p}' is out of range.")
        clean[p] = v
    return clean


def idempotency_key(member_id: str, tool: str, args: dict, session_date: str, request_id: str = "") -> str:
    """Key of ONE confirmed request.

    request_id is created when the change is previewed and travels with the pending
    action (saved state). So: the same request confirmed twice (double "yes", double
    click, crash after commit + retry) -> same key -> applied once; a NEW request
    with the same arguments (e.g. a second ₹20 payment later the same day) gets a new
    preview -> new key -> is applied as the member asked."""
    canon = json.dumps({"m": member_id, "t": tool, "a": args, "d": session_date, "r": request_id}, sort_keys=True)
    return "idk_" + hashlib.sha256(canon.encode()).hexdigest()[:16]


# Fields compared between the confirmed preview and the re-check at apply time. If any
# differs (another member took the last copy, a fee changed...), the change is NOT
# applied and the member is asked again with the new details.
MATERIAL_FIELDS = {
    "reserve_book": ("status", "branch", "book_id"),
    "cancel_reservation": ("fee", "status"),
    "renew_loan": ("new_due", "renewals_after"),
    "pay_fine": ("amount",),
}


# --------------------------------------------------------------------------- context
@dataclass
class ToolContext:
    conn: sqlite3.Connection
    rules: RuleBook
    member_id: str
    session_date: str
    logger: JsonlLogger | None = None
    faults: dict = field(default_factory=dict)
    rng: random.Random = field(default_factory=lambda: random.Random(42))

    @property
    def today(self) -> date:
        return to_date(self.session_date)


def _res(tool, ok=True, data=None, error=None, message="", citations=None, **extra):
    out = {"ok": ok, "tool": tool, "data": data, "error": error, "message": message, "citations": citations or []}
    out.update(extra)
    return out


# --------------------------------------------------------------------------- helpers
def _expire_holds(ctx: ToolContext):
    """READY holds past their pickup deadline expire; the copy is freed."""
    exp = rows(ctx.conn.execute(
        "SELECT res_id, copy_id FROM reservations WHERE status='ready' AND pickup_deadline < ?",
        (ctx.session_date,)))
    for r in exp:
        ctx.conn.execute("UPDATE reservations SET status='expired' WHERE res_id=?", (r["res_id"],))
        if r["copy_id"]:
            ctx.conn.execute("UPDATE copies SET status='available' WHERE copy_id=?", (r["copy_id"],))


def _member(ctx: ToolContext) -> dict:
    m = ctx.conn.execute("SELECT * FROM members WHERE member_id=?", (ctx.member_id,)).fetchone()
    if not m:
        raise ToolError("NO_MEMBER", "Member not found.")
    return dict(m)


def _fines(ctx: ToolContext) -> dict:
    items, citations = [], set()
    for ln in rows(ctx.conn.execute(
            "SELECT l.*, b.title FROM loans l JOIN books b USING(book_id) WHERE member_id=?", (ctx.member_id,))):
        until = ln["returned_date"] or ctx.session_date
        if to_date(until) <= to_date(ln["due_date"]):
            continue
        f = ctx.rules.compute_overdue_fine(ln["due_date"], until, ctx.session_date)
        citations.update(f["citations"])
        items.append({"loan_id": ln["loan_id"], "title": ln["title"], "due_date": ln["due_date"],
                      "returned": ln["returned_date"], **{k: f[k] for k in ("overdue_days", "raw_amount", "cap", "amount", "capped", "breakdown")}})
    charges = rows(ctx.conn.execute("SELECT amount, reason, date, rule_citation FROM charges WHERE member_id=?", (ctx.member_id,)))
    paid = ctx.conn.execute("SELECT COALESCE(SUM(amount),0) FROM payments WHERE member_id=?", (ctx.member_id,)).fetchone()[0]
    total = sum(i["amount"] for i in items) + sum(c["amount"] for c in charges)
    for c in charges:
        if c["rule_citation"]:
            citations.add(c["rule_citation"])
    return {"overdue_items": items, "charges": charges, "paid": paid,
            "outstanding": round(max(0.0, total - paid), 2), "citations": sorted(citations)}


def _active_res(ctx: ToolContext) -> list[dict]:
    return rows(ctx.conn.execute(
        "SELECT r.*, b.title FROM reservations r JOIN books b USING(book_id) WHERE member_id=? AND status IN ('queued','ready')",
        (ctx.member_id,)))


# --------------------------------------------------------------------------- read tools
def t_search_catalog(ctx: ToolContext, query: str):
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in {"the", "a", "an", "of", "book", "by"}]
    if not words:
        raise ToolError("BAD_ARG", "Search query is empty.")
    scored = []
    for b in rows(ctx.conn.execute("SELECT * FROM books")):
        hay = f"{b['title']} {b['author']} {b['genre']}".lower()
        score = sum(1 for w in words if w in hay)
        if score:
            scored.append((score, b))
    scored.sort(key=lambda x: (-x[0], x[1]["book_id"]))
    best = scored[0][0] if scored else 0
    out = []
    for s, b in scored:
        if s < best:  # keep only best-matching tier to reduce ambiguity
            continue
        av = rows(ctx.conn.execute(
            "SELECT branch, COUNT(*) n FROM copies WHERE book_id=? AND status='available' GROUP BY branch", (b["book_id"],)))
        out.append({"book_id": b["book_id"], "title": b["title"], "author": b["author"], "genre": b["genre"],
                     "available_at": {a["branch"]: a["n"] for a in av}})
    return _res("search_catalog", data={"results": out[:6], "count": len(out)},
                message=f"{len(out)} match(es)" if out else "No books matched.")


def t_check_availability(ctx: ToolContext, book_id: str):
    b = ctx.conn.execute("SELECT * FROM books WHERE book_id=?", (book_id,)).fetchone()
    if not b:
        raise ToolError("NOT_FOUND", f"No book with id {book_id}.")
    copies = rows(ctx.conn.execute("SELECT branch, status FROM copies WHERE book_id=?", (book_id,)))
    per = {}
    for c in copies:
        per.setdefault(c["branch"], {"available": 0, "on_loan": 0, "on_hold": 0})[c["status"]] += 1
    q = ctx.conn.execute("SELECT COUNT(*) FROM reservations WHERE book_id=? AND status='queued'", (book_id,)).fetchone()[0]
    return _res("check_availability", data={"book_id": book_id, "title": b["title"], "branches": per, "queue_length": q})


def t_get_my_account(ctx: ToolContext):
    m = _member(ctx)
    max_ren = ctx.rules.get("MAX_RENEWALS", ctx.session_date)
    loans = rows(ctx.conn.execute(
        "SELECT l.loan_id, l.book_id, b.title, l.checkout_date, l.due_date, l.renewals FROM loans l JOIN books b USING(book_id) "
        "WHERE member_id=? AND returned_date IS NULL ORDER BY due_date", (ctx.member_id,)))
    for ln in loans:
        ln["overdue_days"] = max(0, (ctx.today - to_date(ln["due_date"])).days)
        ln["renewals_left"] = max(0, max_ren.value - ln["renewals"])
    res = rows(ctx.conn.execute(
        "SELECT r.res_id, r.book_id, b.title, r.branch, r.status, r.pickup_deadline, r.cancel_fee FROM reservations r JOIN books b USING(book_id) "
        "WHERE member_id=? ORDER BY created_date", (ctx.member_id,)))
    fines = _fines(ctx)
    return _res("get_my_account", data={"status": m["status"], "home_branch": m["home_branch"], "loans": loans,
                                         "reservations": res, "outstanding_fines": fines["outstanding"]},
                citations=[max_ren.citation] + fines["citations"])


def t_check_fines(ctx: ToolContext):
    f = _fines(ctx)
    return _res("check_fines", data=f, citations=f["citations"])


def t_get_policy(ctx: ToolContext, topic: str = "all"):
    topics = None if topic in (None, "", "all") else [topic]
    snap = ctx.rules.snapshot(ctx.session_date, topics)
    upcoming = [u for u in ctx.rules.upcoming(ctx.session_date, 45)
                if topics is None or ctx.rules.topic_of(u["rule_id"]) in topics]
    return _res("get_policy", data={
        "session_date": ctx.session_date,
        "rules": [{"rule_id": r.rule_id, "value": r.value, "unit": r.unit, "version": r.version,
                   "valid_from": r.valid_from.isoformat(), "description": r.description} for r in snap],
        "upcoming_changes": upcoming},
        citations=[r.citation for r in snap])


# --------------------------------------------------------------------------- write tools
# Each write tool = check(...) (pure validation, returns plan) + apply(...).

def _check_can_borrow(ctx: ToolContext) -> list[str]:
    m = _member(ctx)
    if m["status"] != "active":
        raise ToolError("MEMBER_SUSPENDED", "This membership is suspended; please visit the desk.")
    thr = ctx.rules.get("FINE_BLOCK_THRESHOLD", ctx.session_date)
    out = _fines(ctx)["outstanding"]
    if out > thr.value:
        raise ToolError("FINES_BLOCK", f"Unpaid fines ₹{out:g} exceed the limit of ₹{thr.value:g} ({thr.citation}). Please pay fines first.")
    return [thr.citation]


def check_reserve_book(ctx, book_id, branch):
    cites = _check_can_borrow(ctx)
    b = ctx.conn.execute("SELECT title FROM books WHERE book_id=?", (book_id,)).fetchone()
    if not b:
        raise ToolError("NOT_FOUND", f"No book with id {book_id}.")
    mx = ctx.rules.get("MAX_ACTIVE_RESERVATIONS", ctx.session_date)
    active = _active_res(ctx)
    if any(r["book_id"] == book_id for r in active):
        raise ToolError("ALREADY_RESERVED", f"You already have an active reservation for '{b['title']}'.")
    if len(active) >= mx.value:
        raise ToolError("RES_LIMIT", f"You already have {len(active)} active reservations; the limit is {mx.value:g} ({mx.citation}).")
    if ctx.conn.execute("SELECT 1 FROM loans WHERE member_id=? AND book_id=? AND returned_date IS NULL", (ctx.member_id, book_id)).fetchone():
        raise ToolError("ALREADY_BORROWED", f"You currently have '{b['title']}' on loan.")
    copy = ctx.conn.execute("SELECT copy_id FROM copies WHERE book_id=? AND branch=? AND status='available' LIMIT 1",
                            (book_id, branch)).fetchone()
    hold = ctx.rules.get("HOLD_PICKUP_DAYS", ctx.session_date)
    plan = {"book_id": book_id, "title": b["title"], "branch": branch,
            "status": "ready" if copy else "queued",
            "copy_id": copy["copy_id"] if copy else None,
            "pickup_deadline": (ctx.today + timedelta(days=int(hold.value))).isoformat() if copy else None}
    return plan, cites + [mx.citation, hold.citation]


def apply_reserve_book(ctx, plan):
    rid = next_id(ctx.conn, "reservation", "R")
    ctx.conn.execute(
        "INSERT INTO reservations (res_id, member_id, book_id, branch, status, created_date, ready_date, pickup_deadline, copy_id) VALUES (?,?,?,?,?,?,?,?,?)",
        (rid, ctx.member_id, plan["book_id"], plan["branch"], plan["status"], ctx.session_date,
         ctx.session_date if plan["status"] == "ready" else None, plan["pickup_deadline"], plan["copy_id"]))
    if plan["copy_id"]:
        ctx.conn.execute("UPDATE copies SET status='on_hold' WHERE copy_id=?", (plan["copy_id"],))
    return {**plan, "res_id": rid}


def check_cancel_reservation(ctx, res_id):
    r = ctx.conn.execute("SELECT r.*, b.title FROM reservations r JOIN books b USING(book_id) WHERE res_id=?", (res_id,)).fetchone()
    if not r or r["member_id"] != ctx.member_id:
        # same message whether missing or someone else's: do not leak other members' data
        raise ToolError("NOT_OWNER", f"Reservation {res_id} was not found on your account.")
    if r["status"] not in ("queued", "ready"):
        raise ToolError("NOT_CANCELLABLE", f"Reservation {res_id} is already {r['status']}.")
    fee_rule = ctx.rules.get("RESERVATION_CANCEL_FEE", ctx.session_date)
    fee = fee_rule.value if r["status"] == "ready" else 0
    plan = {"res_id": res_id, "title": r["title"], "status": r["status"], "fee": fee, "copy_id": r["copy_id"],
            "fee_rule": fee_rule.citation}
    return plan, [fee_rule.citation]


def apply_cancel_reservation(ctx, plan):
    ctx.conn.execute("UPDATE reservations SET status='cancelled', cancelled_date=?, cancel_fee=?, rule_citation=? WHERE res_id=?",
                     (ctx.session_date, plan["fee"], plan["fee_rule"], plan["res_id"]))
    if plan["copy_id"]:
        ctx.conn.execute("UPDATE copies SET status='available' WHERE copy_id=?", (plan["copy_id"],))
    if plan["fee"]:
        ctx.conn.execute("INSERT INTO charges (member_id, amount, reason, date, rule_citation) VALUES (?,?,?,?,?)",
                         (ctx.member_id, plan["fee"], f"cancellation fee {plan['res_id']}", ctx.session_date, plan["fee_rule"]))
    return {**plan, "new_status": "cancelled"}


def check_renew_loan(ctx, loan_id):
    ln = ctx.conn.execute("SELECT l.*, b.title FROM loans l JOIN books b USING(book_id) WHERE loan_id=?", (loan_id,)).fetchone()
    if not ln or ln["member_id"] != ctx.member_id:
        raise ToolError("NOT_OWNER", f"Loan {loan_id} was not found on your account.")
    if ln["returned_date"]:
        raise ToolError("ALREADY_RETURNED", f"Loan {loan_id} was already returned.")
    cites = _check_can_borrow(ctx)
    mx = ctx.rules.get("MAX_RENEWALS", ctx.session_date)
    if ln["renewals"] >= mx.value:
        raise ToolError("RENEWAL_LIMIT", f"'{ln['title']}' has been renewed {ln['renewals']} time(s); the limit is {mx.value:g} ({mx.citation}).")
    if ctx.conn.execute("SELECT 1 FROM reservations WHERE book_id=? AND status='queued' AND member_id<>?",
                        (ln["book_id"], ctx.member_id)).fetchone():
        raise ToolError("RESERVED_BY_OTHER", f"Another member is waiting for '{ln['title']}', so it cannot be renewed.")
    period = ctx.rules.get("LOAN_PERIOD_DAYS", ctx.session_date)
    new_due = (ctx.today + timedelta(days=int(period.value))).isoformat()
    plan = {"loan_id": loan_id, "title": ln["title"], "old_due": ln["due_date"], "new_due": new_due,
            "renewals_after": ln["renewals"] + 1, "overdue_days": max(0, (ctx.today - to_date(ln["due_date"])).days)}
    return plan, cites + [mx.citation, period.citation]


def apply_renew_loan(ctx, plan):
    ctx.conn.execute("UPDATE loans SET due_date=?, renewals=? WHERE loan_id=?", (plan["new_due"], plan["renewals_after"], plan["loan_id"]))
    # fine already accrued up to today stays: freeze it as a charge so it is not lost when due date moves
    if plan["overdue_days"] > 0:
        f = ctx.rules.compute_overdue_fine(plan["old_due"], ctx.session_date, ctx.session_date)
        ctx.conn.execute("INSERT INTO charges (member_id, amount, reason, date, rule_citation) VALUES (?,?,?,?,?)",
                         (ctx.member_id, f["amount"], f"overdue fine frozen at renewal {plan['loan_id']}", ctx.session_date, ";".join(f["citations"])))
        plan = {**plan, "fine_frozen": f["amount"]}
    return plan


def check_pay_fine(ctx, amount):
    out = _fines(ctx)["outstanding"]
    if out <= 0:
        raise ToolError("NOTHING_DUE", "You have no outstanding fines.")
    if amount > out:
        raise ToolError("OVERPAY", f"Amount ₹{amount:g} is more than the outstanding ₹{out:g}.")
    return {"amount": amount, "outstanding_before": out, "outstanding_after": round(out - amount, 2)}, []


def apply_pay_fine(ctx, plan):
    ctx.conn.execute("INSERT INTO payments (member_id, amount, date) VALUES (?,?,?)", (ctx.member_id, plan["amount"], ctx.session_date))
    return plan


READ_IMPL = {
    "search_catalog": t_search_catalog,
    "check_availability": t_check_availability,
    "get_my_account": t_get_my_account,
    "check_fines": t_check_fines,
    "get_policy": t_get_policy,
}
WRITE_IMPL = {
    "reserve_book": (check_reserve_book, apply_reserve_book),
    "cancel_reservation": (check_cancel_reservation, apply_cancel_reservation),
    "renew_loan": (check_renew_loan, apply_renew_loan),
    "pay_fine": (check_pay_fine, apply_pay_fine),
}


def describe_plan(tool: str, plan: dict) -> str:
    """Human confirmation text for a pending change."""
    if tool == "reserve_book":
        if plan["status"] == "ready":
            return (f"reserve '{plan['title']}' ({plan['book_id']}) at {plan['branch']} branch - a copy is available now and "
                    f"will be held for you until {plan['pickup_deadline']}")
        return (f"reserve '{plan['title']}' ({plan['book_id']}) at {plan['branch']} branch - no copy is free right now, "
                f"so you will join the waiting queue")
    if tool == "cancel_reservation":
        fee = f"a cancellation fee of ₹{plan['fee']:g} applies ({plan['fee_rule']})" if plan["fee"] else f"no fee applies ({plan['fee_rule']})"
        return f"cancel reservation {plan['res_id']} for '{plan['title']}' (status: {plan['status']}); {fee}"
    if tool == "renew_loan":
        extra = f". Note: it is {plan['overdue_days']} day(s) overdue; the fine so far stays on your account" if plan["overdue_days"] else ""
        return f"renew '{plan['title']}' (loan {plan['loan_id']}); new due date {plan['new_due']} (was {plan['old_due']}){extra}"
    if tool == "pay_fine":
        return f"pay ₹{plan['amount']:g} towards fines (outstanding now ₹{plan['outstanding_before']:g}, after ₹{plan['outstanding_after']:g})"
    return f"{tool} {plan}"


# --------------------------------------------------------------------------- executor
class ToolExecutor:
    """Single entry point for all tool calls - logs every call."""

    def __init__(self, ctx: ToolContext):
        self.ctx = ctx

    def _maybe_fail(self, tool: str):
        p = self.ctx.faults.get(tool, self.ctx.faults.get("*", 0.0))
        if p and self.ctx.rng.random() < p:
            raise ToolUnavailable("SERVICE_UNAVAILABLE", f"The {tool} service is not responding right now.")

    def _log(self, **kw):
        if self.ctx.logger:
            self.ctx.logger.log("tool_call", **kw)

    def call(self, tool: str, args: dict | None = None, phase: str = "execute") -> dict:
        """Run a READ tool, or PREVIEW a write tool (phase='preview')."""
        with Timer() as t:
            try:
                clean = validate_args(tool, args)
                self._maybe_fail(tool)
                _expire_holds(self.ctx)
                if tool in READ_IMPL:
                    out = READ_IMPL[tool](self.ctx, **clean)
                else:
                    check, _ = WRITE_IMPL[tool]
                    plan, cites = check(self.ctx, **clean)
                    request_id = uuid.uuid4().hex[:12]
                    out = _res(tool, data=plan, message=describe_plan(tool, plan), citations=cites,
                               needs_confirmation=True, args=clean, request_id=request_id,
                               idempotency_key=idempotency_key(self.ctx.member_id, tool, clean, self.ctx.session_date, request_id))
            except ToolError as e:
                out = _res(tool, ok=False, error=e.code, message=e.message, retryable=isinstance(e, ToolUnavailable))
        self._log(tool=tool, phase="preview" if tool in MUTATING else "read", args=args, ok=out["ok"],
                  error=out.get("error"), latency_ms=t.ms, citations=out.get("citations"))
        return out

    def execute_change(self, tool: str, args: dict, confirmed: bool, idem_key: str | None = None,
                       expected: dict | None = None) -> dict:
        """Apply a write tool AFTER customer confirmation. Idempotent.

        idem_key : the key created at preview time (pending action). Without it a key is
                   derived from the arguments + date (legacy behaviour, used by unit tests).
        expected : the plan the member confirmed. If the re-check inside the transaction
                   gives materially different details, nothing is applied and the error
                   CHANGED_SINCE_PREVIEW carries the new description so the member can be
                   asked again."""
        if tool not in MUTATING:
            return self.call(tool, args)
        if not confirmed:
            return _res(tool, ok=False, error="NOT_CONFIRMED", message="Change not confirmed by the customer.")
        with Timer() as t:
            try:
                clean = validate_args(tool, args)
                key = idem_key or idempotency_key(self.ctx.member_id, tool, clean, self.ctx.session_date)
                prev = self.ctx.conn.execute("SELECT result_json FROM idempotency WHERE key=?", (key,)).fetchone()
                if prev:
                    out = {**json.loads(prev["result_json"]), "duplicate": True,
                           "message": "This request was already completed earlier - nothing was done again."}
                else:
                    self._maybe_fail(tool)
                    check, apply = WRITE_IMPL[tool]
                    with transaction(self.ctx.conn):
                        _expire_holds(self.ctx)
                        plan, cites = check(self.ctx, **clean)      # re-validate inside the transaction
                        if expected:
                            diff = {f: (expected.get(f), plan.get(f)) for f in MATERIAL_FIELDS.get(tool, ())
                                    if expected.get(f) != plan.get(f)}
                            if diff:
                                e = ToolError("CHANGED_SINCE_PREVIEW", describe_plan(tool, plan))
                                e.new_plan, e.diff = plan, diff
                                raise e
                        result = apply(self.ctx, plan)
                        out = _res(tool, data=result, message="done", citations=cites, idempotency_key=key)
                        self.ctx.conn.execute("INSERT INTO idempotency VALUES (?,?,?,?,?)",
                                              (key, tool, self.ctx.member_id, json.dumps(out), self.ctx.session_date))
            except ToolError as e:
                out = _res(tool, ok=False, error=e.code, message=e.message, retryable=isinstance(e, ToolUnavailable))
                if e.code == "CHANGED_SINCE_PREVIEW":
                    out.update(new_plan=e.new_plan, changed_fields=list(e.diff))
        self._log(tool=tool, phase="apply", args=args, ok=out["ok"], error=out.get("error"),
                  duplicate=out.get("duplicate", False), latency_ms=t.ms, citations=out.get("citations"),
                  idempotency_key=out.get("idempotency_key"))
        return out
