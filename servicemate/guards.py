"""Output guards (Task 2c business-rule checks + own improvement).

Own improvement: a *grounded-claim guard* that runs on every reply before it
is shown, targeting the company's complaint "the bot says a booking is done
when nothing was booked":

 1. Success-claim check - if the reply claims a change ("I have reserved",
    "cancelled", "renewed", "payment received" ...) there must be a SUCCESSFUL
    apply-phase tool result of that kind in this turn.
 2. Number grounding - every money amount (₹N) and "N days" in the reply must
    appear in the facts given to the model (tool results / rules valid on the
    session date). This catches the model quoting an OLD rule version
    (Challenge 5) or inventing a fee.
 3. Out-of-date rule check - amounts that equal a non-current version of a
    rule and are NOT in today's facts are flagged explicitly.

If a check fails, the LLM reply is replaced by the deterministic template
reply built from the same facts, and a `guard` event is logged.
"""
from __future__ import annotations

import re

CLAIMS = {
    "reserve_book": r"\b(i('ve| have)? (reserved|placed a hold|booked)|reservation (is )?(confirmed|done|placed|successful)|has been reserved)\b",
    "cancel_reservation": r"\b(i('ve| have)? cancel+ed|has been cancel+ed|cancellation (is )?(done|confirmed|successful))\b",
    "renew_loan": r"\b(i('ve| have)? renewed|has been renewed|renewal (is )?(done|confirmed|successful))\b",
    "pay_fine": r"\b(payment (is |has been )?(received|done|successful|made)|i('ve| have)? (paid|recorded your payment)|has been paid)\b",
}
MONEY = re.compile(r"(?:₹|rs\.?\s?|inr\s?)(\d+(?:\.\d+)?)", re.I)
DAYS = re.compile(r"\b(\d+)\s*(?:days?|din)\b", re.I)


def _nums(text: str) -> set[str]:
    out = set()
    for m in re.findall(r"\d+(?:\.\d+)?", text or ""):
        out.add(m)
        if "." in m:
            out.add(m.rstrip("0").rstrip("."))
        else:
            out.add(m + ".0")
    return out


def check_reply(reply: str, facts_text: str, succeeded_tools: set[str], old_rule_values: set[str] | None = None) -> list[str]:
    issues = []
    low = (reply or "").lower()
    for tool, pat in CLAIMS.items():
        if re.search(pat, low) and tool not in succeeded_tools:
            issues.append(f"unsupported success claim ({tool})")
    allowed = _nums(facts_text)
    for m in MONEY.findall(reply or ""):
        if m not in allowed and m.rstrip("0").rstrip(".") not in allowed:
            tag = " (matches an out-of-date rule version)" if old_rule_values and m in old_rule_values else ""
            issues.append(f"ungrounded amount ₹{m}{tag}")
    for m in DAYS.findall(reply or ""):
        if m not in allowed:
            issues.append(f"ungrounded '{m} days'")
    return issues
