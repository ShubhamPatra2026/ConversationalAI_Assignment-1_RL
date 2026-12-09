"""Deterministic reply templates.

Used (a) for turns that need no LLM at all (confirmations, refusals,
missing-detail questions, memory recall) and (b) as the safe fallback when
an LLM-written reply fails the grounded-claim guard. Templates only use
facts from tool results, so they can never claim something that did not
happen.
"""
from __future__ import annotations

from .memory import KEY_LABEL
from .nlu import SLOT_QUESTION


def money(x) -> str:
    x = float(x)
    return f"₹{x:g}"


def fmt_val(v, unit: str) -> str:
    if unit == "INR":
        return money(v)
    if unit == "INR/day":
        return money(v) + " per day"
    if unit == "count":
        return f"{float(v):g}"
    return f"{float(v):g} {unit}"


POLICY_FOCUS = [
    (r"cancel", "RESERVATION_CANCEL_FEE"),
    (r"renew", "MAX_RENEWALS"),
    (r"how many (books|reserv|holds)|reservation limit|max\w* reserv|kitne reserv", "MAX_ACTIVE_RESERVATIONS"),
    (r"loan period|how long can i (keep|borrow)|kitne din|borrow for", "LOAN_PERIOD_DAYS"),
    (r"pick ?up|collect|held for|hold period", "HOLD_PICKUP_DAYS"),
    (r"maximum fine|fine cap|cap", "FINE_CAP_PER_ITEM"),
    (r"block|can't reserve because|threshold", "FINE_BLOCK_THRESHOLD"),
    (r"fine (per|a) day|per day|daily fine|late fee|overdue (fee|fine|charge)|fine rate", "FINE_PER_DAY"),
]


def policy_answer(question: str, d: dict) -> str | None:
    """Focused answer for a question about one specific rule."""
    import re as _re
    q = (question or "").lower()
    rid = next((r for pat, r in POLICY_FOCUS if _re.search(pat, q)), None)
    if not rid:
        return None
    rule = next((r for r in d["rules"] if r["rule_id"] == rid), None)
    if not rule:
        return None
    out = (f"As of {d['session_date']}, the {rule['description'][0].lower() + rule['description'][1:]} is "
           f"{fmt_val(rule['value'], rule['unit'])} (rule {rule['version']}, valid from {rule['valid_from']}).")
    for u in d["upcoming_changes"]:
        if u["rule_id"] == rid:
            out += f" Note: from {u['from']} this changes to {fmt_val(u['new'], u['unit'])}."
    return out


def refuse_out_of_scope() -> str:
    return ("Sorry, I can only help with City Library services - searching books, reservations, renewals, "
            "fines and library rules. Is there something library-related I can do for you?")


def greeting(name_hint: str | None = None, upcoming: list | None = None) -> str:
    s = "Hello! I'm ServiceMate, City Library's assistant. I can search books, reserve or cancel holds, renew loans, and check or pay fines."
    if upcoming:
        u = upcoming[0]
        unit = "" if u["unit"] == "count" else " " + u["unit"]
        s += f" Heads-up: from {u['from']} the rule '{u['description'].lower()}' changes from {u['old']:g}{unit} to {u['new']:g}{unit}."
        if len(upcoming) > 1:
            s += f" ({len(upcoming) - 1} more rule change(s) coming - ask me about the rules.)"
    return s


def thanks() -> str:
    return "You're welcome! Anything else I can help with?"


def ask_missing(missing: str, intent: str) -> str:
    return SLOT_QUESTION.get(missing, f"Could you tell me the {missing.replace('|', ' or ')}?")


def already_reserved(r: dict) -> str:
    where = f" at {r['branch']} branch" if r.get("branch") else ""
    state = "ready for pickup" + (f" until {r['pickup_deadline']}" if r.get("pickup_deadline") else "") \
        if r.get("status") == "ready" else "in the queue"
    return (f"You already have a reservation for '{r['title']}'{where} ({r['res_id']}, {state}), "
            "so I did not make a second one. Nothing on your account was changed.")


def tool_failed(tool: str, message: str, changed: bool = False) -> str:
    base = f"Sorry - I couldn't complete that: {message}"
    if not changed:
        base += " Nothing on your account was changed."
    return base


def confirm_question(desc: str) -> str:
    return f"Just to confirm: I will {desc}. Shall I go ahead? (yes / no)"


def action_done(tool: str, data: dict, duplicate: bool = False) -> str:
    if duplicate:
        # Never re-state an old result as if it had just happened (Task 3d): say plainly
        # that nothing new was done and label the earlier result as earlier.
        return ("That request was already completed earlier, so I did not do it again - nothing new was changed. "
                f"(Earlier result: {action_done(tool, data)})")
    if tool == "reserve_book":
        if data["status"] == "ready":
            return (f"Done - '{data['title']}' is reserved at {data['branch']} branch (reservation {data['res_id']}). "
                    f"Please collect it by {data['pickup_deadline']}.")
        return f"Done - you are in the queue for '{data['title']}' at {data['branch']} branch (reservation {data['res_id']}). We'll tell you when a copy is ready."
    if tool == "cancel_reservation":
        fee = f" A cancellation fee of {money(data['fee'])} was added to your account ({data['fee_rule']})." if data["fee"] else " No fee was charged."
        return f"Done - reservation {data['res_id']} for '{data['title']}' is cancelled.{fee}"
    if tool == "renew_loan":
        extra = f" The overdue fine so far ({money(data['fine_frozen'])}) stays on your account." if data.get("fine_frozen") else ""
        return f"Done - '{data['title']}' is renewed. New due date: {data['new_due']}.{extra}"
    if tool == "pay_fine":
        return f"Payment of {money(data['amount'])} recorded. Remaining fines: {money(data['outstanding_after'])}."
    return "Done."


def read_result(intent: str, res: dict, session_date: str, question: str = "") -> str:
    if not res.get("ok"):
        return tool_failed(res.get("tool", intent), res.get("message", "the service failed"))
    d = res["data"]
    if intent == "search_book":
        if not d["results"]:
            return "I couldn't find any book matching that. Try another title, author or genre."
        lines = []
        for b in d["results"]:
            av = ", ".join(f"{k} ({v})" for k, v in b["available_at"].items()) or "no copy free right now"
            lines.append(f"• {b['title']} by {b['author']} [{b['book_id']}] - available: {av}")
        return "Here is what I found:\n" + "\n".join(lines)
    if intent == "check_availability":
        parts = []
        for br, c in d["branches"].items():
            parts.append(f"{br}: {c['available']} available" + (f", {c['on_loan']} on loan" if c["on_loan"] else ""))
        q = f" {d['queue_length']} member(s) are waiting." if d["queue_length"] else ""
        return f"'{d['title']}' [{d['book_id']}] - " + "; ".join(parts) + "." + q
    if intent == "my_account":
        L = [f"• {x['title']} (loan {x['loan_id']}) due {x['due_date']}" + (f" - {x['overdue_days']} days overdue" if x["overdue_days"] else "")
             + f", renewals left: {x['renewals_left']}" for x in d["loans"]]
        R = [f"• {x['title']} (reservation {x['res_id']}) at {x['branch']}: {x['status']}" +
             (f", pick up by {x['pickup_deadline']}" if x["status"] == "ready" else "")
             for x in d["reservations"] if x["status"] in ("queued", "ready")]
        out = "Your loans:\n" + ("\n".join(L) if L else "• none")
        out += "\nActive reservations:\n" + ("\n".join(R) if R else "• none")
        out += f"\nOutstanding fines: {money(d['outstanding_fines'])}."
        return out
    if intent == "check_fines":
        if d["outstanding"] <= 0 and not d["overdue_items"]:
            return "You have no outstanding fines."
        lines = []
        for it in d["overdue_items"]:
            parts = [f"{b['days']} day(s) × {money(b['rate'])} (rule {v}, from {b['valid_from']})" for v, b in it["breakdown"].items()]
            cap = f", capped at {money(it['cap'])}" if it["capped"] else ""
            lines.append(f"• {it['title']} (loan {it['loan_id']}): {' + '.join(parts)} = {money(it['amount'])}{cap}")
        for c in d["charges"]:
            lines.append(f"• {c['reason']} on {c['date']}: {money(c['amount'])}")
        if d["paid"]:
            lines.append(f"• payments received: -{money(d['paid'])}")
        return f"Your outstanding fines as of {session_date}: {money(d['outstanding'])}.\n" + "\n".join(lines)
    if intent == "policy_question":
        focused = policy_answer(question, d)
        if focused:
            return focused
        lines = [f"• {r['description']}: {fmt_val(r['value'], r['unit'])} (rule {r['version']}, valid from {r['valid_from']})" for r in d["rules"]]
        up = [f"• from {u['from']}: {u['description'].lower()} changes {fmt_val(u['old'], u['unit'])} → {fmt_val(u['new'], u['unit'])}" for u in d["upcoming_changes"]]
        out = f"Rules valid on {d['session_date']}:\n" + "\n".join(lines)
        if up:
            out += "\nComing soon:\n" + "\n".join(up)
        return out
    return str(d)


def memory_recall(mem: dict) -> str:
    if not mem["facts"] and not mem["episodes"]:
        return "I don't have anything stored about you apart from your library account records (loans, reservations, fines)."
    out = []
    if mem["facts"]:
        out.append("Preferences you asked me to remember:\n" + "\n".join(
            f"• {KEY_LABEL.get(f['key'], f['key'])}: {f['value']} (saved {f['updated_date']})" for f in mem["facts"]))
    if mem["episodes"]:
        out.append("Past service events:\n" + "\n".join(f"• {e['date']}: {e['text']}" for e in mem["episodes"][:8]))
    out.append("You can ask me to forget any of these.")
    return "\n".join(out)


def ask_memory_consent(key: str, value: str) -> str:
    return f"Would you like me to remember that your {KEY_LABEL.get(key, key)} is {value} for future visits? (yes / no)"


def memory_saved(key: str, value: str, action: str, old: str | None) -> str:
    if action == "updated":
        return f"Updated: your {KEY_LABEL.get(key, key)} is now {value} (replacing {old})."
    if action == "unchanged":
        return f"I already have your {KEY_LABEL.get(key, key)} as {value}."
    return f"Saved: your {KEY_LABEL.get(key, key)} is {value}."


def memory_forgotten(report: dict) -> str:
    if not report["facts_deleted"] and not report["episodes_scrubbed"]:
        return "I didn't have that stored, so there was nothing to forget."
    what = "everything I stored about you" if report.get("all") else ", ".join(KEY_LABEL.get(k, k) for k in report["keys"])
    return f"Done - I have forgotten {what}. It is removed from my memory store and saved conversation state."
