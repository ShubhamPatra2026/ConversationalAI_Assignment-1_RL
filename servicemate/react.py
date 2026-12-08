"""Own ReAct loop (Task 3b) + plan-and-execute baseline (Task 3c).

ReAct: think -> act (tool) -> observe -> repeat.
Stopping rules (checked in code, not left to the model):
  S1 model returns final_answer
  S2 a data-changing tool was PREVIEWED successfully -> stop and ask the
     member to confirm (the change itself is applied by agent.py only after "yes")
  S3 max_steps reached
  S4 3 consecutive tool errors
  S5 the model repeats an identical call that already failed -> the call is
     NOT executed; the loop injects an observation telling it to change plan.
     A second repeat stops the loop.
  S6 two unparsable model outputs in a row
Transient tool failures (SERVICE_UNAVAILABLE) are retried twice with a short
back-off before being reported to the model as an observation.

With the offline mock provider the "thinking" is done by `scripted_policy`,
a deterministic policy that sees the same observations a real model sees.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from . import responder
from .llm import LLMClient, extract_json
from .nlu import load_prompt, render
from .tools import MUTATING, TOOL_SPECS, ToolExecutor, tool_schema_text

INTENT_TOOLS = {
    "reserve_book": ["search_catalog", "check_availability", "reserve_book", "get_my_account"],
    "cancel_reservation": ["get_my_account", "cancel_reservation"],
    "renew_loan": ["get_my_account", "renew_loan", "check_fines"],
    "pay_fine": ["check_fines", "pay_fine"],
    "search_book": ["search_catalog", "check_availability"],
    "check_availability": ["search_catalog", "check_availability"],
    "check_fines": ["check_fines"],
    "my_account": ["get_my_account"],
    "policy_question": ["get_policy"],
}

GOALS = {
    "reserve_book": "Reserve the book the member wants at the branch they want.",
    "cancel_reservation": "Cancel the member's reservation they refer to (tell them any fee).",
    "renew_loan": "Renew the loan the member refers to.",
    "pay_fine": "Take the member's fine payment.",
    "search_book": "Find books matching the member's request.",
    "check_availability": "Tell the member where the book is available.",
    "check_fines": "Tell the member their outstanding fines.",
    "my_account": "Show the member their loans and reservations.",
    "policy_question": "Answer the member's question about library rules valid today.",
}

ADVICE = {
    "FINES_BLOCK": " You can pay fines here (e.g. 'pay all my fines') and then reserve.",
    "RES_LIMIT": " You could cancel one of your current reservations first.",
    "RENEWAL_LIMIT": " Please return the book to the desk; it can't be renewed again.",
    "RESERVED_BY_OTHER": " Please return it by the due date so the next member can borrow it.",
    "SERVICE_UNAVAILABLE": " Please try again in a few minutes, or ask at the help desk.",
}


@dataclass
class ReactOutcome:
    status: str                        # needs_confirmation | answer | failed
    text: str
    pending: dict | None = None
    steps: list = field(default_factory=list)
    last_result: dict | None = None
    stop_reason: str = ""
    final_tokens: int = 0          # tokens of the LLM step that produced the final answer


def _compact_obs(res: dict) -> dict:
    """Observation passed back to the model: small, no personal data."""
    d = res.get("data")
    if isinstance(d, dict) and "results" in d:
        d = {"results": [{k: b[k] for k in ("book_id", "title", "author", "available_at")} for b in d["results"]], "count": d["count"]}
    return {"ok": res["ok"], "error": res.get("error"), "message": res.get("message"), "data": d}


# ============================================================ scripted policy (mock brain)
def scripted_policy(meta: dict) -> str:
    intent, slots, obs = meta["intent"], dict(meta["slots"]), meta["observations"]
    sd = meta.get("session_date", "")

    def oks(a):
        return [o for o in obs if o["action"] == a and o["obs"]["ok"]]

    def fails(a):
        return [o for o in obs if o["action"] == a and not o["obs"]["ok"]]

    def act(thought, action, **inp):
        return json.dumps({"thought": thought, "action": action, "action_input": inp})

    def final(thought, text):
        return json.dumps({"thought": thought, "final_answer": text})

    last = obs[-1] if obs else None
    if last and last["action"] in MUTATING and not last["obs"]["ok"]:
        e = last["obs"]
        if e["error"] == "NOT_OWNER" and slots.get("title") and not oks("get_my_account"):
            slots.pop("res_id", None)
            slots.pop("loan_id", None)
            return act("That id is not on this account; look the record up by title instead.", "get_my_account")
        return final("The change is not allowed / failed; explain honestly.",
                     f"I couldn't do that: {e['message']}" + ADVICE.get(e["error"], ""))

    # ------------------------------------------------ read-only intents
    simple = {"check_fines": "check_fines", "my_account": "get_my_account", "policy_question": "get_policy"}
    if intent in simple:
        tool = simple[intent]
        if not obs:
            args = {"topic": slots["topic"]} if tool == "get_policy" and slots.get("topic") else {}
            return act(f"Need {tool} to answer.", tool, **args)
        return final("I have the data.", responder.read_result(intent, obs[-1]["obs_full"], sd))

    # ------------------------------------------------ resolve book id
    book_id = slots.get("book_id")
    if intent in ("reserve_book", "check_availability", "search_book") and not book_id:
        s = oks("search_catalog")
        if not s:
            if len(fails("search_catalog")) >= 1 and fails("search_catalog")[-1]["obs"].get("error") == "SERVICE_UNAVAILABLE":
                return final("Catalogue search is down and I have no book id; tell the member honestly.",
                             "Sorry - the catalogue search is not responding right now, so I can't look the book up. "
                             "If you know the book id (e.g. B003) I can still try with that.")
            return act("Find the book id from the title.", "search_catalog", query=slots.get("title") or slots.get("query") or "")
        res = s[-1]["obs"]["data"]["results"]
        if intent == "search_book":
            return final("Show results.", responder.read_result("search_book", s[-1]["obs_full"], sd))
        if not res:
            return final("No match.", f"I couldn't find a book matching '{slots.get('title') or slots.get('query')}'. Could you check the title?")
        if len(res) > 1:
            opts = "; ".join(f"{b['title']} [{b['book_id']}]" for b in res[:5])
            return final("Ambiguous - ask which one.", f"I found several books: {opts}. Which one do you mean?")
        book_id = res[0]["book_id"]
    if intent == "search_book":
        return final("Done.", "Here is what I found.")

    if intent == "check_availability":
        if not oks("check_availability"):
            if fails("check_availability"):
                s = oks("search_catalog")
                if s:
                    return final("Availability service failed; use availability from search result.",
                                 responder.read_result("search_book", s[-1]["obs_full"], sd))
                return act("check_availability failed - adapt: search_catalog also returns availability.",
                           "search_catalog", query=slots.get("title") or book_id)
            return act("Check copies per branch.", "check_availability", book_id=book_id)
        return final("Answer.", responder.read_result("check_availability", oks("check_availability")[-1]["obs_full"], sd))

    if intent == "reserve_book":
        if not oks("check_availability") and not fails("check_availability"):
            return act("Check whether a copy is free before reserving.", "check_availability", book_id=book_id)
        if fails("check_availability") and not any(o["action"] == "reserve_book" for o in obs):
            return act("Availability check failed - adapt: reserve_book preview validates availability itself.",
                       "reserve_book", book_id=book_id, branch=slots.get("branch"))
        return act("Preview the reservation so the member can confirm.", "reserve_book", book_id=book_id, branch=slots.get("branch"))

    if intent in ("cancel_reservation", "renew_loan"):
        id_key, tool = ("res_id", "cancel_reservation") if intent == "cancel_reservation" else ("loan_id", "renew_loan")
        if slots.get(id_key):
            return act("Preview the change.", tool, **{id_key: slots[id_key]})
        acc = oks("get_my_account")
        if not acc:
            if fails("get_my_account"):
                return final("Account lookup failed.", "Sorry - I can't open your account records right now, so I can't find that item. "
                             f"If you know the {'reservation' if id_key == 'res_id' else 'loan'} id I can try with it. Nothing was changed.")
            return act("Find the record id from the account.", "get_my_account")
        d = acc[-1]["obs"]["data"]
        recs = [r for r in d["reservations"] if r["status"] in ("queued", "ready")] if id_key == "res_id" else d["loans"]
        if slots.get("book_id") or slots.get("title"):
            recs = [r for r in recs if r["book_id"] == slots.get("book_id") or (slots.get("title") or "").lower() in r["title"].lower()]
        if not recs:
            what = "active reservation" if id_key == "res_id" else "current loan"
            return final("Nothing matches.", f"I couldn't find {'an' if what[0] in 'aeiou' else 'a'} {what}" + (f" for '{slots.get('title')}'" if slots.get("title") else "") + " on your account.")
        if len(recs) > 1:
            opts = "; ".join(f"{r['title']} ({r[id_key]})" for r in recs)
            return final("Several match - ask.", f"You have several: {opts}. Which one?")
        return act("Preview the change for the matching record.", tool, **{id_key: recs[0][id_key]})

    if intent == "pay_fine":
        amt = slots.get("amount")
        if amt == "all":
            f = oks("check_fines")
            if not f:
                if fails("check_fines"):
                    return final("Can't read fines.", "Sorry - I can't read your fine balance right now, so I can't take a full payment. Nothing was charged.")
                return act("Need the outstanding amount.", "check_fines")
            out = f[-1]["obs"]["data"]["outstanding"]
            if out <= 0:
                return final("Nothing due.", "You have no outstanding fines - nothing to pay.")
            amt = out
        return act("Preview the payment.", "pay_fine", amount=amt)

    return final("Unsupported.", "Sorry, I can't help with that here.")


# ============================================================ ReAct loop
class ReactAgent:
    def __init__(self, llm: LLMClient, executor: ToolExecutor, settings, logger=None):
        self.llm, self.ex, self.s, self.logger = llm, executor, settings, logger
        self.template = load_prompt("react_prompt.txt")
        llm.mock_handlers["react"] = scripted_policy

    def call_with_retry(self, tool: str, args: dict) -> dict:
        res = self.ex.call(tool, args)
        attempt = 0
        while not res["ok"] and res.get("retryable") and attempt < 2:
            attempt += 1
            time.sleep(0.2 * attempt)                     # short back-off
            if self.logger:
                self.logger.log("tool_retry", tool=tool, attempt=attempt)
            res = self.ex.call(tool, args)
        return res

    def run(self, intent: str, slots: dict, session_date: str, system_prompt: str = "",
            history_text: str = "", prompt_builder=None) -> ReactOutcome:
        """prompt_builder(instructions, tools_lines, scratch_lines) -> messages.
        When given (normal use from agent.py), every step's FULL prompt - including the
        tool definitions and the scratchpad - is fitted into the token budget (Task 4e)."""
        steps: list[dict] = []
        failed_calls: set[str] = set()
        consecutive_err, bad_outputs, repeats = 0, 0, 0
        tools = INTENT_TOOLS.get(intent, list(TOOL_SPECS))
        tools_text = tool_schema_text(tools)
        for step in range(1, self.s.react_max_steps + 1):
            scratch_lines = [
                f"Step {s['step']}: thought={s['thought']} | action={s['action']}({json.dumps(s['input'])}) | observation={json.dumps(s['obs'])[:400]}"
                for s in steps]
            if prompt_builder is not None:
                instructions = render(self.template, session_date=session_date, goal=GOALS.get(intent, intent),
                                      slots=json.dumps(slots), max_steps=self.s.react_max_steps)
                msgs = prompt_builder(instructions, tools_text.splitlines(), scratch_lines)
            else:
                prompt = render(self.template, session_date=session_date, goal=GOALS.get(intent, intent),
                                slots=json.dumps(slots), tools=tools_text, max_steps=self.s.react_max_steps,
                                scratchpad="\n".join(scratch_lines) or "(none yet)")
                msgs = [{"role": "system", "content": system_prompt}] if system_prompt else []
                if history_text:
                    msgs.append({"role": "system", "content": "Recent conversation:\n" + history_text})
                msgs.append({"role": "user", "content": prompt})
            meta = {"kind": "react", "intent": intent, "slots": slots, "observations": steps, "session_date": session_date}
            r = self.llm.chat(msgs, purpose="react_step", temperature=self.s.temp_react,
                              max_tokens=self.s.max_tokens_react, json_mode=True, meta=meta)
            try:
                out = extract_json(r.text)
                if isinstance(out, list) and len(out) == 1 and isinstance(out[0], dict):
                    # repair: one step wrapped in a JSON list (seen with Gemma 4) - Task 2c recovery
                    out = out[0]
                    if self.logger:
                        self.logger.log("react_repair", repair="unwrapped_single_item_list")
                assert isinstance(out, dict)
                bad_outputs = 0
            except Exception:
                bad_outputs += 1
                if bad_outputs >= 2:
                    if not r.ok:   # the model endpoint itself failed - say so, do not blame the member's wording
                        return ReactOutcome("failed", "Sorry - my planning service is not responding right now, so I could not "
                                            "complete this request. Nothing on your account was changed. Please try again shortly.",
                                            steps=steps, stop_reason="S6_llm_unavailable")
                    return ReactOutcome("failed", "Sorry, I ran into a problem planning that request. Nothing was changed - could you rephrase?",
                                        steps=steps, stop_reason="S6_bad_output")
                continue
            if "final_answer" in out:
                return ReactOutcome("answer", str(out["final_answer"]), steps=steps,
                                    last_result=steps[-1]["obs_full"] if steps else None, stop_reason="S1_final_answer",
                                    final_tokens=r.total_tokens)
            action = out.get("action")
            args = out.get("action_input") or {}
            if action not in tools and action not in TOOL_SPECS:
                obs_full = {"ok": False, "error": "UNKNOWN_TOOL", "message": f"No tool {action}. Use one of {tools}."}
            else:
                sig = json.dumps([action, args], sort_keys=True)
                if sig in failed_calls:
                    repeats += 1
                    obs_full = {"ok": False, "error": "REPEATED_CALL",
                                "message": "This exact call already failed. Do not repeat it - change the plan or answer."}
                    if repeats >= 2:
                        steps.append({"step": step, "thought": out.get("thought", ""), "action": action, "input": args,
                                      "obs": obs_full, "obs_full": obs_full})
                        return ReactOutcome("failed", "Sorry - I couldn't complete that request. Nothing on your account was changed.",
                                            steps=steps, stop_reason="S5_repeated_call")
                else:
                    obs_full = self.call_with_retry(action, args)
                    if not obs_full["ok"]:
                        failed_calls.add(sig)
            obs = _compact_obs(obs_full) if "tool" in obs_full else obs_full
            steps.append({"step": step, "thought": out.get("thought", ""), "action": action, "input": args,
                          "obs": obs, "obs_full": obs_full, "tokens": r.total_tokens})
            if self.logger:
                self.logger.log("react_step", step=step, intent=intent, action=action, ok=obs_full["ok"],
                                error=obs_full.get("error"), thought=out.get("thought", "")[:200])
            if obs_full["ok"] and action in MUTATING and obs_full.get("needs_confirmation"):
                pending = {"tool": action, "args": obs_full["args"], "description": obs_full["message"],
                           "idempotency_key": obs_full["idempotency_key"], "preview_date": session_date, "plan": obs_full["data"],
                           "citations": obs_full.get("citations", [])}
                return ReactOutcome("needs_confirmation", responder.confirm_question(obs_full["message"]),
                                    pending=pending, steps=steps, last_result=obs_full, stop_reason="S2_preview_change")
            consecutive_err = 0 if obs_full["ok"] else consecutive_err + 1
            if consecutive_err >= 3:
                return ReactOutcome("failed", responder.tool_failed(action, obs_full.get("message", "")) ,
                                    steps=steps, last_result=obs_full, stop_reason="S4_three_errors")
        return ReactOutcome("failed", "Sorry - I couldn't finish that within my step limit. Nothing was changed; could you give me more detail?",
                            steps=steps, stop_reason="S3_max_steps")


# ============================================================ baseline: plan-and-execute (no observation)
def scripted_plan(meta: dict) -> str:
    intent, s = meta["intent"], meta["slots"]
    plan = []
    if intent == "reserve_book":
        if not s.get("book_id"):
            plan.append({"action": "search_catalog", "action_input": {"query": s.get("title") or s.get("query") or ""}})
        plan += [{"action": "check_availability", "action_input": {"book_id": s.get("book_id") or "$book_id"}},
                 {"action": "reserve_book", "action_input": {"book_id": s.get("book_id") or "$book_id", "branch": s.get("branch")}}]
    elif intent == "cancel_reservation":
        if not s.get("res_id"):
            plan.append({"action": "get_my_account", "action_input": {}})
        plan.append({"action": "cancel_reservation", "action_input": {"res_id": s.get("res_id") or "$res_id"}})
    elif intent == "renew_loan":
        if not s.get("loan_id"):
            plan.append({"action": "get_my_account", "action_input": {}})
        plan.append({"action": "renew_loan", "action_input": {"loan_id": s.get("loan_id") or "$loan_id"}})
    elif intent == "pay_fine":
        if s.get("amount") == "all":
            plan.append({"action": "check_fines", "action_input": {}})
        plan.append({"action": "pay_fine", "action_input": {"amount": "$outstanding" if s.get("amount") == "all" else s.get("amount")}})
    else:
        tool = {"check_fines": "check_fines", "my_account": "get_my_account", "policy_question": "get_policy",
                "search_book": "search_catalog", "check_availability": "check_availability"}.get(intent, "get_policy")
        plan.append({"action": tool, "action_input": {"query": s.get("title") or s.get("query")} if tool == "search_catalog" else
                     ({"book_id": s.get("book_id")} if tool == "check_availability" else {})})
    return json.dumps({"plan": plan})


class BaselineAgent:
    """One LLM call writes the whole plan; code executes it blindly, filling
    placeholders naively from the first matching value; stops at the first
    error (no re-planning)."""

    def __init__(self, llm: LLMClient, executor: ToolExecutor, settings, logger=None):
        self.llm, self.ex, self.s, self.logger = llm, executor, settings, logger
        self.template = load_prompt("baseline_plan_prompt.txt")
        llm.mock_handlers["baseline_plan"] = scripted_plan

    def run(self, intent: str, slots: dict, session_date: str, system_prompt: str = "", history_text: str = "",
            prompt_builder=None) -> ReactOutcome:
        tools = INTENT_TOOLS.get(intent, list(TOOL_SPECS))
        prompt = render(self.template, tools=tool_schema_text(tools), goal=GOALS.get(intent, intent), slots=json.dumps(slots))
        r = self.llm.chat([{"role": "user", "content": prompt}], purpose="baseline_plan", temperature=self.s.temp_react,
                          max_tokens=self.s.max_tokens_react, json_mode=True,
                          meta={"kind": "baseline_plan", "intent": intent, "slots": slots})
        try:
            parsed = extract_json(r.text)
            if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict) and "plan" in parsed[0]:
                parsed = parsed[0]                       # same single-item-list repair as the ReAct loop
                if self.logger:
                    self.logger.log("react_repair", repair="unwrapped_single_item_list", purpose="baseline_plan")
            plan = parsed["plan"]
        except Exception:
            return ReactOutcome("failed", "Sorry, I couldn't plan that. Nothing was changed.", stop_reason="bad_plan")
        vars_: dict = {}
        steps = []
        for i, p in enumerate(plan[: self.s.react_max_steps], 1):
            args = {k: (vars_.get(v[1:]) if isinstance(v, str) and v.startswith("$") else v) for k, v in (p.get("action_input") or {}).items()}
            res = self.ex.call(p.get("action"), args)
            steps.append({"step": i, "thought": "(planned)", "action": p.get("action"), "input": args,
                          "obs": _compact_obs(res) if "tool" in res else res, "obs_full": res})
            if not res["ok"]:
                return ReactOutcome("failed", responder.tool_failed(p.get("action"), res.get("message", "")),
                                    steps=steps, last_result=res, stop_reason="baseline_error")
            d = res.get("data") or {}
            # naive variable binding: first value found
            if isinstance(d, dict):
                if d.get("results"):
                    vars_.setdefault("book_id", d["results"][0]["book_id"])
                if d.get("reservations"):
                    act = [x for x in d["reservations"] if x["status"] in ("queued", "ready")]
                    if act:
                        vars_.setdefault("res_id", act[0]["res_id"])
                if d.get("loans"):
                    vars_.setdefault("loan_id", d["loans"][0]["loan_id"])
                if "outstanding" in d:
                    vars_.setdefault("outstanding", d["outstanding"])
            if res.get("needs_confirmation"):
                pending = {"tool": p["action"], "args": res["args"], "description": res["message"],
                           "idempotency_key": res["idempotency_key"], "preview_date": session_date, "plan": res["data"],
                           "citations": res.get("citations", [])}
                return ReactOutcome("needs_confirmation", responder.confirm_question(res["message"]), pending=pending,
                                    steps=steps, last_result=res, stop_reason="preview_change")
        last = steps[-1]["obs_full"] if steps else None
        text = responder.read_result(intent, last, session_date) if last else "Done."
        return ReactOutcome("answer", text, steps=steps, last_result=last, stop_reason="plan_complete")
