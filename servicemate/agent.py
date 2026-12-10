"""Conversation manager - ServiceMate (Task 1b/1c/1d, 3, 4).

Per turn:  understand (NLU) -> route -> [plan -> act -> observe]* -> respond
           -> guard -> update state + memory -> save state -> log

Routing (orchestration patterns, Task 1c):
  * FIXED / NO LLM   : greeting, thanks, out-of-scope refusal, confirmations,
                       memory recall/forget, missing-detail questions
  * WORKFLOW         : single read tool then reply (fines, account, search,
                       availability, policy questions)
  * REACT AGENT      : reserve / cancel / renew / pay - need several dependent
                       tool calls and a confirmation before any change
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import responder
from .budget import BudgetManager, Section
from .config import DATA_DIR, Settings, get_settings
from .db import init_db, rows
from .guards import check_reply
from .llm import make_client
from .logger import JsonlLogger, Timer
from .memory import KEY_LABEL, LongTermMemory, make_stm, restore_stm
from .nlu import NLU, compute_missing, load_prompt, render
from .privacy import redact
from .react import INTENT_TOOLS, BaselineAgent, ReactAgent
from .repro import env_info
from .rules import RuleBook
from .state import ConversationState, StateStore
from .tokens import TOKENIZER_NAME, count_messages
from .tools import MUTATING, ToolContext, ToolExecutor, tool_schema_text

ROUTE = {
    "greeting": "fixed", "thanks": "fixed", "out_of_scope": "fixed", "memory": "fixed",
    "check_fines": "workflow", "my_account": "workflow", "policy_question": "workflow",
    "search_book": "workflow", "check_availability": "workflow",
    "reserve_book": "agent", "cancel_reservation": "agent", "renew_loan": "agent", "pay_fine": "agent",
}
WORKFLOW_TOOL = {"check_fines": "check_fines", "my_account": "get_my_account", "policy_question": "get_policy",
                 "search_book": "search_catalog", "check_availability": "check_availability"}
REFUSAL_EPISODES = {"FINES_BLOCK", "RES_LIMIT", "RENEWAL_LIMIT", "RESERVED_BY_OTHER", "MEMBER_SUSPENDED"}


@dataclass
class TurnResult:
    reply: str
    lifecycle: list = field(default_factory=list)   # [{stage, detail, tokens}]
    tokens: dict = field(default_factory=dict)
    nlu: dict | None = None
    budget: dict | None = None
    latency_ms: float = 0.0
    warnings: list = field(default_factory=list)     # operator-facing (shown in UI/CLI, not to the member)


class ServiceMate:
    def __init__(self, member_id: str, session_date: str, settings: Settings | None = None,
                 logger: JsonlLogger | None = None, run_tag: str = "interactive", fresh_session: bool = False,
                 case_id: str | None = None):
        self.s = settings or get_settings()
        self.logger = logger or JsonlLogger(self.s.log_path, run_tag=run_tag)
        self.conn = init_db(self.s.db_path)
        self.rules = RuleBook(Path(self.s.db_path).parent / "rules.json")
        self.llm = make_client(self.s, self.logger)
        self.catalog = rows(self.conn.execute("SELECT book_id, title, author, genre FROM books"))
        self.nlu = NLU(self.llm, self.s, self.catalog, self.logger)
        self.ctx = ToolContext(self.conn, self.rules, member_id, session_date, self.logger,
                               faults=self.s.faults(), rng=random.Random(self.s.random_seed))
        self.ex = ToolExecutor(self.ctx)
        self.agent = (BaselineAgent if self.s.agent_mode == "baseline" else ReactAgent)(self.llm, self.ex, self.s, self.logger)
        self.ltm = LongTermMemory(str(Path(self.s.db_path).parent / "memory.db"), self.logger, self.s.state_dir)
        self.store = StateStore(self.s.state_dir)
        self.budget = BudgetManager(self.s.context_budget, self.s.reply_reserve, self.s.budget_strategy)
        self.sys_template = load_prompt(f"system_prompt_{self.s.system_prompt_version}.txt")
        self.respond_template = load_prompt("respond_prompt.txt")
        self.summ_template = load_prompt("summarize_prompt.txt")
        self._respond_tokens = 0
        self.llm.mock_handlers["respond"] = lambda meta: meta["fallback"]
        self.llm.mock_handlers["summarize"] = lambda meta: meta["fallback"]

        prev = self.store.load(member_id)
        self.resumed = False
        if prev and prev.session_date == session_date and not fresh_session:
            self.st = prev                                   # same-day restart -> continue exactly
            self.resumed = True
        else:
            self.st = ConversationState(member_id=member_id, session_date=session_date)
            if prev and (prev.pending_action or (prev.active_task and prev.active_task.get("status") in ("collecting_slots", "awaiting_confirmation", "running"))):
                # new session on a new date: offer to resume, but the change must be re-checked under today's rules
                self.st.active_task = {**(prev.active_task or {}), "status": "interrupted",
                                       "pending": prev.pending_action, "from_date": prev.session_date}
        self.stm = restore_stm(self.st.stm, self._summarize) if self.st.stm else make_stm(self.s.stm_strategy, self.s.stm_window_turns, self._summarize)
        self.st.memory_cache = {f["key"]: f["value"] for f in self.ltm.all_for(member_id)["facts"]}
        # every log event is redacted against this member's stored / pending / just-stated memory values
        self._turn_terms: list[str] = []
        self.logger.redact_terms = lambda: (list(self.st.memory_cache.values()) + self._turn_terms +
                                            ([self.st.pending_memory.get("value")] if self.st.pending_memory else []))
        # reliability: check the model endpoint once, so a broken key / model id is visible at once
        if self.s.llm_health_check:
            self.llm.health_check()
        self.logger.set_context(session_id=self.st.session_id, member_id=member_id, session_date=session_date,
                                case_id=case_id)
        self.logger.log("session_start", resumed=self.resumed, settings=self.s.public_dict(), tokenizer=TOKENIZER_NAME,
                        rules_snapshot=[r.citation for r in self.rules.snapshot(session_date)],
                        llm_status=self.llm.status, env=env_info())      # versions + git commit (OI-10)
        self._save()

    # ================================================================ helpers
    @property
    def member_id(self):
        return self.st.member_id

    @property
    def session_date(self):
        return self.st.session_date

    def state_view(self) -> dict:
        """The parts of the conversation state that drive the dialogue (Task 4a / OI-09).
        Only the KEY of a pending memory is shown, never its value."""
        st, at, pa = self.st, self.st.active_task or {}, self.st.pending_action or {}
        return {"slots": dict(st.slots),
                "task_intent": at.get("intent"), "task_status": at.get("status"),
                "task_missing": at.get("missing") if at.get("status") == "collecting_slots" else None,
                "pending_action": pa.get("tool"),
                "pending_memory": (st.pending_memory or {}).get("key"),
                "queued_intents": [q.get("intent") for q in st.queued_intents]}

    def _save(self):
        self.st.stm = self.stm.to_dict()
        self.store.save(self.st)

    def _summarize(self, prev: str, turns: list[dict]) -> str:
        from .memory import extractive_summary
        fallback = extractive_summary(prev, turns)
        if self.s.provider == "mock":
            return fallback
        txt = "\n".join(f"{t['role']}: {t['content']}" for t in turns)
        r = self.llm.chat([{"role": "user", "content": render(self.summ_template, summary=prev or "(none)", turns=txt)}],
                          purpose="stm_summarize", temperature=0.0,
                          max_tokens=self.s.max_tokens_summarize or self.s.max_tokens_respond, meta={"kind": "summarize", "fallback": fallback})
        return r.text.strip() if r.ok and r.text.strip() else fallback

    def _call_read(self, tool: str, args: dict) -> dict:
        return self.agent.call_with_retry(tool, args) if hasattr(self.agent, "call_with_retry") else self.ex.call(tool, args)

    def build_prompt(self, intent: str | None, user_text: str, instructions: str = "", tools_lines=None,
                     scratch_lines=None, facts_text: str | None = None) -> dict:
        """Assemble ALL parts of a prompt under the token budget (Task 4e).

        Returns the fitted texts (system, history, tools, scratchpad, facts) and the
        budget report object. The caller builds the messages from these parts,
        then records the measured size with `log_budget()`."""
        topic = {"reserve_book": "reservations", "cancel_reservation": "reservations", "renew_loan": "loans",
                 "check_fines": "fines", "pay_fine": "fines"}.get(intent or "")
        snap = self.rules.snapshot(self.session_date)
        snap.sort(key=lambda r: 0 if topic and self.rules.topic_of(r.rule_id) == topic else 1)  # relevant rules first
        rule_lines = [f"- {r.rule_id}={r.value:g} {r.unit} [{r.version}, from {r.valid_from}] {r.description}" for r in snap]
        upcoming = [f"- from {u['from']}: {u['rule_id']} {u['old']:g} -> {u['new']:g} {u['unit']}" for u in self.rules.upcoming(self.session_date, 30)]
        mems = self.ltm.retrieve(self.member_id, user_text, intent, self.session_date, self.s.ltm_top_k, self.s.ltm_ranking)
        mem_lines = [m["text"] for m in mems]
        hist = [f"{m['role']}: {m['content']}" for m in self.stm.messages()]
        task = json.dumps({k: v for k, v in {"active_task": self.st.active_task and {k: self.st.active_task.get(k) for k in ("intent", "slots", "status")},
                                               "pending_action": self.st.pending_action and self.st.pending_action.get("description"),
                                               "known": self.st.slots}.items() if v})
        core = self.sys_template.split("RULES VALID TODAY")[0] if "RULES VALID TODAY" in self.sys_template else self.sys_template
        core = render(core, session_date=self.session_date)
        sections = [Section("system_core", [core]),
                    Section("instructions", [instructions] if instructions else []),
                    Section("rules_today", rule_lines + (["UPCOMING:"] + upcoming if upcoming else [])),
                    Section("task_state", [task]),
                    Section("tools", list(tools_lines or [])),
                    Section("facts", [facts_text] if facts_text else []),
                    Section("scratchpad", list(scratch_lines or [])),
                    Section("ltm", mem_lines),
                    Section("stm_summary", [self.stm.summary] if getattr(self.stm, "summary", "") else []),
                    Section("stm_history", hist),
                    Section("user_message", [user_text])]
        if self.s.system_prompt_version == "v1":
            sections[2].items = []          # v1 has no rule injection (that is what v2 fixed)
        fitted, rep = self.budget.fit(sections)
        f = {s.name: s.text for s in fitted}
        if self.s.system_prompt_version == "v1":
            system = f["system_core"]
        else:
            system = (f["system_core"] + "RULES VALID TODAY\n" + f["rules_today"] +
                      "\n\nWHAT WE KNOW ABOUT THE MEMBER (only use if relevant)\n" + (f["ltm"] or "(nothing stored)") +
                      "\n\nTASK STATE\n" + f["task_state"])
        history = ((f"(earlier: {f['stm_summary']})\n" if f["stm_summary"] else "") + f["stm_history"]).strip()
        return {"system": system, "history": history, "tools": f["tools"], "scratchpad": f["scratchpad"],
                "facts": f["facts"], "report": rep}

    def log_budget(self, intent: str | None, purpose: str, rep, messages: list[dict] | None):
        """Log the budget split together with the size of the messages really sent."""
        if messages is not None:
            rep.measured = count_messages(messages)
        self.logger.log("budget", intent=intent, purpose=purpose, **rep.as_dict())
        return rep.as_dict()

    def build_system_prompt(self, intent: str | None, user_text: str) -> tuple[str, str, dict]:
        """Compatibility helper (UI, eval/compare_budget.py): system prompt + history only."""
        b = self.build_prompt(intent, user_text)
        msgs = [{"role": "system", "content": b["system"]}] + ([{"role": "system", "content": b["history"]}] if b["history"] else []) \
            + [{"role": "user", "content": user_text}]
        return b["system"], b["history"], self.log_budget(intent, "system_prompt", b["report"], msgs)

    def react_prompt_builder(self, intent: str, user_text: str):
        """Callback for the ReAct loop: fits instructions + tools + scratchpad + context into
        the budget at EVERY step, and returns the messages to send."""
        def build(instructions: str, tools_lines: list[str], scratch_lines: list[str]) -> list[dict]:
            b = self.build_prompt(intent, user_text, instructions=instructions, tools_lines=tools_lines,
                                  scratch_lines=scratch_lines)
            user = instructions.replace("{tools}", b["tools"]).replace("{scratchpad}", b["scratchpad"] or "(none yet)")
            msgs = [{"role": "system", "content": b["system"]}]
            if b["history"]:
                msgs.append({"role": "system", "content": "Recent conversation:\n" + b["history"]})
            msgs.append({"role": "user", "content": user})
            self.log_budget(intent, "react_step", b["report"], msgs)
            return msgs
        return build

    def _compose(self, intent: str, user_text: str, facts: dict, template_text: str, succeeded: set[str],
                 use_llm: bool) -> str:
        """LLM-written reply grounded on facts, checked by the guard; template fallback."""
        if not use_llm:
            return template_text
        instructions = render(self.respond_template, text=user_text, facts="{facts}")
        b = self.build_prompt(intent, user_text, instructions=instructions.replace("{facts}", ""),
                              facts_text=json.dumps(facts, default=str))
        facts_json = b["facts"]
        msgs = [{"role": "system", "content": b["system"]}]
        if b["history"]:
            msgs.append({"role": "system", "content": "Recent conversation:\n" + b["history"]})
        msgs.append({"role": "user", "content": instructions.replace("{facts}", facts_json)})
        self.log_budget(intent, "respond", b["report"], msgs)
        r = self.llm.chat(msgs, purpose=f"respond_{intent}", temperature=self.s.temp_respond,
                          max_tokens=self.s.max_tokens_respond, meta={"kind": "respond", "fallback": template_text})
        self._respond_tokens += r.total_tokens
        if not r.ok or not r.text.strip():
            self.logger.log("guard", intent=intent, result="llm_failed_template_used", error=r.error)
            return template_text
        old_vals = {str(v["value"]) for rid, rr in self.rules.rules.items() for v in rr["versions"]}
        issues = check_reply(r.text, json.dumps(facts, default=str) + " " + template_text + " " + self.session_date,
                             succeeded, old_vals)
        if not self.s.use_guard:
            # ablation mode (Task 6 "show its effect"): still CHECK and log, but do not replace
            self.logger.log("guard", intent=intent, result="disabled_would_replace" if issues else "disabled_pass",
                            issues=issues)
            return r.text.strip()
        self.logger.log("guard", intent=intent, result="pass" if not issues else "replaced", issues=issues)
        return r.text.strip() if not issues else template_text

    # ================================================================ opening
    def opening(self) -> str:
        at = self.st.active_task
        if self.resumed and self.st.pending_action:
            return ("Welcome back - we were in the middle of something. " +
                    responder.confirm_question(self.st.pending_action["description"]))
        if at and at.get("status") == "interrupted":
            p = at.get("pending")
            what = p["description"] if p else f"{at.get('intent', '').replace('_', ' ')} {json.dumps(at.get('slots', {}))}"
            at["offered"] = True
            self._save()
            return (f"Welcome back! Last time (on {at.get('from_date')}) you were about to {what}. "
                    "That was not completed. Would you like me to continue with it? (yes / no)")
        name = self.st.memory_cache.get("preferred_branch")
        g = responder.greeting(upcoming=self.rules.upcoming(self.session_date, 30))
        return g

    # ================================================================ main turn
    def handle(self, text: str) -> TurnResult:
        t0 = time.perf_counter()
        st = self.st
        st.turn += 1
        call_mark = len(self.llm.calls)
        state_before = self.state_view()
        life: list[dict] = []
        known = dict(st.slots)
        if st.active_task and st.active_task.get("status") == "collecting_slots":
            known.update({k: v for k, v in st.active_task["slots"].items() if v})
            known["_awaiting"] = {"intent": st.active_task["intent"], "missing": st.active_task.get("missing")}
        errors_before = self.llm.error_count
        frame = self.nlu.understand(text, known_slots=known)
        self._turn_terms = [m.get("value") for m in frame["memory"] if m.get("value")]
        mem_terms = list(st.memory_cache.values()) + self._turn_terms
        self.logger.log("turn_start", turn=st.turn, user_text=redact(text, mem_terms))
        life.append({"stage": "understand", "detail": {"intents": [(i["intent"], i["slots"], i.get("missing")) for i in frame["intents"]],
                                                        "memory": frame["memory"], "confirmation": frame["confirmation"],
                                                        "source": frame.get("nlu_source")},
                     "tokens": self._tokens_since(call_mark)})
        self._respond_tokens = 0
        replies: list[str] = []
        intents = [i for i in frame["intents"] if i["intent"] not in ("memory",)]

        # ---- A. resume offer from an earlier session -------------------------------------------
        at = st.active_task
        if at and at.get("status") == "interrupted" and at.get("offered"):
            if frame["confirmation"] == "yes":
                replies.append(self._resume_interrupted(life))
                intents = []
            else:
                st.note("resume_declined")
                st.active_task = None
                if frame["confirmation"] == "no":
                    replies.append("Okay, I've dropped that earlier request. Nothing was changed.")
        # ---- B. pending confirmation of a change ----------------------------------------------
        elif st.pending_action:
            if frame["confirmation"] == "yes":
                replies.append(self._apply_pending(life))
                intents = intents or self._pop_queue()
            elif frame["confirmation"] == "no":
                replies.append(f"Okay, I haven't made that change ({st.pending_action['tool'].replace('_', ' ')}). Nothing was changed.")
                st.note("change_declined", tool=st.pending_action["tool"])
                st.pending_action = None
                st.active_task = None
                intents = intents or self._pop_queue()
            elif intents and intents[0]["intent"] != "_slot_answer":
                replies.append("I've left the earlier change unconfirmed - nothing was changed.")
                st.pending_action = None
                st.queued_intents = []
            else:
                replies.append(responder.confirm_question(st.pending_action["description"]))
                intents = []
        # ---- C. pending memory consent ---------------------------------------------------------
        elif st.pending_memory:
            pm = st.pending_memory
            if frame["confirmation"] == "yes":
                res = self.ltm.remember(self.member_id, pm["key"], pm["value"], self.session_date, st.session_id, consent=True)
                st.memory_cache[pm["key"]] = pm["value"]
                replies.append(responder.memory_saved(pm["key"], pm["value"], res["action"], res.get("old")))
                life.append({"stage": "act", "detail": f"memory.remember({pm['key']}) after consent", "tokens": 0})
            elif frame["confirmation"] == "no":
                replies.append("No problem - I won't save that.")
                self.logger.log("memory_op", op="consent_declined", key=pm["key"])
            st.pending_memory = None
            intents = intents or self._pop_queue()
        elif frame["confirmation"] and not intents and not frame["memory"]:
            replies.append("Okay! What would you like to do next?" if frame["confirmation"] == "yes" else "Alright. Anything else?")

        # ---- D. answer to a missing-detail question ----------------------------------------------
        if intents and intents[0]["intent"] == "_slot_answer":
            if st.active_task and st.active_task.get("status") == "collecting_slots":
                merged = {**st.active_task["slots"], **intents[0]["slots"]}
                intents = [{"intent": st.active_task["intent"], "slots": merged}] + intents[1:]
            else:
                intents = intents[1:]
                if not replies:
                    replies.append("Could you tell me what you would like to do with that?")
        elif intents and st.active_task and st.active_task.get("status") == "collecting_slots":
            # the member may answer with a title only ("The Silent Library") -> parsed as check_availability,
            # or the LLM may repeat the awaited intent with just the new slot
            it0 = intents[0]
            if it0["intent"] == st.active_task["intent"]:
                intents = [{"intent": it0["intent"], "slots": {**st.active_task["slots"], **it0["slots"]}}] + intents[1:]
                it0 = intents[0]
            if it0["intent"] in ("check_availability", "search_book") and st.active_task["intent"] in ("reserve_book", "cancel_reservation", "renew_loan"):
                merged = {**st.active_task["slots"], **{k: v for k, v in it0["slots"].items() if k in ("book_id", "title", "branch")}}
                intents = [{"intent": st.active_task["intent"], "slots": merged}] + intents[1:]

        # ---- E. memory operations -----------------------------------------------------------------
        for m in frame["memory"]:
            replies.append(self._memory_op(m, life))

        # ---- F. intents (multi-ask handled in order) ---------------------------------------------
        for idx, it in enumerate(intents):
            if st.pending_action or st.pending_memory:
                st.queued_intents.extend(intents[idx:])
                replies.append("(I'll come back to your other request after this.)")
                break
            replies.append(self._run_intent(it, text, life))

        reply = "\n\n".join(r for r in replies if r) or "Sorry, I didn't understand that. I can help with books, reservations, renewals and fines."
        self.stm.add("user", text)
        self.stm.add("assistant", reply)
        self._save()
        lat = round((time.perf_counter() - t0) * 1000, 1)
        tok = self._tokens_since(call_mark, detail=True)
        life.append({"stage": "respond", "detail": reply[:300], "tokens": self._respond_tokens})
        llm_errors = self.llm.error_count - errors_before
        warnings = []
        if llm_errors:
            last = next((c["error"] for c in reversed(self.llm.calls) if not c["ok"]), None)
            warnings.append(f"{llm_errors} model call(s) failed this turn ({last}); the rule-based fallback "
                            "or a template was used instead. Results from this turn are NOT model results.")
        # turn-by-turn record of how the state changed (OI-09); values are redacted by the logger
        state_after = self.state_view()
        changed = {k: {"before": state_before[k], "after": state_after[k]} for k in state_after
                   if state_before[k] != state_after[k]}
        self.logger.log("state_change", turn=st.turn, changed=changed, state=state_after)
        self.logger.log("turn_end", turn=st.turn, reply=redact(reply, mem_terms + list(st.memory_cache.values())),
                        nlu_source=frame.get("nlu_source"), intents=[i["intent"] for i in frame["intents"]],
                        llm_calls=tok["calls"], prompt_tokens=tok["prompt"], completion_tokens=tok["completion"],
                        llm_errors=llm_errors, latency_ms=lat, pending_action=bool(st.pending_action),
                        stm_tokens=self.stm.tokens())
        self._turn_terms = []
        return TurnResult(reply=reply, lifecycle=life, tokens=tok, nlu=frame, latency_ms=lat, warnings=warnings)

    def _tokens_since(self, mark: int, detail: bool = False):
        calls = self.llm.calls[mark:]
        p = sum(c["prompt_tokens"] for c in calls)
        c = sum(c["completion_tokens"] for c in calls)
        if detail:
            return {"calls": len(calls), "prompt": p, "completion": c, "total": p + c}
        return p + c

    def _pop_queue(self) -> list:
        q, self.st.queued_intents = self.st.queued_intents, []
        return q

    # ================================================================ memory
    def _memory_op(self, m: dict, life: list) -> str:
        st = self.st
        if m["op"] == "recall":
            life.append({"stage": "act", "detail": "memory.all_for (truthful recall from store)", "tokens": 0})
            return responder.memory_recall(self.ltm.all_for(self.member_id))
        if m["op"] == "forget":
            if not m.get("key"):
                return "Which detail should I forget? (preferred branch, favourite genre, favourite author, contact preference - or 'everything')"
            values = [st.memory_cache.get(m["key"])] if m["key"] != "*" else list(st.memory_cache.values())
            rep = self.ltm.forget(self.member_id, m["key"])
            rep["all"] = m["key"] == "*"
            # scrub the current session too: memory cache, short-term buffer
            if m["key"] == "*":
                st.memory_cache = {}
            else:
                st.memory_cache.pop(m["key"], None)
            from .memory import turn_mentions_fact
            keys = [m["key"]] if m["key"] != "*" else list(KEY_LABEL)
            vals = [v for v in values if v]
            marked = set()
            for k in keys:
                marked.update(st.fact_turns.pop(k, []))
            for i, t in enumerate(self.stm.turns):
                if i in marked or turn_mentions_fact(t["content"], vals, keys):
                    t["content"] = "[removed at member's request]"
            if getattr(self.stm, "summary", ""):
                for v in vals:
                    self.stm.summary = self.stm.summary.replace(v, "[forgotten]")
            life.append({"stage": "act", "detail": f"memory.forget({m['key']}) -> {rep}", "tokens": 0})
            # remove the value from the saved state file of THIS session too (we save right after)
            return responder.memory_forgotten(rep)
        if m["op"] == "remember":
            if not m.get("key") or not m.get("value"):
                return "What would you like me to remember?"
            cur = st.memory_cache.get(m["key"])
            if cur and str(cur).lower() == str(m["value"]).lower():
                return f"I already have your {KEY_LABEL.get(m['key'], m['key'])} as {cur}."
            st.pending_memory = {"key": m["key"], "value": m["value"]}
            # this turn (user message + our reply) is where the fact was stated: remember the
            # positions so a later "forget" removes them whatever wording was used
            n = len(self.stm.turns)
            st.fact_turns.setdefault(m["key"], [])
            st.fact_turns[m["key"]] = sorted(set(st.fact_turns[m["key"]]) | {n, n + 1, n + 2, n + 3})
            life.append({"stage": "plan", "detail": "ask consent before saving a preference", "tokens": 0})
            return responder.ask_memory_consent(m["key"], m["value"]) + (f" (currently: {cur})" if cur else "")
        return ""

    # ================================================================ intents
    def _run_intent(self, it: dict, text: str, life: list) -> str:
        st, name, slots = self.st, it["intent"], dict(it["slots"])
        route = ROUTE.get(name, "fixed")
        self.logger.log("route", intent=name, pattern=route)
        if name == "greeting":
            return responder.greeting(upcoming=self.rules.upcoming(self.session_date, 30))
        if name == "thanks":
            return responder.thanks()
        if name == "out_of_scope":
            self.logger.log("refusal", reason="out_of_scope")
            return responder.refuse_out_of_scope()

        # carry-over of details from earlier turns (customer should not repeat themselves)
        notes = []
        if name in ("reserve_book", "check_availability") and not (slots.get("book_id") or slots.get("title")):
            if st.recent_slot("book_id"):
                slots["book_id"], slots["title"] = st.slots["book_id"], st.slots.get("title")
        if name == "cancel_reservation" and not (slots.get("res_id") or slots.get("title")) and st.recent_slot("res_id"):
            slots["res_id"] = st.slots["res_id"]
        if name == "cancel_reservation" and not slots.get("res_id") and slots.get("title"):
            # the reservation id comes from the database, never from the model (a real run invented "R789")
            rid = self._reservation_id_by_title(slots["title"])
            if rid:
                slots["res_id"] = rid
                self.logger.log("precheck", intent=name, result="res_id_from_db", res_id=rid)
        if name == "renew_loan" and not (slots.get("loan_id") or slots.get("title")) and st.recent_slot("loan_id"):
            slots["loan_id"] = st.slots["loan_id"]
        if name == "reserve_book" and not slots.get("branch"):
            pref = st.memory_cache.get("preferred_branch")
            if pref:
                slots["branch"] = pref
                notes.append(f"(Using your saved preferred branch: {pref}.)")
            elif st.recent_slot("branch"):
                slots["branch"] = st.slots["branch"]
        missing = compute_missing(name, slots)
        if missing:
            st.active_task = {"intent": name, "slots": slots, "status": "collecting_slots", "missing": missing}
            st.note("collecting_slots", intent=name, missing=missing)
            life.append({"stage": "plan", "detail": f"missing {missing} -> ask member", "tokens": 0})
            return responder.ask_missing(missing[0], name)
        st.remember_slots({k: v for k, v in slots.items() if k in ("book_id", "title", "branch", "res_id", "loan_id")})
        st.active_task = {"intent": name, "slots": slots, "status": "running"}
        st.note("task_running", intent=name)
        self._save()

        if route == "workflow" and not (name in ("check_availability",) and not slots.get("book_id")):
            tool = WORKFLOW_TOOL[name]
            args = {"query": slots.get("query") or slots.get("title")} if tool == "search_catalog" else \
                   {"book_id": slots["book_id"]} if tool == "check_availability" else \
                   ({"topic": slots["topic"]} if tool == "get_policy" and slots.get("topic") else {})
            res = self._call_read(tool, args)
            life.append({"stage": "act", "detail": f"{tool}({args})", "tokens": 0})
            life.append({"stage": "observe", "detail": {"ok": res["ok"], "error": res.get("error"), "citations": res.get("citations")}, "tokens": 0})
            if res["ok"] and res.get("data"):
                st.last_tool_results = [{"tool": tool, "citations": res.get("citations")}]
                if tool == "search_catalog" and len(res["data"]["results"]) == 1:
                    st.remember_slots({"book_id": res["data"]["results"][0]["book_id"], "title": res["data"]["results"][0]["title"]})
            template = responder.read_result(name, res, self.session_date, question=text)
            st.active_task = None
            use_llm = (name == "policy_question") or not self.s.use_fast_path
            reply = self._compose(name, text, {"tool_result": res, "session_date": self.session_date}, template, set(), use_llm)
            if name == "policy_question" and res["ok"]:
                reply = self._keep_upcoming_changes(reply, template, res.get("data") or {})
            return " ".join(notes + [reply])

        if name == "reserve_book":
            dup = self._existing_reservation(slots)
            if dup:
                st.active_task = None
                self.logger.log("precheck", intent=name, result="already_reserved", res_id=dup["res_id"])
                life.append({"stage": "plan", "detail": f"precheck: already reserved ({dup['res_id']}) -> no new reservation", "tokens": 0})
                return " ".join(notes + [responder.already_reserved(dup)])

        # ---- ReAct agent ----
        out = self.agent.run(name, slots, self.session_date, prompt_builder=self.react_prompt_builder(name, text))
        for s_ in out.steps:
            life.append({"stage": "plan", "detail": s_["thought"], "tokens": s_.get("tokens", 0)})
            life.append({"stage": "act", "detail": f"{s_['action']}({s_['input']})", "tokens": 0})
            life.append({"stage": "observe", "detail": {"ok": s_["obs"].get("ok"), "error": s_["obs"].get("error"),
                                                         "message": (s_["obs"].get("message") or "")[:120]}, "tokens": 0})
        if out.final_tokens:
            life.append({"stage": "plan", "detail": "final answer decided by the model", "tokens": out.final_tokens})
        self.logger.log("agent_outcome", intent=name, status=out.status, stop_reason=out.stop_reason, steps=len(out.steps),
                        mode=self.s.agent_mode)
        if out.status == "needs_confirmation":
            st.pending_action = {**out.pending, "used_pref": bool(notes)}
            st.active_task = {"intent": name, "slots": slots, "status": "awaiting_confirmation"}
            st.note("awaiting_confirmation", tool=out.pending["tool"])
            return " ".join(notes + [out.text])
        # answered or failed: record refusals by business rule as episodes (important past events)
        lr = out.last_result or {}
        if not lr.get("ok") and lr.get("error") in REFUSAL_EPISODES:
            self.ltm.add_episode(self.member_id, self.session_date, st.session_id,
                                 f"{name.replace('_', ' ')} refused: {lr.get('message')}", ["refusal", name], 0.6)
        st.active_task = None
        facts = {"steps": [{"action": s_["action"], "observation": s_["obs"]} for s_ in out.steps], "draft": out.text}
        return " ".join(notes + [self._compose(name, text, facts, out.text, set(), use_llm=False if self.s.provider == "mock" else True)])

    def _existing_reservation(self, slots: dict) -> dict | None:
        """An active reservation of the same book by this member (business rule: one per book).
        Checked before planning, so a repeated request is answered honestly as a duplicate
        instead of depending on the model to try the tool and read its error."""
        book_id = slots.get("book_id")
        if not book_id and slots.get("title"):
            hits = [b for b in self.catalog if b["title"].strip().lower() == str(slots["title"]).strip().lower()]
            book_id = hits[0]["book_id"] if len(hits) == 1 else None
        if not book_id:
            return None
        r = self.conn.execute(
            "SELECT r.res_id, r.branch, r.status, r.pickup_deadline, b.title FROM reservations r JOIN books b USING(book_id) "
            "WHERE r.member_id=? AND r.book_id=? AND r.status IN ('queued','ready') ORDER BY r.created_date DESC LIMIT 1",
            (self.member_id, book_id)).fetchone()
        return dict(r) if r else None

    def _reservation_id_by_title(self, title: str) -> str | None:
        """The member's one active reservation whose book title matches; None if none or ambiguous."""
        t = str(title).strip().lower()
        if not t:
            return None
        rs = self.conn.execute(
            "SELECT r.res_id, b.title FROM reservations r JOIN books b USING(book_id) "
            "WHERE r.member_id=? AND r.status IN ('queued','ready')", (self.member_id,)).fetchall()
        exact = [r["res_id"] for r in rs if r["title"].strip().lower() == t]
        part = [r["res_id"] for r in rs if t in r["title"].strip().lower()]
        hits = exact or part
        return hits[0] if len(hits) == 1 else None

    @staticmethod
    def _keep_upcoming_changes(reply: str, template: str, data: dict) -> str:
        """Changing rules: a rule answer must also say when the rule changes. If the model's reply
        leaves out an upcoming change that the grounded template states, that sentence is added."""
        import re
        dates = {u.get("from") for u in data.get("upcoming_changes") or [] if u.get("from")}
        missing = [d for d in sorted(dates) if d not in reply]
        if not missing:
            return reply
        parts = re.split(r"(?<=[.])\s+|\n", template)
        add = [p.strip() for p in parts if any(d in p for d in missing) and p.strip()]
        if not add:
            return reply
        return reply.rstrip() + "\n" + " ".join(add)

    # ================================================================ changes
    def _apply_pending(self, life: list) -> str:
        st = self.st
        p = st.pending_action
        if p.get("preview_date") != self.session_date:
            # rules may have changed since the preview -> re-check under today's rules and ask again
            res = self.ex.call(p["tool"], p["args"])
            if not res["ok"]:
                st.pending_action = None
                return responder.tool_failed(p["tool"], res["message"])
            st.pending_action = {**p, "description": res["message"], "preview_date": self.session_date,
                                 "idempotency_key": res["idempotency_key"], "plan": res["data"],
                                 "citations": res.get("citations", [])}
            return ("The rules may have changed since you asked (today is " + self.session_date + "). " +
                    responder.confirm_question(res["message"]))
        res = self.ex.execute_change(p["tool"], p["args"], confirmed=True, idem_key=p.get("idempotency_key"),
                                     expected=p.get("plan"))
        attempt = 0
        while not res["ok"] and res.get("retryable") and attempt < 2:
            attempt += 1
            time.sleep(0.2 * attempt)
            self.logger.log("tool_retry", tool=p["tool"], attempt=attempt, phase="apply")
            res = self.ex.execute_change(p["tool"], p["args"], confirmed=True, idem_key=p.get("idempotency_key"),
                                         expected=p.get("plan"))
        if not res["ok"] and res.get("error") == "CHANGED_SINCE_PREVIEW":
            # e.g. another member took the last copy between preview and "yes": nothing was applied;
            # show the new details and ask again (new request -> new idempotency key)
            fresh = self.ex.call(p["tool"], p["args"])
            life.append({"stage": "observe", "detail": {"ok": False, "error": "CHANGED_SINCE_PREVIEW",
                                                         "changed": res.get("changed_fields")}, "tokens": 0})
            if not fresh["ok"]:
                st.pending_action = None
                st.active_task = None
                return responder.tool_failed(p["tool"], fresh["message"])
            st.pending_action = {**p, "description": fresh["message"], "idempotency_key": fresh["idempotency_key"],
                                 "plan": fresh["data"], "citations": fresh.get("citations", [])}
            st.note("changed_since_preview", tool=p["tool"], fields=res.get("changed_fields"))
            return ("Something changed since you confirmed, so I have NOT made the change yet. " +
                    responder.confirm_question(fresh["message"]))
        life.append({"stage": "act", "detail": f"APPLY {p['tool']}({p['args']}) after confirmation", "tokens": 0})
        life.append({"stage": "observe", "detail": {"ok": res["ok"], "error": res.get("error"), "duplicate": res.get("duplicate", False)}, "tokens": 0})
        if res["ok"]:
            st.pending_action = None
            st.active_task = None
            st.note("change_applied", tool=p["tool"], duplicate=res.get("duplicate", False))
            self._save()
            if not res.get("duplicate"):
                d = res["data"]
                tool = p["tool"]
                if tool == "reserve_book":
                    ep = f"Reserved '{d.get('title')}' at {d.get('branch')} ({d.get('res_id')}, {d.get('status')})"
                elif tool == "cancel_reservation":
                    ep = f"Cancelled reservation {d.get('res_id')} for '{d.get('title')}'" + (
                        f", fee ₹{d['fee']:g} ({d.get('fee_rule')})" if d.get("fee") else ", no fee")
                elif tool == "renew_loan":
                    ep = f"Renewed '{d.get('title')}' ({d.get('loan_id')}) to {d.get('new_due')}"
                else:
                    ep = f"Paid ₹{float(d.get('amount', 0)):g} towards fines"
                tags = [p["tool"]] + (["fact:preferred_branch"] if p.get("used_pref") else [])
                if tool == "reserve_book":
                    st.remember_slots({"res_id": d.get("res_id"), "book_id": d.get("book_id"), "title": d.get("title")})
                self.ltm.add_episode(self.member_id, self.session_date, st.session_id, ep, tags,
                                     0.8 if p["tool"] == "cancel_reservation" and d.get("fee") else 0.7)
            return responder.action_done(p["tool"], res["data"], duplicate=res.get("duplicate", False))
        if res.get("retryable"):
            # keep the pending change so the member (or a restart) can retry; nothing was changed
            st.note("apply_failed_retryable", tool=p["tool"])
            return (f"Sorry - the {p['tool'].replace('_', ' ')} service is not responding, so I could NOT complete it. "
                    "Nothing was changed. Say 'yes' to try again, or 'no' to drop it.")
        st.pending_action = None
        st.active_task = None
        if res.get("error") in REFUSAL_EPISODES:
            self.ltm.add_episode(self.member_id, self.session_date, st.session_id, f"{p['tool']} refused: {res['message']}", ["refusal"], 0.6)
        return responder.tool_failed(p["tool"], res["message"])

    def _resume_interrupted(self, life: list) -> str:
        at = self.st.active_task
        p = at.get("pending")
        self.st.active_task = None
        if p:
            self.st.pending_action = {**p, "preview_date": "re-check"}   # force re-validation under today's rules
            return self._apply_pending(life)
        it = {"intent": at["intent"], "slots": at.get("slots", {})}
        return self._run_intent(it, "(resume)", life)

    def close(self):
        """End the session: save state and CLOSE the database connections.
        (On Windows an open SQLite file cannot be deleted, so the next test case,
        a reset or a re-run would fail if connections were left open.)"""
        if getattr(self, "_closed", False):
            return
        self.logger.log("session_end", turns=self.st.turn)
        self._save()
        for c in (self.conn, getattr(self.ltm, "conn", None)):
            try:
                if c is not None:
                    c.close()
            except Exception:
                pass
        self._closed = True
