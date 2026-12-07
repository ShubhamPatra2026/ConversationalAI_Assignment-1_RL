"""Context budget manager (Task 4e).

Default budget: 3,000 tokens per LLM call, of which `reply_reserve` (300) is
kept for the answer -> 2,700 for the prompt. Rationale: the small/fast models
we target (Llama-3.1-8B on Groq, 3B models on Ollama/VDI) degrade with long
prompts, cost scales linearly with input tokens, and our measured full prompt
is ~1.2-2.0k tokens, so 3k gives head-room without paying for unused context.

Sections and priority (0 = never cut, higher = cut first). EVERY part of the
prompt actually sent is a section, so the report adds up to the real prompt:

  section            prio  soft cap   cut strategy
  system_core          0     -        never cut (role, hard rules)
  instructions         0     -        never cut (ReAct / reply-writing instructions)
  user_message         0    250       truncated only if > cap
  rules_today          1    350       relevant topic first, then the rest
  task_state           1    200       compact JSON
  tools                1    450       only the tools of the current intent
  facts                1    600       tool results for the reply (truncated)
  scratchpad           2    600       ReAct steps so far - drop OLDEST steps first
  ltm                  3    250       drop lowest-ranked memories one by one
  stm_summary          4    150       truncate
  stm_history          5     -        drop OLDEST turns first

`overhead` (default 60) is kept free for message wrappers and headings that are
added around the sections, so the measured prompt also fits (checked and logged
as `measured_prompt_tokens` for every LLM call that uses the budget).

'priority' strategy (ours) cuts from the highest priority number upwards.
'fifo' strategy (alternative) builds the prompt in fixed order and drops the
oldest content (from the top, after the never-cut parts) until it fits - simple,
but it can cut today's rules or the tool list before chit-chat. Every call logs a
`budget` event with tokens per section and how much was cut (never the text).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .tokens import count_tokens, truncate_to_tokens

PRIORITY = {"system_core": 0, "instructions": 0, "user_message": 0, "rules_today": 1, "task_state": 1,
            "tools": 1, "facts": 1, "scratchpad": 2, "ltm": 3, "stm_summary": 4, "stm_history": 5}
SOFT_CAP = {"user_message": 250, "rules_today": 350, "task_state": 200, "tools": 450, "facts": 600,
            "scratchpad": 600, "ltm": 250, "stm_summary": 150}
OLDEST_FIRST = {"stm_history", "scratchpad"}     # sections cut from the front


@dataclass
class Section:
    name: str
    items: list[str]                 # list so we can drop item by item (memories, turns, rules)
    joiner: str = "\n"

    @property
    def text(self) -> str:
        return self.joiner.join(self.items)

    @property
    def tokens(self) -> int:
        return count_tokens(self.text) if self.items else 0


# Sections whose text is conversation or personal memory: the cut report records only
# HOW MUCH was cut, never the text, so the (unedited) log never holds personal details.
PRIVATE_SECTIONS = {"stm_history", "stm_summary", "ltm", "user_message", "scratchpad", "facts"}


def _cut_item(name: str, text: str, why: str) -> dict:
    from .tokens import count_tokens
    item = f"<{count_tokens(text)} tokens>" if name in PRIVATE_SECTIONS else text[:60]
    return {"section": name, "item": item, "why": why}


@dataclass
class BudgetReport:
    budget: int
    reply_reserve: int
    strategy: str
    per_section: dict = field(default_factory=dict)
    cut: list = field(default_factory=list)
    total: int = 0
    overhead: int = 0
    measured: int | None = None          # tokens of the messages actually sent (set by the caller)

    def as_dict(self):
        d = {"budget": self.budget, "reply_reserve": self.reply_reserve, "strategy": self.strategy,
             "per_section": self.per_section, "cut": self.cut, "prompt_tokens": self.total,
             "overhead_reserved": self.overhead,
             "fits": self.total + self.overhead + self.reply_reserve <= self.budget}
        if self.measured is not None:
            d["measured_prompt_tokens"] = self.measured
            d["measured_fits"] = self.measured + self.reply_reserve <= self.budget
        return d


class BudgetManager:
    def __init__(self, budget: int = 3000, reply_reserve: int = 300, strategy: str = "priority", overhead: int = 60):
        self.budget, self.reserve, self.strategy, self.overhead = budget, reply_reserve, strategy, overhead

    @property
    def limit(self) -> int:
        return self.budget - self.reserve - self.overhead

    def fit(self, sections: list[Section]) -> tuple[list[Section], BudgetReport]:
        rep = BudgetReport(self.budget, self.reserve, self.strategy, overhead=self.overhead)
        secs = {s.name: Section(s.name, list(s.items), s.joiner) for s in sections}
        # 1) soft caps
        for name, s in secs.items():
            cap = SOFT_CAP.get(name)
            if cap and s.tokens > cap:
                if name in ("ltm", "stm_history", "scratchpad") and len(s.items) > 1:
                    while len(s.items) > 1 and s.tokens > cap:
                        rep.cut.append(_cut_item(name, s.items.pop(0 if name in OLDEST_FIRST else -1), "soft cap"))
                    if s.tokens > cap:
                        s.items = [truncate_to_tokens(s.text, cap)]
                else:
                    s.items = [truncate_to_tokens(s.text, cap)]
                    rep.cut.append({"section": name, "item": "(truncated)", "why": "soft cap"})

        def total():
            return sum(s.tokens for s in secs.values()) + 4 * len(secs)

        # 2) hard budget
        if self.strategy == "priority":
            order = sorted(secs, key=lambda n: -PRIORITY.get(n, 3))
            for name in order:
                if PRIORITY.get(name, 3) == 0:
                    continue
                s = secs[name]
                while s.items and total() > self.limit:
                    # history/scratchpad: oldest first; ltm: lowest ranked (last) first; others: last item first
                    idx = 0 if name in OLDEST_FIRST else -1
                    rep.cut.append(_cut_item(name, s.items.pop(idx), "over budget"))
                if total() <= self.limit:
                    break
        else:  # fifo: drop from the top (after system core) in fixed order
            order = [n for n in secs if PRIORITY.get(n, 3) != 0]
            for name in order:
                s = secs[name]
                while s.items and total() > self.limit:
                    rep.cut.append(_cut_item(name, s.items.pop(0), "over budget (fifo)"))
                if total() <= self.limit:
                    break
        rep.per_section = {n: s.tokens for n, s in secs.items()}
        rep.total = total()
        return [secs[s.name] for s in sections], rep
