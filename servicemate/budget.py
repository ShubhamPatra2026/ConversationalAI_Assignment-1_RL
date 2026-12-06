"""Context budget manager (Task 4e).

Default budget: 3,000 tokens per LLM call, of which `reply_reserve` (300) is
kept for the answer -> 2,700 for the prompt. Rationale: the small/fast models
we target (Llama-3.1-8B on Groq, 3B models on Ollama/VDI) degrade with long
prompts, cost scales linearly with input tokens, and our measured full prompt
is ~1.2-2.0k tokens, so 3k gives head-room without paying for unused context.

Sections and priority (0 = never cut, higher = cut first):

  section            prio  soft cap   cut strategy
  system_core          0     -        never cut (role, hard rules)
  user_message         0    250       truncated only if > cap
  rules_today          1    350       keep only rules of the current topic first
  task_state           1    200       compact JSON
  tools                2    450       only tools relevant to the intent
  ltm                  3    250       drop lowest-ranked memories one by one
  stm_summary          4    150       truncate
  stm_history          5     -        drop OLDEST turns first

'priority' strategy (ours) cuts from the highest priority number upwards.
'fifo' strategy (alternative) builds the prompt in fixed order and drops the
oldest content (from the top, after the system core) until it fits - simple,
but it can cut today's rules before chit-chat. Every turn logs a `budget`
event with tokens per section and what was cut.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .tokens import count_tokens, truncate_to_tokens

PRIORITY = {"system_core": 0, "user_message": 0, "rules_today": 1, "task_state": 1, "tools": 2,
            "ltm": 3, "stm_summary": 4, "stm_history": 5}
SOFT_CAP = {"user_message": 250, "rules_today": 350, "task_state": 200, "tools": 450, "ltm": 250, "stm_summary": 150}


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


@dataclass
class BudgetReport:
    budget: int
    reply_reserve: int
    strategy: str
    per_section: dict = field(default_factory=dict)
    cut: list = field(default_factory=list)
    total: int = 0

    def as_dict(self):
        return {"budget": self.budget, "reply_reserve": self.reply_reserve, "strategy": self.strategy,
                "per_section": self.per_section, "cut": self.cut, "prompt_tokens": self.total,
                "fits": self.total + self.reply_reserve <= self.budget}


class BudgetManager:
    def __init__(self, budget: int = 3000, reply_reserve: int = 300, strategy: str = "priority"):
        self.budget, self.reserve, self.strategy = budget, reply_reserve, strategy

    @property
    def limit(self) -> int:
        return self.budget - self.reserve

    def fit(self, sections: list[Section]) -> tuple[list[Section], BudgetReport]:
        rep = BudgetReport(self.budget, self.reserve, self.strategy)
        secs = {s.name: Section(s.name, list(s.items), s.joiner) for s in sections}
        # 1) soft caps
        for name, s in secs.items():
            cap = SOFT_CAP.get(name)
            if cap and s.tokens > cap:
                if name in ("ltm", "stm_history"):
                    while s.items and s.tokens > cap:
                        rep.cut.append({"section": name, "item": s.items.pop(-1 if name == "ltm" else 0)[:60], "why": "soft cap"})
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
                    # history: oldest first; ltm: lowest ranked (last) first; others: last item first
                    idx = 0 if name == "stm_history" else -1
                    rep.cut.append({"section": name, "item": s.items.pop(idx)[:60], "why": "over budget"})
                if total() <= self.limit:
                    break
        else:  # fifo: drop from the top (after system core) in fixed order
            order = [n for n in secs if PRIORITY.get(n, 3) != 0]
            for name in order:
                s = secs[name]
                while s.items and total() > self.limit:
                    rep.cut.append({"section": name, "item": s.items.pop(0)[:60], "why": "over budget (fifo)"})
                if total() <= self.limit:
                    break
        rep.per_section = {n: s.tokens for n, s in secs.items()}
        rep.total = total()
        return [secs[s.name] for s in sections], rep
