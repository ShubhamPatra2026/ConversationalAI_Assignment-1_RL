"""Conversation state kept OUTSIDE the LLM (Task 4a, 3d).

The state is a plain JSON document saved atomically after every step to
data/state/<member_id>.json. It holds everything needed to continue a task
after the program is killed: the active task and its ReAct scratchpad, a
pending (unconfirmed) change with its idempotency key and preview date,
queued intents from a multi-request message, a pending memory-consent
question, and the short-term memory buffer.

`status` of active_task: collecting_slots | running | awaiting_confirmation | done | failed
"""
from __future__ import annotations

import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ConversationState:
    member_id: str
    session_date: str
    session_id: str = field(default_factory=lambda: "S" + uuid.uuid4().hex[:6])
    turn: int = 0
    slots: dict = field(default_factory=dict)           # known details carried across turns
    slot_turn: dict = field(default_factory=dict)       # turn at which each slot was last set
    active_task: dict | None = None                     # {intent, slots, status, missing, steps}
    pending_action: dict | None = None                  # {tool, args, description, idempotency_key, preview_date}
    pending_memory: dict | None = None                  # {key, value}
    queued_intents: list = field(default_factory=list)  # remaining asks of a multi-request message
    stm: dict = field(default_factory=dict)             # serialised short-term memory
    memory_cache: dict = field(default_factory=dict)    # LTM facts loaded at session start (key -> value)
    fact_turns: dict = field(default_factory=dict)      # memory key -> indices of STM turns that stated it (for forget)
    last_tool_results: list = field(default_factory=list)
    history_log: list = field(default_factory=list)     # compact list of state transitions (for Task 4a)

    def remember_slots(self, slots: dict):
        for k, v in slots.items():
            if v not in (None, ""):
                self.slots[k] = v
                self.slot_turn[k] = self.turn

    def recent_slot(self, key: str, max_age: int = 3):
        if key in self.slots and self.turn - self.slot_turn.get(key, -99) <= max_age:
            return self.slots[key]
        return None

    def note(self, event: str, **kw):
        self.history_log.append({"turn": self.turn, "event": event, **kw})
        self.history_log = self.history_log[-60:]

    def snapshot(self) -> dict:
        d = asdict(self)
        d.pop("history_log", None)
        d.pop("stm", None)
        return d


class StateStore:
    def __init__(self, state_dir: str):
        self.dir = Path(state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, member_id: str) -> Path:
        return self.dir / f"{member_id}.json"

    def save(self, st: ConversationState):
        p = self.path(st.member_id)
        fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".tmp_", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(asdict(st), f, indent=1, ensure_ascii=False, default=str)
        os.replace(tmp, p)   # atomic on POSIX and Windows

    def load(self, member_id: str) -> ConversationState | None:
        p = self.path(member_id)
        if not p.exists():
            return None
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            return ConversationState(**d)
        except Exception:
            return None

    def delete(self, member_id: str):
        p = self.path(member_id)
        if p.exists():
            p.unlink()
