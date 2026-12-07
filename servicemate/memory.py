"""Memory (Task 4b, 4c, 4d).

Short-term memory (within one session) - two strategies to compare:
  * WindowMemory         : last K user/assistant turn pairs, older ones dropped.
  * SummaryBufferMemory  : last K turns verbatim + a running summary of the
                           evicted turns (LLM summariser; mock = extractive
                           summary that keeps ids, titles, branches, amounts).

Long-term memory (across sessions, SQLite file memory.db, per member):
  * facts     (semantic)  : key/value preferences such as preferred_branch.
                            One ACTIVE value per key. An update marks the old
                            row 'superseded' (kept for audit, never retrieved);
                            consent is recorded per fact.
  * episodes  (episodic)  : important service events (reservation made,
                            cancelled with a fee, renewal refused …) with
                            date + importance.
  * forget(key) removes the fact (active AND superseded rows), scrubs the value
    from episodes and from saved conversation-state files, i.e. "removed
    everywhere it was stored". Logs only ever contain hashed values.

Retrieval / ranking (hybrid, default):
  score = 0.5*relevance + 0.3*recency + 0.2*importance
    relevance  = keyword overlap with the current request + intent-key affinity
    recency    = exp(-age_days / 30) using the SESSION date
    importance = stored 0..1
  Alternative tested: 'recency' (most recent first, no relevance).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from datetime import date
from pathlib import Path

from .rules import to_date
from .tokens import count_tokens

MEM_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    fact_id INTEGER PRIMARY KEY AUTOINCREMENT, member_id TEXT, key TEXT, value TEXT,
    status TEXT, created_date TEXT, updated_date TEXT, source_session TEXT,
    importance REAL DEFAULT 0.6, consent INTEGER DEFAULT 1
);
CREATE TABLE IF NOT EXISTS episodes (
    ep_id INTEGER PRIMARY KEY AUTOINCREMENT, member_id TEXT, date TEXT, session_id TEXT,
    text TEXT, tags TEXT, importance REAL DEFAULT 0.5
);
"""

INTENT_KEY_AFFINITY = {
    "reserve_book": ["preferred_branch", "favourite_genre", "favourite_author"],
    "search_book": ["favourite_genre", "favourite_author"],
    "check_availability": ["preferred_branch"],
    "cancel_reservation": ["reservation"],
    "renew_loan": ["loan", "renewal"],
    "check_fines": ["fine", "payment"],
    "pay_fine": ["fine", "payment", "contact_preference"],
}

KEY_LABEL = {
    "preferred_branch": "preferred pickup branch",
    "favourite_genre": "favourite genre",
    "favourite_author": "favourite author",
    "contact_preference": "preferred contact method",
    "reading_note": "note",
}


def turn_mentions_fact(text: str, values: list[str], keys: list[str]) -> bool:
    """A conversation turn that states / repeats a forgotten preference."""
    low = text.lower()
    labels = [KEY_LABEL.get(k, k).split()[-1] for k in keys if k]  # branch, genre, author, method, note
    # cue words cover the ways members state preferences ("I like mystery", "I usually pick up at North",
    # "contact me by SMS"); the main mechanism is the fact_turns index, this is the safety net
    cue = re.search(r"prefer|favou?rite|remember|usually|saved|like|love|enjoy|pick(?:ing)? ?up|contact|notify|"
                    r"reach me|message me|call me|read(?:ing)?|" + "|".join(map(re.escape, labels or ["x^"])), low)
    return bool(cue) and any(v and re.search(rf"\b{re.escape(v.lower())}\b", low) for v in values)


def _vhash(v: str) -> str:
    return "v_" + hashlib.sha256(str(v).encode()).hexdigest()[:8]


class LongTermMemory:
    def __init__(self, path: str, logger=None, state_dir: str | None = None):
        self.path = path
        self.conn = sqlite3.connect(path, isolation_level=None, timeout=10, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        # secure_delete: SQLite overwrites deleted rows with zeros instead of just marking the
        # space free, so a forgotten value does not stay readable inside memory.db (Task 4c).
        # journal_mode=DELETE: no WAL file keeps old copies of pages after a commit.
        self.conn.execute("PRAGMA secure_delete=ON")
        self.conn.execute("PRAGMA journal_mode=DELETE")
        self.conn.executescript(MEM_SCHEMA)
        self.logger = logger
        self.state_dir = Path(state_dir) if state_dir else None

    def _log(self, **kw):
        if self.logger:
            self.logger.log("memory_op", **kw)

    def close(self):
        self.conn.close()

    # ------------------------------------------------------------- facts
    def get_fact(self, member_id: str, key: str) -> dict | None:
        r = self.conn.execute("SELECT * FROM facts WHERE member_id=? AND key=? AND status='active'", (member_id, key)).fetchone()
        return dict(r) if r else None

    def remember(self, member_id: str, key: str, value: str, session_date: str, session_id: str = "",
                 importance: float = 0.6, consent: bool = True) -> dict:
        if not consent:
            self._log(op="remember_refused_no_consent", key=key)
            return {"action": "not_saved"}
        old = self.get_fact(member_id, key)
        if old and str(old["value"]).lower() == str(value).lower():
            self._log(op="remember_noop", key=key, value_hash=_vhash(value))
            return {"action": "unchanged", "value": value}
        if old:
            self.conn.execute("UPDATE facts SET status='superseded', updated_date=? WHERE fact_id=?", (session_date, old["fact_id"]))
        self.conn.execute(
            "INSERT INTO facts (member_id,key,value,status,created_date,updated_date,source_session,importance,consent) VALUES (?,?,?,?,?,?,?,?,?)",
            (member_id, key, str(value), "active", session_date, session_date, session_id, importance, int(consent)))
        action = "updated" if old else "created"
        self._log(op=f"fact_{action}", key=key, value_hash=_vhash(value),
                  old_value_hash=_vhash(old["value"]) if old else None)
        return {"action": action, "value": value, "old": old["value"] if old else None}

    def forget(self, member_id: str, key: str | None) -> dict:
        """Remove a fact everywhere: facts (all versions), episodes, saved state."""
        keys = [key] if key and key != "*" else [r["key"] for r in self.conn.execute(
            "SELECT DISTINCT key FROM facts WHERE member_id=?", (member_id,))]
        report = {"facts_deleted": 0, "episodes_scrubbed": 0, "state_files_scrubbed": 0, "keys": keys}
        values: list[str] = []
        for k in keys:
            vals = [r["value"] for r in self.conn.execute("SELECT value FROM facts WHERE member_id=? AND key=?", (member_id, k))]
            values += vals
            cur = self.conn.execute("DELETE FROM facts WHERE member_id=? AND key=?", (member_id, k))
            report["facts_deleted"] += cur.rowcount
        if key == "*":
            cur = self.conn.execute("DELETE FROM episodes WHERE member_id=?", (member_id,))
            report["episodes_scrubbed"] += cur.rowcount
        else:
            # episodes that were derived from this fact carry the tag fact:<key>; scrub the value there.
            # (We do NOT blindly replace the word everywhere: "North" is also a branch name in
            # unrelated reservation events.)
            for k in keys:
                for ep in self.conn.execute("SELECT ep_id, text FROM episodes WHERE member_id=? AND tags LIKE ?",
                                            (member_id, f"%fact:{k}%")).fetchall():
                    new = ep["text"]
                    for v in set(values):
                        new = re.sub(re.escape(v), "[forgotten]", new, flags=re.I)
                    self.conn.execute("UPDATE episodes SET text=?, tags=REPLACE(tags, ?, '') WHERE ep_id=?",
                                      (new, f"fact:{k}", ep["ep_id"]))
                    report["episodes_scrubbed"] += 1
        report["state_files_scrubbed"] = self._scrub_state_files(member_id, values, keys)
        # rebuild the file so no page (free list, old cell) still holds the forgotten bytes
        self.conn.execute("VACUUM")
        report["file_residue"] = self.value_in_file(values)
        self._log(op="forget", keys=keys, **{k: v for k, v in report.items() if k != "keys"})
        return report

    def value_in_file(self, values: list[str]) -> bool:
        """Self-check after forget: are any of the values still present as raw bytes
        in the database file (or a journal next to it)? Logged as file_residue."""
        blobs = b""
        for suffix in ("", "-journal", "-wal"):
            fp = Path(self.path + suffix)
            if fp.exists():
                blobs += fp.read_bytes()
        low = blobs.lower()
        return any(v and len(v) >= 3 and v.lower().encode() in low for v in set(values))

    def _scrub_state_files(self, member_id: str, values: list[str], keys: list[str]) -> int:
        if not self.state_dir or not self.state_dir.exists():
            return 0
        n = 0
        for f in self.state_dir.glob(f"{member_id}*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            before = json.dumps(data, sort_keys=True)
            for k in keys:
                data.get("memory_cache", {}).pop(k, None)
            if data.get("pending_memory") and data["pending_memory"].get("key") in keys:
                data["pending_memory"] = None
            stm = data.get("stm") or {}
            turns = stm.get("turns", [])
            marked = set()
            for k in keys:                                   # turns recorded as the source of the fact
                marked.update((data.get("fact_turns") or {}).pop(k, []))
            for i, t in enumerate(turns):
                if i in marked or turn_mentions_fact(t.get("content", ""), values, keys):
                    t["content"] = "[removed at member's request]"
            if stm.get("summary"):
                for v in values:
                    if v:
                        stm["summary"] = re.sub(re.escape(v), "[forgotten]", stm["summary"], flags=re.I)
            if json.dumps(data, sort_keys=True) != before:
                f.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
                n += 1
        return n

    # ------------------------------------------------------------- episodes
    def add_episode(self, member_id: str, session_date: str, session_id: str, text: str, tags: list[str],
                    importance: float = 0.5):
        self.conn.execute("INSERT INTO episodes (member_id,date,session_id,text,tags,importance) VALUES (?,?,?,?,?,?)",
                          (member_id, session_date, session_id, text, ",".join(tags), importance))
        self._log(op="episode_added", tags=tags, importance=importance)

    # ------------------------------------------------------------- read
    def all_for(self, member_id: str) -> dict:
        facts = [dict(r) for r in self.conn.execute(
            "SELECT key, value, updated_date, consent FROM facts WHERE member_id=? AND status='active' ORDER BY key", (member_id,))]
        eps = [dict(r) for r in self.conn.execute(
            "SELECT date, text, tags, importance FROM episodes WHERE member_id=? ORDER BY date DESC, ep_id DESC", (member_id,))]
        return {"facts": facts, "episodes": eps}

    def history(self, member_id: str, key: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT value, status, created_date, updated_date FROM facts WHERE member_id=? AND key=? ORDER BY fact_id", (member_id, key))]

    def retrieve(self, member_id: str, query: str, intent: str | None, session_date: str, k: int = 5,
                 ranking: str = "hybrid") -> list[dict]:
        today = to_date(session_date)
        items = []
        for f in self.conn.execute("SELECT * FROM facts WHERE member_id=? AND status='active'", (member_id,)):
            items.append({"type": "fact", "key": f["key"], "text": f"{KEY_LABEL.get(f['key'], f['key'])}: {f['value']}",
                          "date": f["updated_date"], "importance": f["importance"]})
        for e in self.conn.execute("SELECT * FROM episodes WHERE member_id=?", (member_id,)):
            items.append({"type": "episode", "key": e["tags"], "text": f"{e['date']}: {e['text']}",
                          "date": e["date"], "importance": e["importance"]})
        qwords = set(re.findall(r"[a-z0-9]+", (query or "").lower())) - {"the", "a", "my", "i", "to", "is", "me", "please"}
        aff = INTENT_KEY_AFFINITY.get(intent or "", [])
        for it in items:
            words = set(re.findall(r"[a-z0-9]+", (it["text"] + " " + it["key"]).lower()))
            overlap = len(qwords & words) / (len(qwords) or 1)
            affinity = 1.0 if any(a in it["key"] for a in aff) else 0.0
            it["relevance"] = round(min(1.0, overlap + 0.6 * affinity), 3)
            age = max(0, (today - to_date(it["date"])).days)
            it["recency"] = round(math.exp(-age / 30), 3)
            it["score"] = round(0.5 * it["relevance"] + 0.3 * it["recency"] + 0.2 * it["importance"], 3)
        if ranking == "recency":
            items.sort(key=lambda x: x["date"], reverse=True)
        else:
            items.sort(key=lambda x: x["score"], reverse=True)
        return items[:k]


# ======================================================================= STM
class WindowMemory:
    name = "window"

    def __init__(self, k_turns: int = 4):
        self.k = k_turns
        self.turns: list[dict] = []     # all turns, for forgetting analysis
        self.summary = ""

    def add(self, role: str, content: str):
        self.turns.append({"role": role, "content": content})

    def messages(self) -> list[dict]:
        return self.turns[-2 * self.k:]

    def evicted(self) -> list[dict]:
        return self.turns[:-2 * self.k] if len(self.turns) > 2 * self.k else []

    def text(self) -> str:
        return "\n".join(f"{m['role']}: {m['content']}" for m in self.messages())

    def tokens(self) -> int:
        return count_tokens(self.text())

    def to_dict(self):
        return {"strategy": self.name, "k": self.k, "turns": self.turns, "summary": self.summary}


class SummaryBufferMemory(WindowMemory):
    name = "summary_buffer"

    def __init__(self, k_turns: int = 4, summarizer=None):
        super().__init__(k_turns)
        self.summarizer = summarizer   # callable(previous_summary, new_turns) -> str
        self._summarized_upto = 0

    def add(self, role: str, content: str):
        super().add(role, content)
        ev = self.evicted()
        if len(ev) > self._summarized_upto:
            new = ev[self._summarized_upto:]
            self.summary = (self.summarizer or extractive_summary)(self.summary, new)
            self._summarized_upto = len(ev)

    def text(self) -> str:
        head = f"(summary of earlier conversation: {self.summary})\n" if self.summary else ""
        return head + super().text()

    def to_dict(self):
        d = super().to_dict()
        d["summarized_upto"] = self._summarized_upto
        return d


_KEEP = re.compile(r"\b([BRL]\d{3,4}|Central|North|South|₹\s?\d+|\d{4}-\d{2}-\d{2})\b")


def extractive_summary(prev: str, turns: list[dict], max_words: int = 60) -> str:
    """Deterministic summariser: keeps sentences that carry ids, branches,
    amounts or dates (the facts a later turn may need)."""
    keep = []
    for m in turns:
        for sent in re.split(r"(?<=[.!?])\s+", m["content"]):
            if _KEEP.search(sent) or re.search(r"reserv|renew|cancel|fine|prefer", sent, re.I):
                keep.append(f"{m['role'][0].upper()}: {sent.strip()}")
    text = " ".join(filter(None, [prev] + keep))
    words = text.split()
    return " ".join(words[-max_words:])


def make_stm(strategy: str, k: int, summarizer=None):
    if strategy == "window":
        return WindowMemory(k)
    return SummaryBufferMemory(k, summarizer)


def restore_stm(d: dict, summarizer=None):
    m = make_stm(d.get("strategy", "window"), d.get("k", 4), summarizer)
    m.turns = d.get("turns", [])
    m.summary = d.get("summary", "")
    if isinstance(m, SummaryBufferMemory):
        m._summarized_upto = d.get("summarized_upto", 0)
    return m
