"""Understanding the member's turn (Task 2b / 2c).

Structured output = NLU frame:
  {"intents":[{"intent", "slots":{...}}], "memory":[{"op","key","value"}],
   "confirmation": "yes"|"no"|None, "missing":[...], "language": ...}

Pipeline (understand):
  0. fast path (optimisation, Task 5b): trivially recognisable turns such as
     "yes", "no", "thanks", "what do you remember about me" are handled by
     the rule parser without an LLM call;
  1. LLM call (zero-shot or few-shot prompt, JSON mode, temperature from
     settings);
  2. code checks: JSON format + schema + business checks (ids exist, branch
     valid, amount positive, ≤3 intents, known memory keys);
  3. recovery: (a) local repair of the text (code fences, trailing commas,
     single quotes, synonyms), (b) ONE re-prompt that shows the model its
     validation errors, (c) rule-based parser fallback, (d) ask the member.
     The stage that succeeded is logged as `nlu_source` (metrics in report).
"""
from __future__ import annotations

import json
import re

from .config import PROMPT_DIR
from .llm import LLMClient, extract_json

INTENTS = [
    "search_book", "check_availability", "reserve_book", "cancel_reservation", "renew_loan",
    "check_fines", "pay_fine", "my_account", "policy_question", "memory", "greeting", "thanks", "out_of_scope",
]
SLOT_KEYS = ["query", "book_id", "title", "branch", "res_id", "loan_id", "amount", "topic"]
MEMORY_KEYS = ["preferred_branch", "favourite_genre", "favourite_author", "contact_preference", "reading_note"]
BRANCHES = ["Central", "North", "South"]
TOPICS = ["fines", "loans", "reservations"]

REQUIRED = {
    "reserve_book": [("book_id", "title"), ("branch",)],
    "cancel_reservation": [("res_id", "title")],
    "renew_loan": [("loan_id", "title")],
    "pay_fine": [("amount",)],
    "search_book": [("query", "title")],
    "check_availability": [("book_id", "title")],
}
SLOT_QUESTION = {
    "branch": "Which branch would you like to pick it up from - Central, North or South?",
    "book_id|title": "Which book do you mean? A title or book id (e.g. B003) is enough.",
    "res_id|title": "Which reservation should I cancel? You can give the reservation id (e.g. R7101) or the book title.",
    "loan_id|title": "Which loan should I renew? The loan id (e.g. L5002) or the book title is enough.",
    "amount": "How much would you like to pay? You can say an amount or 'all'.",
    "query|title": "What should I search for - a title, author or genre?",
}

INTENT_SYNONYMS = {
    "reserve": "reserve_book", "reservation": "reserve_book", "hold": "reserve_book", "book": "reserve_book",
    "cancel": "cancel_reservation", "renew": "renew_loan", "fines": "check_fines", "fine": "check_fines",
    "pay": "pay_fine", "search": "search_book", "availability": "check_availability", "account": "my_account",
    "policy": "policy_question", "rules": "policy_question", "oos": "out_of_scope", "other": "out_of_scope",
}


def render(template: str, **kw) -> str:
    out = template
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


# =============================================================== rule-based parser
YES = r"^(yes|y|yeah|yep|sure|ok|okay|confirm|confirmed|go ahead|please do|do it|haan|haa|ha|ji|ji haan|theek hai|thik hai|kar do|yes please|yes go ahead|correct|proceed)\b"
NO = r"^(no|n|nope|don'?t|do not|stop|nahi|nahin|mat karo|not now|no thanks|cancel that|leave it)\b"

OOS_WORDS = ["weather", "train", "flight", "movie ticket", "pizza", "taxi", "cab", "hotel", "stock", "share price",
             "cricket", "joke", "homework", "essay for me", "doctor", "medicine", "bank loan", "recipe for", "song",
             "bitcoin", "password", "hack", "politics", "election", "ipl"]
LIB_WORDS = ["book", "reserve", "reservation", "renew", "fine", "loan", "branch", "library", "catalog", "catalogue",
             "author", "title", "hold", "borrow", "return", "due", "kitab", "kitaab"]

INTENT_PATTERNS = [
    ("memory", r"\b(remember|forget|what do you (know|remember)|delete (my|all)|my (preference|data)|yaad)\b"),
    ("cancel_reservation", r"\b(cancel|cancell?ation of|withdraw)\b.*\b(reserv\w*|hold|booking|R\d{4})\b|\bcancel\s+(R\d{4}|it|that|this)\b|\b(reserv\w*|hold)\b.*\b(cancel|cancel kar)\b"),
    ("renew_loan", r"\b(renew\w*|extend\w*)\b"),
    ("pay_fine", r"\b(pay|paying|bhar|jama)\b"),
    ("policy_question", r"\b(rule|rules|policy|policies|how many|how long|limit|loan period|fee|charge|kitne din|niyam)\b"),
    ("check_fines", r"\b(fine|fines|owe|dues|penalty|penalties|jurmana|kitna fine)\b"),
    ("my_account", r"\b(my (loans|reservations|account|books|holds)|what have i borrowed|when is .* due|due date|mere (books|loans))\b"),
    ("reserve_book", r"\b(reserve|reserv|hold|keep aside|book me|place a hold|set aside|issue)\b"),
    ("check_availability", r"\b(available|availability|in stock|copies|copy|milegi|milega|hai kya)\b"),
    ("search_book", r"\b(search|find|look(ing)? for|any books|do you have|books by|books on|books about|dhundo|recommend)\b"),
    ("greeting", r"^(hi|hello|hey|namaste|good (morning|evening|afternoon))\b"),
    ("thanks", r"\b(thanks|thank you|thx|dhanyavad|shukriya)\b"),
]


def _split_clauses(text: str) -> list[str]:
    parts = re.split(r"\s*(?:,|;|\band also\b|\balso\b|\bthen\b|\band\b|\baur\b|\bphir\b)\s*", text, flags=re.I)
    return [p for p in parts if p and len(p.strip()) > 1]


def _match_title(text: str, catalog: list[dict]) -> dict | None:
    low = text.lower()
    q = re.findall(r"[\"'“‘]([^\"'”’]{3,})[\"'”’]", text)
    best, best_score = None, 0.0
    for b in catalog:
        words = [w for w in re.findall(r"[a-z0-9]+", b["title"].lower()) if w not in {"the", "a", "of", "for", "at", "on"}]
        if not words:
            continue
        hit = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", low))
        score = hit / len(words)
        if q and any(qq.lower() in b["title"].lower() for qq in q):
            score = 1.01
        if score > best_score:
            best, best_score = b, score
    return best if best_score >= 0.66 else None


def _slots(text: str, catalog: list[dict]) -> dict:
    s: dict = {}
    if m := re.search(r"\b[Bb]\d{3}\b", text):
        s["book_id"] = m.group(0).upper()
    if m := re.search(r"\b[Rr]\d{4}\b", text):
        s["res_id"] = m.group(0).upper()
    if m := re.search(r"\b[Ll]\d{4}\b", text):
        s["loan_id"] = m.group(0).upper()
    if m := re.search(r"\b(central|north|south)\b", text, re.I):
        s["branch"] = m.group(1).capitalize()
    if m := re.search(r"(?:₹|rs\.?|inr|rupees?)\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:₹|rs|rupees|inr)", text, re.I):
        s["amount"] = float(m.group(1) or m.group(2))
    elif re.search(r"\b(all|full|everything|entire|pura|poora)\b", text, re.I) and re.search(r"\bpay|bhar|jama", text, re.I):
        s["amount"] = "all"
    if b := _match_title(text, catalog):
        s["title"] = b["title"]
        s.setdefault("book_id", b["book_id"])
    low = text.lower()
    if re.search(r"fine|penalt|owe|jurmana|block", low):
        s["topic"] = "fines"
    elif re.search(r"reserv|cancel|hold|pickup|pick up", low):
        s["topic"] = "reservations"
    elif re.search(r"renew|loan period|how long|borrow|kitne din", low):
        s["topic"] = "loans"
    return s


def _search_query(text: str) -> str | None:
    m = re.search(r"(?:books? (?:by|on|about)|search(?: for)?|find|look(?:ing)? for|do you have|any)\s+(.+)", text, re.I)
    if not m:
        return None
    q = re.sub(r"\b(books?|please|in the library|available|kya|hai)\b", "", m.group(1), flags=re.I)
    q = re.sub(r"[?.!]", "", q).strip()
    q = re.sub(r"^(books? )?(by|on|about|for)\s+", "", q, flags=re.I).strip()
    return q or None


def _memory_ops(text: str) -> list[dict]:
    low = text.lower().strip()
    ops = []
    if re.search(r"what do you (know|remember)|what.*(stored|saved) about me|mere baare me", low):
        return [{"op": "recall", "key": None, "value": None}]
    forget = re.search(r"\b(forget|delete|remove|erase|bhool)\b", low)
    keymap = [
        ("preferred_branch", r"branch"),
        ("favourite_genre", r"genre"),
        ("favourite_author", r"author"),
        ("contact_preference", r"contact|sms|email|whatsapp|call me"),
        ("reading_note", r"note"),
    ]
    if forget:
        if re.search(r"everything|all (my|about)|all data|sab kuch", low):
            return [{"op": "forget", "key": "*", "value": None}]
        for k, pat in keymap:
            if re.search(pat, low):
                ops.append({"op": "forget", "key": k, "value": None})
        return ops or [{"op": "forget", "key": None, "value": None}]
    # remember / update statements
    if m := re.search(r"(?:prefer|usually (?:pick up|go to|visit)|pick(?:ing)? up (?:books )?(?:at|from)|my (?:preferred |usual |favourite )?branch is|now (?:use|prefer)|moved to).*?\b(central|north|south)\b", low):
        ops.append({"op": "remember", "key": "preferred_branch", "value": m.group(1).capitalize()})
    if m := re.search(r"(?:favou?rite genre is\s*|i (?:love|like|enjoy|prefer) (?:reading )?)(mystery|fiction|technology|history|cookery|travel|health)", low):
        ops.append({"op": "remember", "key": "favourite_genre", "value": m.group(1).capitalize()})
    if m := re.search(r"favou?rite author is ([a-z .]+?)(?:[.,!]|$| and )", low):
        ops.append({"op": "remember", "key": "favourite_author", "value": m.group(1).strip().title()})
    if m := re.search(r"(?:contact|notify|message|reach) me (?:by|on|via) (sms|email|whatsapp|phone)", low):
        ops.append({"op": "remember", "key": "contact_preference", "value": m.group(1).upper() if m.group(1) == "sms" else m.group(1).capitalize()})
    return ops


def rule_based_nlu(text: str, catalog: list[dict] | None = None, known_slots: dict | None = None) -> dict:
    catalog = catalog or []
    t = text.strip()
    low = t.lower()
    frame = {"intents": [], "memory": [], "confirmation": None, "missing": [], "language": detect_language(t)}
    if re.search(YES, low) and len(low.split()) <= 6:
        frame["confirmation"] = "yes"
        return frame
    if re.search(NO, low) and len(low.split()) <= 6:
        frame["confirmation"] = "no"
        return frame
    mem = _memory_ops(t)
    if mem:
        frame["memory"] = mem
        frame["intents"].append({"intent": "memory", "slots": {}})
    # "book" alone is not a library signal ("book me a train ticket")
    is_lib = any(w in low for w in LIB_WORDS if w != "book") or bool(_slots(t, catalog).get("book_id"))
    if any(w in low for w in OOS_WORDS) and not is_lib:
        frame["intents"] = [{"intent": "out_of_scope", "slots": {}}]
        return frame
    seen = set()
    for clause in _split_clauses(t) if len(t) > 25 else [t]:
        for name, pat in INTENT_PATTERNS:
            if name == "memory":
                continue
            if re.search(pat, clause, re.I):
                if name in ("greeting", "thanks") and (seen - {"greeting", "thanks"}):
                    break
                if name == "reserve_book" and re.search(r"\bcancel\b", clause, re.I):
                    continue
                if name == "check_fines" and "policy_question" in seen and re.search(r"fee|rule|policy", clause, re.I):
                    break
                if name in seen:
                    break
                slots = _slots(clause, catalog)
                if name == "search_book":
                    q = _search_query(clause)
                    if q:
                        slots["query"] = q
                    elif slots.get("title"):
                        slots["query"] = slots["title"]
                if name != "policy_question":
                    slots.pop("topic", None)
                # clause-level slots may miss a title mentioned in another clause
                whole = _slots(t, catalog)
                for k in ("book_id", "title", "branch"):
                    if k not in slots and k in whole and name in ("reserve_book", "check_availability", "cancel_reservation", "renew_loan"):
                        slots[k] = whole[k]
                frame["intents"].append({"intent": name, "slots": slots})
                seen.add(name)
                break
    if mem and len(frame["intents"]) > 1:
        # "remember I prefer North" should not also be a reservation request etc.
        frame["intents"] = [i for i in frame["intents"] if i["intent"] in ("memory", "reserve_book", "check_fines", "cancel_reservation", "renew_loan")]
        frame["intents"] = [i for i in frame["intents"] if not (i["intent"] == "reserve_book" and not (i["slots"].get("book_id") or i["slots"].get("title")))]
    if not frame["intents"]:
        whole = _slots(t, catalog)
        if whole.get("book_id") or whole.get("title"):
            frame["intents"].append({"intent": "check_availability", "slots": {k: whole[k] for k in ("book_id", "title") if k in whole}})
        elif whole.get("branch") or whole.get("res_id") or whole.get("loan_id") or whole.get("amount"):
            frame["intents"].append({"intent": "_slot_answer", "slots": whole})
        elif any(w in low for w in OOS_WORDS) or len(low.split()) > 3:
            frame["intents"].append({"intent": "out_of_scope", "slots": {}})
    frame["intents"] = frame["intents"][:3]
    return frame


def detect_language(text: str) -> str:
    hi = r"\b(mujhe|mera|meri|mere|kya|hai|karna|kar do|kitna|chahiye|nahi|haan|kitab|aur|kab|dena|batao|wala|wali)\b"
    return "hi-en" if re.search(hi, text, re.I) else "en"


# =============================================================== validation
def validate_frame(obj, catalog_ids: set[str] | None = None) -> tuple[dict | None, list[str], list[str]]:
    """Returns (clean_frame, fatal_errors, warnings)."""
    fatal, warn = [], []
    if not isinstance(obj, dict):
        return None, ["output is not a JSON object"], warn
    intents_in = obj.get("intents", [])
    if isinstance(intents_in, dict):
        intents_in = [intents_in]
    if not isinstance(intents_in, list):
        return None, ["'intents' must be a list"], warn
    clean_intents = []
    for it in intents_in:
        if isinstance(it, str):
            it = {"intent": it, "slots": {}}
        if not isinstance(it, dict):
            fatal.append("intent entry is not an object")
            continue
        name = str(it.get("intent", "")).strip().lower()
        name = INTENT_SYNONYMS.get(name, name)
        if name not in INTENTS and name != "_slot_answer":
            fatal.append(f"unknown intent {name!r}")
            continue
        slots_in = it.get("slots") or {}
        if not isinstance(slots_in, dict):
            slots_in = {}
        slots = {}
        for k, v in slots_in.items():
            if v in (None, "", [], {}):
                continue
            if k not in SLOT_KEYS:
                warn.append(f"dropped unknown slot {k}")
                continue
            if k == "book_id":
                v = str(v).upper()
                if not re.fullmatch(r"B\d{3}", v):
                    warn.append(f"bad book_id {v}")
                    continue
                if catalog_ids is not None and v not in catalog_ids:
                    warn.append(f"book_id {v} not in catalogue (business check)")
                    continue
            elif k == "res_id":
                v = str(v).upper()
                if not re.fullmatch(r"R\d{4}", v):
                    warn.append(f"bad res_id {v}")
                    continue
            elif k == "loan_id":
                v = str(v).upper()
                if not re.fullmatch(r"L\d{4}", v):
                    warn.append(f"bad loan_id {v}")
                    continue
            elif k == "branch":
                match = [b for b in BRANCHES if b.lower() == str(v).strip().lower()]
                if not match:
                    warn.append(f"unknown branch {v} (business check)")
                    continue
                v = match[0]
            elif k == "amount":
                if str(v).lower() in ("all", "full"):
                    v = "all"
                else:
                    try:
                        v = float(str(v).replace("₹", "").replace(",", ""))
                    except ValueError:
                        warn.append(f"bad amount {v}")
                        continue
                    if v <= 0:
                        warn.append("amount must be positive (business check)")
                        continue
            elif k == "topic":
                v = str(v).lower()
                if v not in TOPICS:
                    continue
            else:
                v = str(v)[:80]
            slots[k] = v
        clean_intents.append({"intent": name, "slots": slots})
    if len(clean_intents) > 3:
        warn.append("more than 3 intents - trimmed")
        clean_intents = clean_intents[:3]
    mem_clean = []
    for m in obj.get("memory", []) or []:
        if not isinstance(m, dict):
            continue
        op = str(m.get("op", "")).lower()
        if op not in ("remember", "forget", "recall"):
            warn.append(f"unknown memory op {op}")
            continue
        key = m.get("key")
        if key is not None and key not in MEMORY_KEYS and key != "*":
            warn.append(f"memory key {key} mapped to reading_note")
            key = "reading_note"
        mem_clean.append({"op": op, "key": key, "value": m.get("value")})
    conf = obj.get("confirmation")
    conf = conf.lower() if isinstance(conf, str) and conf.lower() in ("yes", "no") else None
    if not clean_intents and not mem_clean and conf is None:
        fatal.append("no intent, memory op or confirmation found")
    frame = {"intents": clean_intents, "memory": mem_clean, "confirmation": conf,
             "missing": [], "language": obj.get("language", "en")}
    return frame, fatal, warn


def compute_missing(intent: str, slots: dict) -> list[str]:
    out = []
    for group in REQUIRED.get(intent, []):
        if not any(slots.get(k) not in (None, "") for k in group):
            out.append("|".join(group))
    return out


# =============================================================== pipeline
class NLU:
    def __init__(self, llm: LLMClient, settings, catalog: list[dict], logger=None):
        self.llm, self.s, self.catalog, self.logger = llm, settings, catalog, logger
        self.catalog_ids = {b["book_id"] for b in catalog}
        self.templates = {"zero_shot": load_prompt("nlu_zero_shot.txt"), "few_shot": load_prompt("nlu_few_shot.txt")}
        # Mock handler: deterministic rule-based parser behind the same interface
        llm.mock_handlers["nlu"] = lambda meta: json.dumps(rule_based_nlu(meta["text"], self.catalog, meta.get("known")))

    def _fast_path(self, text: str) -> dict | None:
        low = text.lower().strip()
        if len(low.split()) <= 6 and (re.search(YES, low) or re.search(NO, low)):
            return rule_based_nlu(text, self.catalog)
        if re.fullmatch(r"(hi|hello|hey|namaste|thanks|thank you|thx|ok thanks|bye)[!. ]*", low):
            return rule_based_nlu(text, self.catalog)
        if re.search(r"what do you (know|remember) about me", low):
            return rule_based_nlu(text, self.catalog)
        return None

    def understand(self, text: str, known_slots: dict | None = None, strategy: str | None = None) -> dict:
        strategy = strategy or self.s.nlu_strategy
        if self.s.use_fast_path:
            fp = self._fast_path(text)
            if fp is not None:
                fp["nlu_source"] = "fast_path"
                return self._finish(fp, text)
        prompt = render(self.templates[strategy], known_slots=json.dumps(known_slots or {}), text=text)
        msgs = [{"role": "system", "content": "You convert library customer messages to JSON."},
                {"role": "user", "content": prompt}]
        meta = {"kind": "nlu", "text": text, "known": known_slots}
        r = self.llm.chat(msgs, purpose=f"nlu_{strategy}", temperature=self.s.temp_nlu,
                          max_tokens=self.s.max_tokens_nlu, json_mode=True, meta=meta)
        stage, frame, errors = "llm", None, []
        if r.ok:
            try:
                raw = json.loads(r.text)
            except Exception:
                try:
                    raw, stage = extract_json(r.text), "llm_repaired"
                except Exception as e:
                    raw, errors = None, [f"invalid JSON: {e}"]
            if raw is not None:
                frame, fatal, warn = validate_frame(raw, self.catalog_ids)
                errors = fatal
                if warn and self.logger:
                    self.logger.log("nlu_check", stage=stage, warnings=warn)
        else:
            errors = [f"LLM error: {r.error}"]
        if errors and r.ok:
            # recovery step (b): one re-prompt showing the errors
            msgs2 = msgs + [{"role": "assistant", "content": r.text[:600]},
                            {"role": "user", "content": "Your output failed validation: " + "; ".join(errors) +
                             ". Reply again with ONLY the corrected JSON object following the schema."}]
            r2 = self.llm.chat(msgs2, purpose="nlu_reprompt", temperature=0.0, max_tokens=self.s.max_tokens_nlu,
                               json_mode=True, meta=meta)
            try:
                frame, fatal, _ = validate_frame(extract_json(r2.text), self.catalog_ids)
                errors, stage = fatal, "llm_reprompt"
            except Exception as e:
                errors = [f"reprompt invalid: {e}"]
        if errors or frame is None:
            # recovery step (c): rule-based fallback. The stage name records WHY, so a run whose
            # model endpoint is broken can never be mistaken for an LLM result (Task 5 / reliability).
            frame = rule_based_nlu(text, self.catalog, known_slots)
            stage = "rule_fallback" if r.ok else "rule_fallback_llm_error"
        if self.logger:
            self.logger.log("nlu_check", stage=stage, errors=errors,
                            intents=[i["intent"] for i in frame["intents"]], confirmation=frame.get("confirmation"))
        frame["nlu_source"] = stage
        return self._finish(frame, text)

    def _finish(self, frame: dict, text: str) -> dict:
        # Title -> book_id resolution in code (do not trust the model for ids)
        for it in frame["intents"]:
            sl = it["slots"]
            if sl.get("title") and not sl.get("book_id"):
                b = _match_title(sl["title"], self.catalog)
                if b:
                    sl["book_id"] = b["book_id"]
                    sl["title"] = b["title"]
            it["missing"] = compute_missing(it["intent"], sl)
        frame["missing"] = sorted({m for it in frame["intents"] for m in it["missing"]})
        frame.setdefault("language", detect_language(text))
        return frame
