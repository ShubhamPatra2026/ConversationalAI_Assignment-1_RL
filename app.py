"""ServiceMate - Streamlit UI (V20 Library Services, Changing Rules).

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import os
import shutil
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

# Interactive sessions get their OWN log file, so trying the app never adds lines to the log of the
# final experiment runs (logs/servicemate_log.jsonl must contain only those). Override with SM_LOG_NAME.
os.environ.setdefault("SM_LOG_NAME", "app_log.jsonl")


def _load_streamlit_secrets():
    """Hosted app (Streamlit Community Cloud): the model settings and API key are entered once in the
    app's Settings -> Secrets (never in the repository) and copied into the environment here, before
    servicemate.config reads it. Locally this does nothing unless .streamlit/secrets.toml exists
    (git-ignored); .env keeps working as before. Values already set in the environment win."""
    try:
        secrets = dict(st.secrets)
    except Exception:          # no secrets file / not configured
        return
    for k, v in secrets.items():
        if k.startswith("SM_") and not isinstance(v, dict) and k not in os.environ:
            os.environ[k] = str(v).lower() if isinstance(v, bool) else str(v)


def _clean_env():
    """Remove spaces, line breaks and stray quotes pasted around the key / URL / model id
    (Google answers "Please pass a valid API key" for a key with one extra space)."""
    for k in ("SM_API_KEY", "SM_BASE_URL", "SM_MODEL", "SM_PROVIDER"):
        v = os.environ.get(k)
        if v is not None:
            os.environ[k] = v.strip().strip('"').strip("'").strip().strip("\u201c\u201d").strip()


def _key_source() -> str:
    try:
        if "SM_API_KEY" in st.secrets:
            return "Streamlit secrets"
    except Exception:
        pass
    return ".env / environment" if os.environ.get("SM_API_KEY") else "none"


_load_streamlit_secrets()
_clean_env()

from servicemate.agent import ServiceMate  # noqa: E402
from servicemate.config import DATA_DIR, PRICES_PER_M, ROOT, get_settings  # noqa: E402
from servicemate.db import SEED_MEMBERS, init_db, rows  # noqa: E402
from servicemate.memory import LongTermMemory  # noqa: E402
from servicemate.rules import RuleBook, RuleError  # noqa: E402
from servicemate.tools import TOOL_SPECS  # noqa: E402

st.set_page_config(page_title="ServiceMate · City Library", page_icon="📚", layout="wide")

PRESETS = {
    "Offline mock (no API key)": {"provider": "mock", "base_url": "", "model": "mock-rule-llm"},
    "Google AI Studio free – Gemma 4 26B": {"provider": "openai_compat", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "model": "gemma-4-26b-a4b-it"},
    "Google AI Studio free – Gemini 3.5 Flash-Lite": {"provider": "openai_compat", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "model": "gemini-3.5-flash-lite"},
    "Ollama (local, offline / VDI)": {"provider": "openai_compat", "base_url": "http://localhost:11434/v1", "model": os.getenv("SM_OLLAMA_MODEL", "qwen2.5:3b")},
    "Groq (free tier) – gpt-oss-20b": {"provider": "openai_compat", "base_url": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-20b"},
    "OpenAI": {"provider": "openai_compat", "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    "Custom OpenAI-compatible": {"provider": "openai_compat", "base_url": os.getenv("SM_BASE_URL", ""), "model": os.getenv("SM_MODEL", "")},
}


def _default_preset() -> int:
    """Open the app on the model configured in .env."""
    if os.getenv("SM_PROVIDER", "mock") == "mock":
        return 0
    names = list(PRESETS)
    for i, n in enumerate(names):
        p = PRESETS[n]
        if not n.startswith("Custom") and p["model"] == os.getenv("SM_MODEL") and \
                p["base_url"].rstrip("/") == os.getenv("SM_BASE_URL", "").rstrip("/"):
            return i
    return names.index("Custom OpenAI-compatible")


ss = st.session_state
ss.setdefault("sm", None)
ss.setdefault("chat", [])
ss.setdefault("last_turn", None)

# =============================================================== sidebar
with st.sidebar:
    st.header("📚 ServiceMate")
    st.caption("Group 127 · V20 · Library Services · Challenge 5: Changing Rules")

    st.subheader("1 · Session")
    members = {f"{m[0]} – {m[1]}" + (" (suspended)" if m[4] != "active" else ""): m[0] for m in SEED_MEMBERS}
    member_label = st.selectbox("Member (synthetic data)", list(members))
    member_id = members[member_label]
    session_date = st.date_input("Session date (rules are applied for this date)", value=date(2026, 12, 14),
                                 min_value=date(2026, 1, 1), max_value=date(2027, 12, 31))
    st.caption("Rule changes: 2026-12-01 (fines, loan period) · 2026-12-15 (renewals, reservation limit, cancel fee) · 2027-01-01 (pickup days, fine block)")

    st.subheader("2 · Model")
    preset_name = st.selectbox("Provider preset", list(PRESETS), index=_default_preset())
    preset = PRESETS[preset_name]
    base_url = st.text_input("Base URL", value=os.getenv("SM_BASE_URL", preset["base_url"]) if preset_name.startswith("Custom") else preset["base_url"],
                             disabled=preset["provider"] == "mock")
    model = st.text_input("Model id", value=preset["model"], disabled=preset["provider"] == "mock")
    api_key = st.text_input("API key (optional - the configured key is used for the configured endpoint; kept in memory only)", type="password",
                            value="", disabled=preset["provider"] == "mock").strip()
    if preset["provider"] != "mock":
        _k = os.environ.get("SM_API_KEY", "")
        _same = base_url.rstrip("/") == os.environ.get("SM_BASE_URL", "").rstrip("/")
        # diagnostics only: where the key comes from and its length - never the key itself
        st.caption(("Key typed above is used." if api_key else
                    f"Configured key: {_key_source()}, {len(_k)} characters" + ("" if _k else " (missing!)") +
                    ("" if _same or not _k else " - NOT sent: this URL differs from the configured SM_BASE_URL")))

    with st.expander("3 · Experiment settings", expanded=False):
        prompt_v = st.radio("System prompt", ["v2", "v1"], horizontal=True)
        nlu_strategy = st.radio("NLU prompting", ["few_shot", "zero_shot"], horizontal=True)
        agent_mode = st.radio("Agent", ["react", "baseline"], horizontal=True, help="baseline = plan-and-execute without observations")
        stm = st.radio("Short-term memory", ["summary_buffer", "window"], horizontal=True)
        stm_k = st.slider("STM window (turn pairs)", 1, 10, 4)
        ltm_rank = st.radio("Long-term ranking", ["hybrid", "recency"], horizontal=True)
        budget = st.slider("Context budget (tokens)", 1000, 8000, 3000, 250)
        budget_strategy = st.radio("Budget strategy", ["priority", "fifo"], horizontal=True)
        fast_path = st.toggle("Fast path (optimisation: no LLM for trivial turns)", value=True)
        use_guard = st.toggle("Grounded-claim guard (own improvement)", value=True,
                              help="Off = ablation: replies are still checked and the result logged, but not replaced.")
        t_nlu = st.slider("Temperature – NLU", 0.0, 1.0, 0.0, 0.1)
        t_react = st.slider("Temperature – ReAct", 0.0, 1.0, 0.0, 0.1)
        t_resp = st.slider("Temperature – replies", 0.0, 1.0, 0.3, 0.1)

    with st.expander("4 · Failure injection (Task 3d)", expanded=False):
        faults = {}
        for tname in list(TOOL_SPECS) + ["llm"]:
            label = "llm (model endpoint)" if tname == "llm" else tname
            p = st.slider(label, 0.0, 1.0, 0.0, 0.1, key=f"f_{tname}")
            if p:
                faults[tname] = p
    fault_str = ",".join(f"{k}:{v}" for k, v in faults.items())

    def build_settings():
        kw = dict(provider=preset["provider"], model=model if preset["provider"] != "mock" else "mock-rule-llm",
                  base_url=base_url, system_prompt_version=prompt_v, nlu_strategy=nlu_strategy, agent_mode=agent_mode,
                  stm_strategy=stm, stm_window_turns=stm_k, ltm_ranking=ltm_rank, context_budget=budget,
                  budget_strategy=budget_strategy, use_fast_path=fast_path, use_guard=use_guard, temp_nlu=t_nlu, temp_react=t_react,
                  temp_respond=t_resp, fault_injection=fault_str)
        s = get_settings(**kw)
        if api_key:
            s.api_key = api_key
        elif base_url.rstrip("/") != os.getenv("SM_BASE_URL", "").rstrip("/"):
            # the stored key (.env / hosted secrets) is only ever sent to the endpoint it was configured for;
            # a visitor who switches to another URL must type their own key - otherwise anyone using the hosted
            # app could point "Base URL" at their own server and receive the key
            s.api_key = ""
        return s

    c1, c2 = st.columns(2)
    if c1.button("▶ Start session", type="primary", use_container_width=True,
                 help="Starts the program fresh for this member and date (like a restart). Saved state and memory are loaded from disk."):
        if ss.sm:
            ss.sm.close()
        ss.sm = ServiceMate(member_id, session_date.isoformat(), build_settings(), run_tag="streamlit")
        ss.chat = [("assistant", ss.sm.opening())]
        ss.last_turn = None
        st.rerun()
    if c2.button("⏹ End", use_container_width=True, disabled=ss.sm is None):
        ss.sm.close()
        ss.sm, ss.chat, ss.last_turn = None, [], None
        st.rerun()

    with st.expander("⚠ Reset demo data"):
        st.caption("Deletes the library DB, memory store and saved states (rules.json is kept). The log file is NOT deleted.")
        if st.button("Reset database + memory"):
            if ss.sm:
                ss.sm.close()                 # release the database files first (Windows cannot delete open files)
                ss.sm = None
            for f in ["library.db", "library.db-wal", "library.db-shm", "memory.db", "memory.db-journal"]:
                p = DATA_DIR / f
                if p.exists():
                    p.unlink()
            shutil.rmtree(DATA_DIR / "state", ignore_errors=True)
            (DATA_DIR / "state").mkdir(parents=True, exist_ok=True)
            ss.sm, ss.chat, ss.last_turn = None, [], None
            st.success("Reset done - start a new session.")

# =============================================================== main
sm: ServiceMate | None = ss.sm
st.title("ServiceMate – City Library assistant")
if sm:
    st.caption(f"Member **{sm.member_id}** · session date **{sm.session_date}** · session {sm.st.session_id} · "
               f"model **{sm.llm.model}** · prompt {sm.s.system_prompt_version} · agent {sm.s.agent_mode}"
               + (" · ♻ resumed from saved state" if sm.resumed else ""))
    if not sm.llm.status.get("ok", True):
        st.error(f"**Model endpoint is not working:** {sm.llm.status.get('error')}  \n"
                 "Replies will come from the rule-based fallback and templates, so they are NOT model results. "
                 "Check the API key / base URL / model id in the sidebar or .env, then start the session again.")
    if ss.last_turn is not None and getattr(ss.last_turn, "warnings", None):
        for w in ss.last_turn.warnings:
            st.warning(w)
else:
    st.info("Choose a member and a session date in the sidebar, then press **Start session**. "
            "The offline mock model works without any API key.")

tab_chat, tab_trace, tab_mem, tab_rules, tab_db, tab_log = st.tabs(
    ["💬 Chat", "🔍 Agent trace", "🧠 Memory & state", "📜 Rules timeline", "🗄 Account data", "📊 Log & cost"])

# ---------------------------------------------------------------- chat
with tab_chat:
    for role, msg in ss.chat:
        with st.chat_message(role, avatar="📚" if role == "assistant" else "🙂"):
            st.markdown(msg.replace("\n", "  \n"))
    if sm:
        quick = st.columns(5)
        examples = ["What is the cancellation fee?", "How much do I owe?", "Reserve Monsoon Tales at North",
                    "What do you remember about me?", "Show my loans"]
        clicked = None
        for col, ex in zip(quick, examples):
            if col.button(ex, use_container_width=True):
                clicked = ex
        user = st.chat_input("Ask ServiceMate…") or clicked
        if user:
            ss.chat.append(("user", user))
            with st.spinner("Thinking…"):
                res = sm.handle(user)
            ss.chat.append(("assistant", res.reply))
            ss.last_turn = res
            st.rerun()

# ---------------------------------------------------------------- trace
with tab_trace:
    res = ss.last_turn
    if not res:
        st.caption("Send a message to see the agent lifecycle (understand → plan → act → observe → respond).")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("LLM calls", res.tokens["calls"])
        m2.metric("Prompt tokens", res.tokens["prompt"])
        m3.metric("Completion tokens", res.tokens["completion"])
        m4.metric("Latency (ms)", res.latency_ms)
        st.caption(f"NLU source: {res.nlu.get('nlu_source')} · language: {res.nlu.get('language')}")
        st.dataframe(pd.DataFrame([{"#": i + 1, "stage": s["stage"],
                                    "detail": s["detail"] if isinstance(s["detail"], str) else json.dumps(s["detail"], default=str)[:400],
                                    "tokens": s["tokens"]} for i, s in enumerate(res.lifecycle)]),
                     use_container_width=True, hide_index=True)
        st.markdown("**Structured NLU output**")
        st.json(res.nlu, expanded=False)
        calls = sm.llm.calls[-res.tokens["calls"]:] if res.tokens["calls"] else []
        if calls:
            st.markdown("**LLM calls this turn**")
            st.dataframe(pd.DataFrame(calls), use_container_width=True, hide_index=True)
        if sm and st.button("Show how the prompt budget is shared (Task 4e)"):
            _, _, rep = sm.build_system_prompt(res.nlu["intents"][0]["intent"] if res.nlu.get("intents") else None, "example")
            st.json(rep)

# ---------------------------------------------------------------- memory & state
with tab_mem:
    if not sm:
        st.caption("Start a session.")
    else:
        mem = sm.ltm.all_for(sm.member_id)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Long-term facts (active)**")
            st.dataframe(pd.DataFrame(mem["facts"]) if mem["facts"] else pd.DataFrame(columns=["key", "value"]), use_container_width=True, hide_index=True)
            hist = [dict(r) for r in sm.ltm.conn.execute(
                "SELECT key, value, status, created_date, updated_date FROM facts WHERE member_id=? ORDER BY fact_id", (sm.member_id,))]
            st.markdown("**Fact history (superseded values are never retrieved)**")
            st.dataframe(pd.DataFrame(hist) if hist else pd.DataFrame(columns=["key", "value", "status"]), use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**Episodic memory (important events)**")
            st.dataframe(pd.DataFrame(mem["episodes"]) if mem["episodes"] else pd.DataFrame(columns=["date", "text"]), use_container_width=True, hide_index=True)
            st.markdown("**Retrieval ranking for a query**")
            q = st.text_input("Query", "reserve a mystery book")
            st.dataframe(pd.DataFrame(sm.ltm.retrieve(sm.member_id, q, "reserve_book", sm.session_date, 5, sm.s.ltm_ranking)),
                         use_container_width=True, hide_index=True)
        st.markdown("**Conversation state (kept outside the LLM; saved to disk after every step)**")
        st.json(sm.st.snapshot(), expanded=False)
        st.markdown(f"**Short-term memory – {sm.stm.name}** ({sm.stm.tokens()} tokens in prompt)")
        st.code(sm.stm.text() or "(empty)", language=None)

# ---------------------------------------------------------------- rules
with tab_rules:
    rb = RuleBook(DATA_DIR / "rules.json")
    d = session_date.isoformat()
    st.markdown(f"**Rules valid on {d}** (the assistant may only use these)")
    st.dataframe(pd.DataFrame([{"rule": r.rule_id, "value": r.value, "unit": r.unit, "version": r.version,
                                "valid_from": r.valid_from.isoformat(), "valid_to (excl.)": r.valid_to.isoformat() if r.valid_to else "—",
                                "anchor": rb.rules[r.rule_id].get("anchor")} for r in rb.snapshot(d)]),
                 use_container_width=True, hide_index=True)
    up = rb.upcoming(d, 60)
    if up:
        st.markdown("**Upcoming changes (next 60 days)**")
        st.dataframe(pd.DataFrame(up), use_container_width=True, hide_index=True)
    st.markdown("**All versions**")
    allv = [{"rule": rid, **v} for rid, r in rb.rules.items() for v in r["versions"]]
    st.dataframe(pd.DataFrame(allv), use_container_width=True, hide_index=True)
    with st.form("add_rule"):
        st.markdown("**Publish a new rule version** (admin) – no code change needed")
        a1, a2, a3 = st.columns(3)
        rid = a1.selectbox("Rule", list(rb.rules))
        vf = a2.date_input("Valid from", value=date(2027, 2, 1))
        val = a3.number_input("Value", value=float(rb.get(rid, d).value))
        note = st.text_input("Note", "")
        if st.form_submit_button("Publish"):
            try:
                rv = rb.add_version(rid, vf.isoformat(), val if val % 1 else int(val), note)
                st.success(f"Published {rv.citation}. Start a new session to use it.")
            except RuleError as e:
                st.error(str(e))

# ---------------------------------------------------------------- account data
with tab_db:
    if not sm:
        st.caption("Start a session.")
    else:
        st.caption("Only the logged-in member's records are shown (data separation).")
        for title, q in [("Loans", "SELECT l.*, b.title FROM loans l JOIN books b USING(book_id) WHERE member_id=?"),
                         ("Reservations", "SELECT r.*, b.title FROM reservations r JOIN books b USING(book_id) WHERE member_id=?"),
                         ("Charges", "SELECT * FROM charges WHERE member_id=?"),
                         ("Payments", "SELECT * FROM payments WHERE member_id=?"),
                         ("Idempotency keys (dedupe of changes)", "SELECT key, tool, created FROM idempotency WHERE member_id=?")]:
            st.markdown(f"**{title}**")
            st.dataframe(pd.DataFrame(rows(sm.conn.execute(q, (sm.member_id,)))), use_container_width=True, hide_index=True)
        st.markdown("**Catalogue**")
        st.dataframe(pd.DataFrame(rows(sm.conn.execute(
            "SELECT b.book_id, b.title, b.author, b.genre, GROUP_CONCAT(c.branch || ':' || c.status, ', ') copies "
            "FROM books b JOIN copies c USING(book_id) GROUP BY b.book_id"))), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- log
with tab_log:
    s = get_settings()
    lp = Path(sm.s.log_path if sm else s.log_path)
    if not lp.exists():
        st.caption("No log yet.")
    else:
        recs = [json.loads(l) for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
        df = pd.DataFrame(recs)
        st.caption(f"{lp} · {len(df)} records · personal details are redacted / hashed")
        llm = df[df.event == "llm_call"] if "event" in df else pd.DataFrame()
        if len(llm):
            g = llm.groupby("model").agg(calls=("seq", "count"), prompt_tokens=("prompt_tokens", "sum"),
                                         completion_tokens=("completion_tokens", "sum"), mean_latency_ms=("latency_ms", "mean"),
                                         cost_usd=("cost_usd", "sum")).reset_index()
            st.markdown("**LLM usage by model (whole log)**")
            st.dataframe(g, use_container_width=True, hide_index=True)
            st.caption("Prices per 1M tokens used for cost: " + ", ".join(f"{k}: ${a}/${b}" for k, (a, b) in PRICES_PER_M.items()))
        options = sorted(df.event.unique())
        wanted = ["turn_start", "tool_call", "llm_call", "guard", "memory_op"]
        ev = st.multiselect("Show events", options, default=[e for e in wanted if e in options] or options[:5])
        view = df[df.event.isin(ev)].tail(200).dropna(axis=1, how="all").astype(str)
        st.dataframe(view, use_container_width=True, hide_index=True)
