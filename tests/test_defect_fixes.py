"""Regression tests for the 8 code defects found in the gap review (one or more per defect)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def say(sm, *turns):
    return [sm.handle(t).reply for t in turns]


def log_records(settings):
    p = Path(settings.log_path)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


# ---------------------------------------------------------------- defect 1: residue in memory.db
def test_forget_leaves_no_bytes_in_memory_db(make_sm, datadir):
    sm = make_sm("M1001", "2026-12-14")
    say(sm, "My favourite genre is mystery", "yes")
    sm.close()
    sm = make_sm("M1001", "2026-12-15")
    say(sm, "forget my favourite genre")
    raw = b"".join(p.read_bytes() for p in datadir.glob("memory.db*"))
    assert b"mystery" not in raw.lower()


# ---------------------------------------------------------------- defect 2: same-session wording
def test_forget_removes_statement_without_cue_words(make_sm, settings):
    sm = make_sm("M1001", "2026-12-14")
    say(sm, "I like mystery", "yes", "Show my loans", "forget my favourite genre")
    state = Path(settings.state_dir, "M1001.json").read_text(encoding="utf-8").lower()
    assert "mystery" not in state


# ---------------------------------------------------------------- defect 3: log leak
def test_log_never_contains_memory_values_even_under_tight_budget(make_sm, settings):
    sm = make_sm("M1001", "2026-12-14", context_budget=700)
    say(sm, "I like mystery", "yes", "My favourite author is Leela Thomas", "yes",
        "Show my loans", "How much do I owe?", "Reserve Monsoon Tales at North", "yes")
    text = Path(settings.log_path).read_text(encoding="utf-8")
    assert "Leela Thomas" not in text and "ystery" not in text
    cuts = [c for r in log_records(settings) if r["event"] == "budget" for c in r.get("cut", [])]
    assert cuts, "the tight budget should have cut something"
    assert all(c["item"].startswith("<") for c in cuts if c["section"] in ("stm_history", "ltm", "user_message"))


# ---------------------------------------------------------------- defect 4: budget covers the real prompt
def test_react_prompt_is_fully_counted_and_fits(make_sm, settings):
    sm = make_sm("M1001", "2026-12-14", context_budget=1500)
    say(sm, "Show my loans", "How much do I owe?", "Reserve Monsoon Tales at North")
    recs = [r for r in log_records(settings) if r["event"] == "budget" and r.get("purpose") == "react_step"]
    assert recs
    for r in recs:
        assert "tools" in r["per_section"] and "scratchpad" in r["per_section"] and "instructions" in r["per_section"]
        assert r["measured_fits"], r                       # what was SENT fits the budget
        assert abs(r["measured_prompt_tokens"] - r["prompt_tokens"]) <= r["overhead_reserved"]


# ---------------------------------------------------------------- defect 5: false duplicate
def test_second_identical_request_is_not_a_duplicate_but_double_yes_is(make_sm, datadir):
    sm = make_sm("M1001", "2026-12-14")
    say(sm, "pay 20 rupees", "yes", "pay 20 rupees", "yes")
    paid = sm.conn.execute("SELECT SUM(amount) FROM payments WHERE member_id='M1001'").fetchone()[0]
    assert paid == 40
    # same preview confirmed twice (crash after commit + retry) -> applied once
    p = sm.ex.call("pay_fine", {"amount": 5})
    a = sm.ex.execute_change("pay_fine", p["args"], True, idem_key=p["idempotency_key"], expected=p["data"])
    b = sm.ex.execute_change("pay_fine", p["args"], True, idem_key=p["idempotency_key"], expected=p["data"])
    assert a["ok"] and b["duplicate"]
    assert sm.conn.execute("SELECT SUM(amount) FROM payments WHERE member_id='M1001'").fetchone()[0] == 45


def test_duplicate_reply_does_not_restate_old_result_as_new():
    from servicemate.responder import action_done
    msg = action_done("pay_fine", {"amount": 20, "outstanding_after": 70}, duplicate=True)
    assert msg.startswith("That request was already completed earlier") and "nothing new was changed" in msg


def test_change_since_preview_is_not_applied(make_sm):
    a = make_sm("M1001", "2026-12-14")
    pa = a.ex.call("reserve_book", {"book_id": "B005", "branch": "South"})       # only copy -> ready
    b = make_sm("M1002", "2026-12-14")
    pb = b.ex.call("reserve_book", {"book_id": "B005", "branch": "South"})
    assert b.ex.execute_change("reserve_book", pb["args"], True, pb["idempotency_key"], pb["data"])["ok"]
    r = a.ex.execute_change("reserve_book", pa["args"], True, pa["idempotency_key"], pa["data"])
    assert not r["ok"] and r["error"] == "CHANGED_SINCE_PREVIEW" and "queue" in r["message"]


# ---------------------------------------------------------------- defect 6: LLM failure is visible
class _Fake400(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps({"error": {"message": "API key not valid. Please pass a valid API key."}}).encode()
        self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


def test_broken_endpoint_is_reported_not_silent(make_sm):
    srv = HTTPServer(("127.0.0.1", 0), _Fake400)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        sm = make_sm("M1001", "2026-12-14", provider="openai_compat", api_key="bad",
                     base_url=f"http://127.0.0.1:{srv.server_port}/v1", model="llama-3.1-8b-instant")
        assert sm.llm.status["ok"] is False and "API key not valid" in sm.llm.status["error"]
        r = sm.handle("How much do I owe?")
        assert "₹90" in r.reply                                   # member still gets a correct answer
        assert r.warnings and "NOT model results" in r.warnings[0]  # operator is told
        assert r.nlu["nlu_source"] == "rule_fallback_llm_error"
        assert sm.llm._json_supported is True                     # a key error must not switch JSON mode off
    finally:
        srv.shutdown()


# ---------------------------------------------------------------- defect 7: failure cases in the plan
def test_plan_contains_llm_and_concurrency_failures():
    root = Path(__file__).resolve().parent
    cases = json.loads((root / "test_cases.json").read_text(encoding="utf-8"))["cases"]
    cats = {c for case in cases for c in case["category"]}
    assert {"llm_failure", "concurrency"} <= cats and len(cases) >= 52


# ---------------------------------------------------------------- defect 8: guard ablation switch
def _bogus_reply(sm):
    sm.llm.mock_handlers["respond"] = lambda meta: "I have reserved it for you. The fee is ₹999."


def test_guard_replaces_bad_reply_and_ablation_shows_effect(make_sm, settings):
    sm = make_sm("M1001", "2026-12-15")
    _bogus_reply(sm)
    on = sm.handle("What is the cancellation fee?").reply
    assert "₹999" not in on and "₹10" in on
    sm2 = make_sm("M1001", "2026-12-15", use_guard=False)
    _bogus_reply(sm2)
    off = sm2.handle("What is the cancellation fee?").reply
    assert "₹999" in off
    results = [r["result"] for r in log_records(settings) if r["event"] == "guard"]
    assert "replaced" in results and "disabled_would_replace" in results


# ---------------------------------------------------------------- Windows: close() must release the DB files
def test_close_releases_database_files(make_sm, datadir):
    """On Windows an open SQLite file cannot be deleted, so every script that resets its
    data folder between cases (run_tests.py, compare_*.py, the app's reset button) relies on this."""
    import os
    sm = make_sm("M1001", "2026-12-14")
    say(sm, "How much do I owe?", "I like mystery", "yes")
    sm.close()
    sm.close()                                                  # idempotent
    if os.path.isdir("/proc/self/fd"):                          # Linux: nothing under the data folder is still open
        held = []
        for fd in os.listdir("/proc/self/fd"):
            try:
                t = os.readlink(f"/proc/self/fd/{fd}")
            except OSError:
                continue
            if t.startswith(str(datadir.resolve())) and (".db" in t):
                held.append(t)
        assert not held, held
    for p in list(datadir.glob("*.db")) + list(datadir.glob("*.db-*")):   # Windows: this raises WinError 32 if still open
        p.unlink()
    assert not list(datadir.glob("*.db"))


# ---------------------------------------------------------------- defects found in the real-model runs
def test_real_run_defects_duplicate_upcoming_rule_and_ids_from_db(make_sm):
    """Real gemma-4-26b runs (2026-12-09/10): MS6 repeated reservation not called a duplicate, CR8 rule
    answer without its upcoming change, RC3 model invented a reservation id ("R789")."""
    from servicemate.responder import policy_answer
    sm = make_sm()
    try:
        sm.handle("Reserve Monsoon Tales at North")
        sm.handle("yes")
        # MS6: the second request is answered from the database, without a new reservation
        dup = sm._existing_reservation({"title": "monsoon tales"})
        assert dup and dup["status"] in ("ready", "queued")
        assert "already" in sm.handle("Reserve Monsoon Tales at North").reply.lower()
        n = sm.conn.execute("SELECT COUNT(*) FROM reservations WHERE member_id='M1001' AND book_id='B003'").fetchone()[0]
        assert n == 1
        # RC3: the id to cancel comes from the database (exact or partial title), never from the model
        assert sm._reservation_id_by_title("Monsoon Tales") == dup["res_id"]
        assert sm._reservation_id_by_title("monsoon") == dup["res_id"]
        assert sm._reservation_id_by_title("Some Other Book") is None
    finally:
        sm.close()
    # CR1/CR8: a reply that leaves out an upcoming rule change gets the grounded sentence added
    data = {"session_date": "2026-12-20", "upcoming_changes": [
        {"rule_id": "HOLD_PICKUP_DAYS", "from": "2027-01-01", "old": 7, "new": 3, "unit": "days", "description": "x"}],
        "rules": [{"rule_id": "HOLD_PICKUP_DAYS", "value": 7, "unit": "days", "version": "v1", "valid_from": "2000-01-01",
                   "description": "Days a ready reservation is held for pickup"}]}
    template = policy_answer("how long will a reserved book be held for pickup?", data) or \
        "Note: from 2027-01-01 this changes to 3 days."
    from servicemate.agent import ServiceMate
    out = ServiceMate._keep_upcoming_changes("Held for 7 days.", template, data)
    assert "2027-01-01" in out and out.startswith("Held for 7 days.")
    assert ServiceMate._keep_upcoming_changes("7 days, 3 days from 2027-01-01", template, data) == "7 days, 3 days from 2027-01-01"
