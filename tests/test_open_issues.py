"""Regression tests for open issues OI-01 ... OI-11 (report numbers must come from the log).

Each test runs the real scripts in a subprocess with the log and results redirected to a
temporary folder, then checks that the numbers recomputed from the log by
eval/report_from_log.py are identical to what the scripts themselves report."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(args, tmp_path):
    env = {**os.environ, "SM_LOG_DIR": str(tmp_path / "logs"), "SM_RESULTS_DIR": str(tmp_path / "results"),
           "SM_DATA_DIR": str(tmp_path / "data"), "SM_PROVIDER": "mock", "SM_MODEL": "mock-rule-llm",
           # behave like a Windows pipe (legacy cp1252, no ₹ sign) on every OS, so a script that forgets
           # utf8_console() fails here too - this is exactly how the Windows failure looked
           "PYTHONIOENCODING": "cp1252"}
    p = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=600)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return p.stdout


def log_lines(tmp_path):
    return [json.loads(l) for l in (tmp_path / "logs" / "servicemate_log.jsonl").read_text(encoding="utf-8").splitlines()]


NLU_KEYS = ("n", "intent_acc", "slot_recall", "slot_precision", "slot_f1", "slot_wrong_or_extra",
            "missing_detect_acc", "exact_frame_acc")
CASES = ["MD1", "MD6", "MA1", "MA2", "OOS1", "MS1", "BR7", "CR2", "CR6"]


# ---------------------------------------------------------------- OI-01
def test_oi01_nlu_metrics_are_recomputed_from_the_log(tmp_path):
    run(["eval/run_tests.py", "--tag", "full", "--cases", *CASES], tmp_path)
    run(["eval/run_tests.py", "--tag", "nlu", "--nlu-only", "--repeat", "2", "--cases", *CASES], tmp_path)
    run(["eval/report_from_log.py", "--tags", "full", "nlu"], tmp_path)
    rep = json.loads((tmp_path / "results" / "log_report.json").read_text(encoding="utf-8"))
    for tag, n in (("full", len(CASES)), ("nlu", 2 * len(CASES))):
        summ = json.loads((tmp_path / "results" / f"{tag}_summary.json").read_text(encoding="utf-8"))
        for part in ("overall", "hard_cases", "easy_cases"):
            assert {k: summ[part][k] for k in NLU_KEYS} == rep[tag]["nlu"][part], (tag, part)
        assert rep[tag]["nlu"]["overall"]["n"] == n
    lines = log_lines(tmp_path)
    assert sum(1 for r in lines if r["event"] == "nlu_case") == 2 * len(CASES)
    cr = [r for r in lines if r["event"] == "case_result"]
    assert len(cr) == len(CASES) and all({"intent_ok", "slot_hits", "missing_ok", "exact", "hard"} <= set(r) for r in cr)


# ---------------------------------------------------------------- OI-02
def test_oi02_memory_and_budget_comparisons_are_in_the_log(tmp_path):
    run(["eval/compare_ltm.py"], tmp_path)
    run(["eval/compare_stm.py"], tmp_path)
    run(["eval/compare_budget.py"], tmp_path)
    run(["eval/report_from_log.py", "--evals"], tmp_path)
    ev = json.loads((tmp_path / "results" / "log_report.json").read_text(encoding="utf-8"))["_evaluations"]
    ltm = json.loads((tmp_path / "results" / "ltm_comparison.json").read_text(encoding="utf-8"))
    assert {r["ranking"]: {k: r[k] for k in ("hit@1", "hit@3", "MRR")} for r in ev["ltm_eval_summary"]} == ltm["retrieval"]
    assert len(ev["ltm_eval"]) == 2 * 8                                    # 8 queries x 2 rankings
    stm = json.loads((tmp_path / "results" / "stm_summary.json").read_text(encoding="utf-8"))
    assert [(r["strategy"], r["k"], r["sum_stm_tokens_all_turns"]) for r in ev["stm_eval"]] == \
           [(r["strategy"], r["k"], r["sum_stm_tokens_all_turns"]) for r in stm]
    bud = json.loads((tmp_path / "results" / "budget_comparison.json").read_text(encoding="utf-8"))
    assert [(r["strategy"], r["budget"], r["prompt_tokens"], r["keeps_cancel_fee_rule"]) for r in ev["budget_eval"]] == \
           [(r["strategy"], r["budget"], r["prompt_tokens"], r["keeps_cancel_fee_rule"]) for r in bud]
    # one run_id per comparison, so a report can cite it
    for kind in ("ltm_eval", "stm_eval", "budget_eval"):
        assert len({r["run_id"] for r in ev[kind]}) == 1


# ---------------------------------------------------------------- OI-03
def test_oi03_expected_vs_actual_for_every_check(tmp_path):
    run(["eval/run_tests.py", "--tag", "ev", "--cases", "CR1", "CR2", "CR3", "MS2", "RC1", "RC2", "RC3", "RC4"], tmp_path)
    out = run(["eval/report_from_log.py", "--tags", "ev", "--checks", "changing_rules"], tmp_path)
    assert "expected: contains any of" in out
    lines = [r for r in log_lines(tmp_path) if r["event"] == "case_result"]
    n_checks_plan = sum(len(r["checks"]) for r in lines)
    plan = {c["id"]: c for c in json.loads((ROOT / "tests" / "test_cases.json").read_text(encoding="utf-8"))["cases"]}
    assert n_checks_plan == sum(len(plan[r["case_id"]]["checks"]) for r in lines)   # every check, not only failures
    for r in lines:
        for ch in r["checks"]:
            assert {"expected", "actual", "ok", "target"} <= set(ch) and ch["actual"] is not None or ch["type"] == "mem"
    csv_rows = (tmp_path / "results" / "expected_vs_actual_ev_changing_rules.csv").read_text(encoding="utf-8").splitlines()
    assert len(csv_rows) > 1 and csv_rows[0].startswith("case,category,check")
    # reply checks log which expected phrase was found - never the reply text itself
    reply_actuals = [ch["actual"] for r in lines for ch in r["checks"] if ch["type"].startswith("reply")]
    assert all(a == "found none" or a.startswith("found [") for a in reply_actuals)


def report(tmp_path):
    return json.loads((tmp_path / "results" / "log_report.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- OI-04
def test_oi04_slot_precision_penalises_wrong_and_extra_slots():
    sys.path.insert(0, str(ROOT))
    from eval.run_tests import nlu_scores
    from eval.metrics import nlu_metrics
    exp = {"intents": ["reserve_book"], "slots": {"book_id": "B003", "branch": "North"}, "missing": []}
    frame = lambda slots: {"intents": [{"intent": "reserve_book", "slots": slots}], "missing": []}  # noqa: E731
    good = nlu_scores(exp, frame({"book_id": "B003", "title": "Monsoon Tales", "branch": "north"}))
    assert (good["slot_correct"], good["slot_pred"], good["exact"]) == (2, 2, True)     # title not double-counted
    extra = nlu_scores(exp, frame({"book_id": "B003", "branch": "North", "res_id": "R7001"}))
    assert (extra["slot_hits"], extra["slot_correct"], extra["slot_pred"], extra["exact"]) == (2, 2, 3, False)
    wrong = nlu_scores(exp, frame({"book_id": "B003", "branch": "South"}))
    assert (wrong["slot_hits"], wrong["slot_correct"], wrong["slot_wrong"]) == (1, 1, ["branch"])
    m = nlu_metrics([good, extra, wrong])
    assert m["slot_recall"] == round(5 / 6, 3) and m["slot_precision"] == round(5 / 7, 3)
    assert m["slot_f1"] == round(2 * (5 / 7) * (5 / 6) / (5 / 7 + 5 / 6), 3) and m["slot_wrong_or_extra"] == 2


# ---------------------------------------------------------------- OI-05, OI-10
def test_oi05_repeat_full_runs_consistency_and_generation_flags(tmp_path):
    run(["eval/run_tests.py", "--tag", "rep", "--repeat", "2", "--temp-respond", "0.7", "--max-tokens-nlu", "111",
         "--max-tokens-react", "222", "--max-tokens-respond", "333", "--categories", "multi_ask"], tmp_path)
    run(["eval/report_from_log.py", "--tags", "rep"], tmp_path)
    summ = json.loads((tmp_path / "results" / "rep_summary.json").read_text(encoding="utf-8"))
    rep = report(tmp_path)["rep"]
    assert summ["overall"]["n"] == 2 * 4                                          # MA1-MA4, two repeats
    assert summ["consistency"]["cases_repeated"] == 4 and summ["consistency"]["repeats"] == 2
    for k in ("frame_identical_pct", "outcome_identical_pct", "latency_sd_ms_mean"):
        assert summ["consistency"][k] == rep["consistency"][k], k              # same number from the log
    start = next(r for r in log_lines(tmp_path) if r["event"] == "run_start")
    st = start["settings"]
    assert (st["temp_respond"], st["max_tokens_nlu"], st["max_tokens_react"], st["max_tokens_respond"]) == (0.7, 111, 222, 333)
    # OI-10: reproducibility details at run start and session start
    assert {"python", "os", "packages", "git_commit"} <= set(start["env"])
    assert all("env" in r for r in log_lines(tmp_path) if r["event"] == "session_start")
    assert rep["env"]["python"] == start["env"]["python"]


# ---------------------------------------------------------------- OI-06
def test_oi06_prompt_comparison_runs_unmasked():
    sh = (ROOT / "scripts" / "run_all_experiments.sh").read_text(encoding="utf-8")
    for v in ("v1", "v2"):
        line = next(l for l in sh.splitlines() if f"--prompt {v}" in l)
        assert "--no-fast-path" in line and "--no-guard" in line


def test_oi06_guard_would_replace_rate_from_log(tmp_path):
    run(["eval/run_tests.py", "--tag", "raw", "--no-fast-path", "--no-guard", "--cases", "CR1", "CR2", "OOS1", "MA2"], tmp_path)
    run(["eval/report_from_log.py", "--tags", "raw", "--compare", "raw"], tmp_path)
    rep = report(tmp_path)["raw"]
    assert rep["guard_would_replace_rate"] is not None and "disabled_pass" in rep["guard"] or "disabled_would_replace" in rep["guard"]
    assert rep["pass_rate_by_category"]["changing_rules"] == 1.0 and rep["respond_calls"] > 0


# ---------------------------------------------------------------- OI-07
def test_oi07_isolated_sessions_are_separate_program_starts(tmp_path):
    run(["eval/run_tests.py", "--tag", "iso", "--isolate-sessions", "--cases", "RC", "CR7"], tmp_path)
    lines = log_lines(tmp_path)
    starts = [r for r in lines if r["event"] == "session_start"]
    assert len(starts) == 4 + 2 and all(r.get("process") == "isolated" for r in starts)
    assert len({r["pid"] for r in starts}) == len(starts)                        # one process per session
    seqs = [r["seq"] for r in lines if r["run_tag"] == "iso"]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)                 # one run, no seq clash
    res = [r for r in lines if r["event"] == "case_result"]
    assert all(r["passed"] and r["isolated"] for r in res), [(r["case_id"], r["checks"]) for r in res if not r["passed"]]


# ---------------------------------------------------------------- OI-08
def test_oi08_stm_comparison_uses_first_session_of_test_plan(tmp_path):
    run(["eval/compare_stm.py"], tmp_path)
    plan = {c["id"]: c for c in json.loads((ROOT / "tests" / "test_cases.json").read_text(encoding="utf-8"))["cases"]}
    lines = log_lines(tmp_path)
    start = next(r for r in lines if r["event"] == "run_start")
    assert start["session_source"].startswith("tests/test_cases.json RC1")    # member id itself is hashed in the log
    turns = [r for r in lines if r["event"] == "turn_start"]
    n_plan = len(plan["RC1"]["sessions"][0]["turns"])
    assert [r["session_date"] for r in turns[:n_plan]] == [plan["RC1"]["sessions"][0]["date"]] * n_plan
    ev = [r for r in lines if r["event"] == "stm_eval"]
    assert all(r["session_source"] == "RC1" and "reservation_id" in r["probes_kept"] for r in ev)
    assert next(r for r in ev if r["k"] == 50)["probes_forgotten"] == []          # full history keeps everything


# ---------------------------------------------------------------- OI-09
def test_oi09_state_changes_logged_turn_by_turn(tmp_path):
    run(["eval/run_tests.py", "--tag", "st", "--cases", "MD6", "MA4"], tmp_path)
    run(["eval/report_from_log.py", "--tags", "st", "--state", "MD6", "MA4"], tmp_path)
    ch = [r for r in log_lines(tmp_path) if r["event"] == "state_change" and r["case_id"] == "MD6"]
    assert [r["turn"] for r in ch] == [1, 2, 3]
    assert ch[0]["changed"]["task_status"] == {"before": None, "after": "collecting_slots"}
    assert ch[1]["changed"]["pending_action"] == {"before": None, "after": "reserve_book"}
    assert ch[2]["changed"]["pending_action"] == {"before": "reserve_book", "after": None}
    ma4 = [r for r in log_lines(tmp_path) if r["event"] == "state_change" and r["case_id"] == "MA4"]
    assert ma4[0]["changed"]["queued_intents"]["after"] == ["reserve_book"]
    csv_rows = (tmp_path / "results" / "state_changes_st.csv").read_text(encoding="utf-8").splitlines()
    assert len(csv_rows) == 1 + 6


def test_oi09_pending_memory_value_never_in_state_change(tmp_path):
    run(["eval/run_tests.py", "--tag", "pm", "--cases", "RC1"], tmp_path)
    ch = [r for r in log_lines(tmp_path) if r["event"] == "state_change"]
    first = ch[0]
    assert first["state"]["pending_memory"] == "favourite_genre"
    assert "mystery" not in json.dumps(ch).lower()


# ---------------------------------------------------------------- OI-11
def test_oi11_quality_sample_and_rater_agreement(tmp_path):
    import csv
    run(["eval/run_tests.py", "--tag", "q", "--cases", "MD1", "MA1", "MA2", "MS1", "CR1", "OOS1", "BR3"], tmp_path)
    out = run(["eval/sample_replies.py", "sample", "--tag", "q", "--n", "6", "--seed", "7"], tmp_path)
    assert "Sampled 6" in out
    sheets = [tmp_path / "results" / f"quality_sheet_q_rater{r}.csv" for r in "AB"]
    for i, p in enumerate(sheets):
        with p.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 6 and all(r["assistant_reply"] and r["user_message"] for r in rows)
        for j, r in enumerate(rows):
            for c in ("correctness", "groundedness", "helpfulness", "clarity"):
                r[c] = 5 if (i == 0 or j % 2) else 4
        with p.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    run(["eval/sample_replies.py", "score", *map(str, sheets)], tmp_path)
    summ = json.loads((tmp_path / "results" / "quality_rating_summary.json").read_text(encoding="utf-8"))
    c = summ["criteria"]["correctness"]
    assert (summ["n"], c["mean_rater_A"], c["mean_rater_B"], c["exact_agreement_pct"], c["within_1_agreement_pct"]) == \
           (6, 5, 4.5, 50.0, 100.0)
    assert any(r["event"] == "quality_eval" for r in log_lines(tmp_path))
    # same sample again with the same seed
    run(["eval/sample_replies.py", "sample", "--tag", "q", "--n", "6", "--seed", "7", "--raters", "C"], tmp_path)
    seqs = lambda p: [r["seq"] for r in csv.DictReader(p.open(encoding="utf-8-sig"))]  # noqa: E731
    assert seqs(sheets[0]) == seqs(tmp_path / "results" / "quality_sheet_q_raterC.csv")


def test_oi11_cohen_kappa():
    sys.path.insert(0, str(ROOT))
    from eval.sample_replies import cohen_kappa
    assert cohen_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0
    assert cohen_kappa([1, 1, 2, 2], [2, 2, 1, 1]) == -1.0
    assert cohen_kappa([3, 4, 5, 4], [3, 4, 4, 4], "quadratic") > cohen_kappa([3, 4, 5, 4], [3, 4, 4, 4])


# ---------------------------------------------------------------- OI-12: final runs never continue on fallbacks
def _fake_server(payload, status):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_oi12_daily_limit_stops_eval_runs_and_empty_reasoning_reply_is_a_failure():
    sys.path.insert(0, str(ROOT))
    import pytest
    from servicemate.config import get_settings
    from servicemate.llm import DailyLimitReached, make_client
    srv = _fake_server({"error": {"message": "Rate limit reached for model `openai/gpt-oss-20b` on tokens per day (TPD): "
                                             "Limit 200000, Used 199990"}}, 429)
    s = get_settings(provider="openai_compat", base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                     model="openai/gpt-oss-20b", api_key="x")
    s.stop_on_daily_limit = False      # independent of SM_STOP_ON_DAILY_LIMIT set by run_all_experiments.sh
    r = make_client(s).chat([{"role": "user", "content": "hi"}], "t")
    assert not r.ok and r.error.startswith("DAILY_LIMIT")          # app: visible failure, no long waiting
    s.stop_on_daily_limit = True
    with pytest.raises(DailyLimitReached):                           # evaluation: the run stops
        make_client(s).chat([{"role": "user", "content": "hi"}], "t")
    srv.shutdown()
    srv = _fake_server({"choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 300,
                                  "completion_tokens_details": {"reasoning_tokens": 300}}}, 200)
    s.base_url = f"http://127.0.0.1:{srv.server_port}/v1"
    r = make_client(s).chat([{"role": "user", "content": "hi"}], "t")
    assert not r.ok and r.error.startswith("EMPTY_REPLY") and r.reasoning_tokens == 300
    srv.shutdown()


def test_oi12_rejected_native_tool_call_is_recovered_as_the_models_json():
    sys.path.insert(0, str(ROOT))
    from servicemate.config import get_settings
    from servicemate.llm import make_client
    step = {"thought": "check", "action": "check_availability", "action_input": {"book_id": "B003"}}
    srv = _fake_server({"error": {"message": "Tool choice is none, but model called a tool", "code": "tool_use_failed",
                                  "failed_generation": json.dumps({"name": "assistant", "arguments": step})}}, 400)
    s = get_settings(provider="openai_compat", base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                     model="openai/gpt-oss-20b", api_key="x")
    c = make_client(s)
    r = c.chat([{"role": "user", "content": "plan"}], "react_step", json_mode=True)
    assert r.ok and json.loads(r.text) == step and r.finish_reason == "recovered_tool_call" and c.tool_call_retries == 1
    srv.shutdown()


def test_oi12_thinking_text_is_stripped_from_replies():
    sys.path.insert(0, str(ROOT))
    from servicemate.config import get_settings
    from servicemate.llm import make_client
    srv = _fake_server({"choices": [{"message": {"content": "<thought>* plan *\n```json{}```</thought>{\"intent\": \"reserve\"}"},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 26, "completion_tokens": 29, "total_tokens": 301}}, 200)
    s = get_settings(provider="openai_compat", base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                     model="gemma-4-31b-it", api_key="x")
    r = make_client(s).chat([{"role": "user", "content": "x"}], "nlu", json_mode=True)
    assert r.ok and json.loads(r.text) == {"intent": "reserve"} and r.reasoning_tokens == 301 - 26 - 29
    srv.shutdown()


def test_oi12_react_step_wrapped_in_a_list_is_repaired(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT))
    from servicemate.llm import extract_json
    out = extract_json('[{"thought": "t", "action": "check_availability", "action_input": {"book_id": "B006"}}]')
    assert isinstance(out, list)
    src = (ROOT / "servicemate" / "react.py").read_text(encoding="utf-8")
    assert src.count("unwrapped_single_item_list") == 2          # ReAct loop and baseline plan


def test_oi12_summary_uses_configured_token_limit_and_retries_are_configurable():
    src = (ROOT / "servicemate" / "agent.py").read_text(encoding="utf-8")
    assert "max_tokens=120" not in src and "max_tokens_summarize or self.s.max_tokens_respond" in src
    sys.path.insert(0, str(ROOT))
    from servicemate.config import get_settings
    from servicemate.llm import make_client
    calls = {"n": 0}
    srv = _fake_server({"error": {"message": "high demand"}}, 503)
    s = get_settings(provider="openai_compat", base_url=f"http://127.0.0.1:{srv.server_port}/v1", model="m", api_key="x")
    s.max_retries = 1
    r = make_client(s).chat([{"role": "user", "content": "x"}], "t")
    assert not r.ok and "503" in r.error
    srv.shutdown()


# ---------------------------------------------------------------- OI-12 (resumed runs)
def test_oi12_report_uses_only_the_latest_complete_run_of_a_tag(tmp_path):
    """An interrupted run of a tag (RESUME=1 re-runs it in the SAME log) must not be pooled with the
    finished run: tokens/turn, latency, errors and the monthly cost come from one complete run only."""
    run(["eval/run_tests.py", "--tag", "full", "--cases", "MD1", "MA1"], tmp_path)
    log = tmp_path / "logs" / "servicemate_log.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines()
    # make that first run look interrupted: drop its run_end and give it huge, failing model calls
    partial = []
    for l in lines:
        r = json.loads(l)
        if r["event"] == "run_end":
            continue
        if r["event"] == "llm_call":
            r.update(prompt_tokens=99999, total_tokens=99999, latency_ms=999999, ok=False)
        partial.append(json.dumps(r))
    log.write_text("\n".join(partial) + "\n", encoding="utf-8")
    partial_id = json.loads(partial[0])["run_id"]
    run(["eval/run_tests.py", "--tag", "full", "--cases", "MD1", "MA1"], tmp_path)      # the complete run
    complete_id = json.loads((tmp_path / "results" / "full_summary.json").read_text(encoding="utf-8"))["run_id"]
    assert complete_id != partial_id
    run(["eval/report_from_log.py", "--tags", "full", "--cost", "--before", "full", "--after", "full"], tmp_path)
    rep = json.loads((tmp_path / "results" / "log_report.json").read_text(encoding="utf-8"))["full"]
    assert rep["latest_run_id"] == complete_id and rep["run_ids"] == [complete_id]
    assert rep["run_complete"] is True and set(rep["run_ids_in_log_for_tag"]) == {partial_id, complete_id}
    assert rep["llm_errors"] == 0 and rep["tokens_per_turn"] < 99999
    complete_turns = sum(1 for l in log.read_text(encoding="utf-8").splitlines()
                         if json.loads(l)["event"] == "turn_end" and json.loads(l)["run_id"] == complete_id)
    assert rep["turns"] == complete_turns
    # the quality sample is drawn from the same complete run
    run(["eval/sample_replies.py", "sample", "--tag", "full", "--n", "3", "--seed", "1"], tmp_path)
    import csv
    with (tmp_path / "results" / "quality_sheet_full_raterA.csv").open(encoding="utf-8-sig") as f:
        assert {r["run_id"] for r in csv.DictReader(f)} == {complete_id}
