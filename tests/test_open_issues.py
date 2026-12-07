"""Regression tests for open issues OI-01, OI-02 and OI-03 (report numbers must come from the log).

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


NLU_KEYS = ("n", "intent_acc", "slot_recall", "missing_detect_acc", "exact_frame_acc")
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
