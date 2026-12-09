"""Compute report numbers FROM THE LOG (Tasks 1d, 2, 3, 5, 7).

  python eval/report_from_log.py                              # all run tags
  python eval/report_from_log.py --tags groq8b_react groq70b_react
  python eval/report_from_log.py --cost --before mock_nofast --after mock_react \
         --conversations-per-day 400 --turns-per-conversation 6 --price-model llama-3.1-8b-instant
  python eval/report_from_log.py --compare final_react model_b       # Task 5a side by side
  python eval/report_from_log.py --compare prompt_v1_raw prompt_v2_raw  # Task 2a (fast path + guard off)
  python eval/report_from_log.py --state MD6 MA4 --tags final_react  # Task 4a: state change per turn

Every figure printed carries the run_id(s) it came from, so it can be traced
back to log lines (`grep '"run_id": "<id>"' logs/servicemate_log.jsonl`).
"""
import argparse
import json
import statistics as stats
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from servicemate.config import PRICES_PER_M, RESULTS_DIR, get_settings  # noqa: E402
from servicemate.console import utf8_console  # noqa: E402
from eval.metrics import consistency, nlu_metrics  # noqa: E402  (same definitions as run_tests.py)

utf8_console()                 # ₹ must print on Windows consoles and pipes too


def load(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def p95(xs):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(0.95 * len(xs)))] if xs else 0


def summarize_tag(recs):
    # Every number of a tag comes from ONE run: the latest complete run of the tag (OI-12 / RESUME=1:
    # an interrupted run of the same tag stays in the log and must not be pooled with the final one).
    all_run_ids = sorted({r["run_id"] for r in recs})
    chosen = select_run(recs)
    if chosen:
        recs = [r for r in recs if r["run_id"] == chosen]
    llm = [r for r in recs if r["event"] == "llm_call"]
    tools = [r for r in recs if r["event"] == "tool_call"]
    turns = [r for r in recs if r["event"] == "turn_end"]
    cases = [r for r in recs if r["event"] == "case_result"]
    by_purpose = defaultdict(list)
    for r in llm:
        by_purpose[r["purpose"].split("_")[0] if r["purpose"].startswith("respond") else r["purpose"]].append(r)
    out = {
        "run_ids": sorted({r["run_id"] for r in recs}),
        "run_ids_in_log_for_tag": all_run_ids,
        "run_complete": bool(chosen) and any(r["event"] == "run_end" for r in recs),
        "models": sorted({r["model"] for r in llm}),
        "turns": len(turns),
        "llm_calls": len(llm),
        "llm_calls_per_turn": round(len(llm) / max(1, len(turns)), 3),
        "prompt_tokens": sum(r["prompt_tokens"] for r in llm),
        "completion_tokens": sum(r["completion_tokens"] for r in llm),
        "tokens_per_turn": round(sum(r["total_tokens"] for r in llm) / max(1, len(turns)), 1),
        "llm_latency_ms_mean": round(stats.mean([r["latency_ms"] for r in llm]), 1) if llm else 0,
        "llm_latency_ms_p95": p95([r["latency_ms"] for r in llm]),
        "turn_latency_ms_mean": round(stats.mean([r["latency_ms"] for r in turns]), 1) if turns else 0,
        "turn_latency_ms_p95": p95([r["latency_ms"] for r in turns]),
        "cost_usd_logged": round(sum(r.get("cost_usd", 0) for r in llm), 6),
        "llm_errors": sum(1 for r in llm if not r.get("ok", True)),
        "by_purpose": {p: {"calls": len(v), "prompt": sum(x["prompt_tokens"] for x in v),
                           "completion": sum(x["completion_tokens"] for x in v)} for p, v in sorted(by_purpose.items())},
        "tool_calls": len(tools),
        "tool_fail": dict(Counter(f"{r['tool']}:{r['error']}" for r in tools if not r.get("ok"))),
        "duplicates_blocked": sum(1 for r in tools if r.get("duplicate")),
        "retries": sum(1 for r in recs if r["event"] == "tool_retry"),
        "nlu_source": dict(Counter(r.get("stage") for r in recs if r["event"] == "nlu_check" and "intents" in r)),
        "guard": dict(Counter(r.get("result") for r in recs if r["event"] == "guard")),
        # share of LLM-written replies the guard rejected (replaced) or would reject (--no-guard run) - Task 2a/6
        "guard_would_replace_rate": _rate(recs, "guard", lambda r: r.get("result") in ("replaced", "disabled_would_replace"),
                                          lambda r: r.get("result") in ("pass", "replaced", "disabled_pass", "disabled_would_replace")),
        "respond_calls": len([r for r in llm if r["purpose"].startswith("respond")]),
        "respond_completion_tokens_mean": round(stats.mean([r["completion_tokens"] for r in llm if r["purpose"].startswith("respond")]), 1)
        if any(r["purpose"].startswith("respond") for r in llm) else 0,
        "react_steps_mean": round(stats.mean([r.get("steps", 0) for r in recs if r["event"] == "agent_outcome"]), 2)
        if any(r["event"] == "agent_outcome" for r in recs) else 0,
        "react_status": dict(Counter(r.get("status") for r in recs if r["event"] == "agent_outcome")),
        "react_stop_reasons": dict(Counter(r.get("stop_reason") for r in recs if r["event"] == "agent_outcome")),
        "refusals_out_of_scope": sum(1 for r in recs if r["event"] == "refusal"),
        "budget_cuts": sum(len(r.get("cut", [])) for r in recs if r["event"] == "budget"),
    }
    # case-level numbers come from the same run as everything above
    latest = chosen or _latest_run(recs, ("case_result", "nlu_case"))
    cases = [r for r in cases if r["run_id"] == latest]
    if cases:
        out["latest_run_id"] = latest
        out["cases"] = len(cases)
        out["case_pass_rate"] = round(sum(c["passed"] for c in cases) / len(cases), 3)
        out["failed_cases"] = sorted({c["case_id"] for c in cases if not c["passed"]})
        out["case_latency_ms_mean"] = round(stats.mean(c["latency_ms"] for c in cases), 1)
        out["case_latency_ms_p95"] = p95([c["latency_ms"] for c in cases])
        cats = sorted({x for c in cases for x in (c.get("category") or "").split("|") if x})
        out["pass_rate_by_category"] = {k: round(sum(c["passed"] for c in cases if k in c["category"].split("|")) /
                                                 sum(1 for c in cases if k in c["category"].split("|")), 3) for k in cats}
        out["isolated_sessions"] = all(c.get("isolated") for c in cases)
    # NLU metrics (Task 2b) recomputed from the log - OI-01
    rows = [r for r in recs if r["event"] in ("case_result", "nlu_case") and r["run_id"] == latest and "intent_ok" in r]
    if rows:
        out["latest_run_id"] = latest
        out["nlu"] = {"overall": nlu_metrics(rows),
                      "hard_cases": nlu_metrics([r for r in rows if r.get("hard")]),
                      "easy_cases": nlu_metrics([r for r in rows if not r.get("hard")])}
        cons = consistency(rows)                 # agreement across --repeat (Task 2d, OI-05)
        if cons:
            out["consistency"] = cons
    if latest:
        start = next((r for r in recs if r["event"] == "run_start" and r["run_id"] == latest), None)
        if start and start.get("env"):
            out["env"] = start["env"]            # versions + git commit (OI-10)
    return out


def _rate(recs, event, hit, counted):
    rs = [r for r in recs if r["event"] == event and counted(r)]
    return round(sum(1 for r in rs if hit(r)) / len(rs), 3) if rs else None


def select_run(recs) -> str | None:
    """The run of a tag that the report uses: the latest run that finished (run_end, no run_aborted);
    if none finished, the latest run with test-case results (marked run_complete=False in the report).
    None for tags without test-case runs (app sessions, demo scripts that start one process per
    session): their records are used as they are."""
    aborted = {r["run_id"] for r in recs if r["event"] == "run_aborted"}
    done = [r["run_id"] for r in recs if r["event"] == "run_end" and r["run_id"] not in aborted]
    if done:
        return done[-1]
    return _latest_run(recs, ("case_result", "nlu_case"))


def _latest_run(recs, events) -> str | None:
    last = None
    for r in recs:
        if r["event"] in events:
            last = r["run_id"]
    return last


def expected_vs_actual(recs, category: str | None) -> list[dict]:
    """Every check (passing and failing) of the reported run, from case_result events - OI-03."""
    latest = select_run(recs) or _latest_run(recs, ("case_result",))
    out = []
    for r in recs:
        if r["event"] != "case_result" or r["run_id"] != latest:
            continue
        if category and category not in (r.get("category") or "").split("|"):
            continue
        for ch in r.get("checks") or []:
            out.append({"case": r["case_id"], "category": r.get("category"), "check": ch["n"], "type": ch["type"],
                        "target": ch["target"], "expected": ch["expected"], "actual": ch["actual"], "ok": ch["ok"],
                        "run_id": r["run_id"]})
    return out


def evaluations(recs) -> dict:
    """Results of eval/compare_ltm.py, compare_stm.py, compare_budget.py - OI-02.
    For each kind, the latest run_id is used."""
    out = {}
    for kind in ("ltm_eval_summary", "ltm_eval", "stm_eval", "budget_eval"):
        latest = _latest_run(recs, (kind,))
        rows = [{k: v for k, v in r.items() if k not in ("ts", "seq", "event", "run_tag")}
                for r in recs if r["event"] == kind and r["run_id"] == latest]
        if rows:
            out[kind] = rows
    return out


def state_changes(recs, case_ids: list[str]) -> list[dict]:
    """Turn-by-turn conversation-state changes of the latest run (state_change events) - Task 4a, OI-09."""
    latest = select_run(recs) or _latest_run(recs, ("state_change",))
    out = []
    for r in recs:
        if r["event"] == "state_change" and r["run_id"] == latest and (not case_ids or r.get("case_id") in case_ids):
            if r.get("repeat", 0) not in (0, None):
                continue
            out.append({"case": r.get("case_id"), "session_date": r.get("session_date"), "turn": r["turn"],
                        "changed": "; ".join(f"{k}: {json.dumps(v['before'], ensure_ascii=False)} -> "
                                             f"{json.dumps(v['after'], ensure_ascii=False)}" for k, v in r["changed"].items())
                        or "(no change)", "run_id": r["run_id"], "seq": r["seq"]})
    return out


COMPARE_ROWS = [("case_pass_rate", "task pass rate"), ("nlu.overall.intent_acc", "intent accuracy"),
                ("nlu.overall.slot_f1", "slot F1"), ("case_latency_ms_mean", "case latency mean (ms)"),
                ("case_latency_ms_p95", "case latency p95 (ms)"), ("turn_latency_ms_mean", "turn latency mean (ms)"),
                ("turn_latency_ms_p95", "turn latency p95 (ms)"), ("tokens_per_turn", "tokens per turn"),
                ("llm_calls_per_turn", "LLM calls per turn"), ("cost_per_turn_usd", "cost per turn (USD, logged)"),
                ("guard_would_replace_rate", "guard would-replace rate"), ("refusals_out_of_scope", "out-of-scope refusals"),
                ("pass_rate_by_category.changing_rules", "pass rate: changing_rules"),
                ("pass_rate_by_category.out_of_scope", "pass rate: out_of_scope"),
                ("pass_rate_by_category.multi_step", "pass rate: multi_step"),
                ("respond_completion_tokens_mean", "reply tokens (mean completion)"), ("llm_errors", "failed model calls")]


def _get(d, path):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def compare(report: dict, tags: list[str]) -> list[dict]:
    rows = []
    for key, label in COMPARE_ROWS:
        rows.append({"metric": label, **{t: _get(report[t], key) for t in tags}})
    rows.append({"metric": "run_id", **{t: report[t].get("latest_run_id") for t in tags}})
    rows.append({"metric": "model", **{t: ",".join(report[t]["models"]) for t in tags}})
    return rows


def monthly_cost(summary, conv_per_day, turns_per_conv, price_model, days=30):
    pin, pout = PRICES_PER_M.get(price_model, (0, 0))
    turns = max(1, summary["turns"])
    p_turn = summary["prompt_tokens"] / turns
    c_turn = summary["completion_tokens"] / turns
    monthly_turns = conv_per_day * turns_per_conv * days
    cost = monthly_turns * (p_turn * pin + c_turn * pout) / 1e6
    return {"price_model": price_model, "price_in_per_M": pin, "price_out_per_M": pout,
            "prompt_tokens_per_turn": round(p_turn, 1), "completion_tokens_per_turn": round(c_turn, 1),
            "monthly_turns": monthly_turns, "monthly_cost_usd": round(cost, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=get_settings().log_path)
    ap.add_argument("--tags", nargs="*")
    ap.add_argument("--cost", action="store_true")
    ap.add_argument("--before")
    ap.add_argument("--after")
    ap.add_argument("--conversations-per-day", type=int, default=400)
    ap.add_argument("--turns-per-conversation", type=int, default=6)
    ap.add_argument("--price-model", default="llama-3.1-8b-instant")
    ap.add_argument("--checks", nargs="?", const="", default=None, metavar="CATEGORY",
                    help="print expected vs actual for every check of the latest run of each tag "
                         "(optionally only one category, e.g. changing_rules)")
    ap.add_argument("--evals", action="store_true", help="print the memory / budget comparison results (Task 4)")
    ap.add_argument("--compare", nargs="+", metavar="TAG", help="side-by-side table of two or more run tags (Tasks 2a, 5a, 5b)")
    ap.add_argument("--state", nargs="*", metavar="CASE", help="turn-by-turn state changes for these cases (Task 4a)")
    a = ap.parse_args()
    recs = list(load(a.log))
    by_tag = defaultdict(list)
    for r in recs:
        by_tag[r.get("run_tag", "?")].append(r)
    tags = a.tags or sorted(by_tag)
    for t in (a.compare or []):
        if t not in by_tag:
            sys.exit(f"--compare: run tag '{t}' is not in the log")
        if t not in tags:
            tags.append(t)
    report = {t: summarize_tag(by_tag[t]) for t in tags if t in by_tag}
    for t in report:
        report[t]["cost_per_turn_usd"] = round(report[t]["cost_usd_logged"] / max(1, report[t]["turns"]), 7)
    for t, s in report.items():
        print(f"\n=== run_tag={t}  run_ids={s['run_ids']}  models={s['models']}")
        if len(s.get("run_ids_in_log_for_tag", [])) > 1:
            print(f"  (log holds {len(s['run_ids_in_log_for_tag'])} runs of this tag; numbers below are from run "
                  f"{s.get('latest_run_id')} only)")
        if s.get("latest_run_id") and not s.get("run_complete"):
            print("  !! WARNING: no complete run of this tag in the log (no run_end) - numbers are from an UNFINISHED run")
        for k, v in s.items():
            if k not in ("run_ids", "models", "run_ids_in_log_for_tag"):
                print(f"  {k}: {v}")
    if a.checks is not None:
        import csv as _csv
        for t in [k for k in report if not k.startswith("_")]:
            rows = expected_vs_actual(by_tag[t], a.checks or None)
            report[t]["expected_vs_actual"] = rows
            print(f"\n=== Expected vs actual - run_tag={t}" + (f", category={a.checks}" if a.checks else ""))
            for r in rows:
                print(f"  {'OK  ' if r['ok'] else 'FAIL'} {r['case']:5s} #{r['check']} {r['type']:<9} "
                      f"expected: {str(r['expected'])[:60]:<60}  actual: {str(r['actual'])[:40]}")
            if rows:
                fp = RESULTS_DIR / f"expected_vs_actual_{t}{'_' + a.checks if a.checks else ''}.csv"
                with fp.open("w", newline="", encoding="utf-8") as f:
                    w = _csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                print(f"  -> {fp}")
    if a.compare:
        import csv as _csv
        rows = compare(report, a.compare)
        report["_compare"] = rows
        print("\n=== Comparison (from the log): " + " vs ".join(a.compare))
        w0 = max(len(r["metric"]) for r in rows)
        print("  " + "metric".ljust(w0) + "".join(f"  {t:>18}" for t in a.compare))
        for r in rows:
            print("  " + r["metric"].ljust(w0) + "".join(f"  {str(r[t]):>18}" for t in a.compare))
        fp = RESULTS_DIR / f"compare_{'_vs_'.join(a.compare)}.csv"
        with fp.open("w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"  -> {fp}")
    if a.state is not None:
        import csv as _csv
        for t in [k for k in report if not k.startswith("_")]:
            rows = state_changes(by_tag[t], a.state)
            report[t]["state_changes"] = rows
            print(f"\n=== State changes per turn - run_tag={t}" + (f", cases={a.state}" if a.state else ""))
            for r in rows:
                print(f"  {r['case']:5s} {r['session_date']} turn {r['turn']}: {r['changed']}")
            if rows:
                fp = RESULTS_DIR / f"state_changes_{t}.csv"
                with fp.open("w", newline="", encoding="utf-8") as f:
                    w = _csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                print(f"  -> {fp}")
    ev = evaluations(recs)
    if ev:
        report["_evaluations"] = ev
    if a.evals:
        print("\n=== Memory / budget comparisons (from the log)")
        for r in ev.get("ltm_eval_summary", []):
            print(f"  LTM ranking={r['ranking']:<8} hit@1={r['hit@1']} hit@3={r['hit@3']} MRR={r['MRR']}  (run_id={r['run_id']})")
        for r in ev.get("stm_eval", []):
            print(f"  STM {r['strategy']:<15} k={r['k']:<3} final_tokens={r['final_stm_tokens']:<5} "
                  f"sum_tokens={r['sum_stm_tokens_all_turns']:<6} kept={r['probes_kept']}  (run_id={r['run_id']})")
        for r in ev.get("budget_eval", []):
            print(f"  BUDGET {r['strategy']:<8} {r['budget']:>5}: prompt={r['prompt_tokens']:<5} fits={r['fits']} "
                  f"fee_rule={r['keeps_cancel_fee_rule']} memory={r['keeps_top_memory']} hist_lines={r['history_turn_lines_kept']} cuts={r['n_cut']}")
    if a.cost:
        tb, ta = a.before or tags[0], a.after or tags[-1]
        cb = monthly_cost(report[tb], a.conversations_per_day, a.turns_per_conversation, a.price_model)
        ca = monthly_cost(report[ta], a.conversations_per_day, a.turns_per_conversation, a.price_model)
        report["_monthly_cost"] = {"assumptions": {"conversations_per_day": a.conversations_per_day,
                                                   "turns_per_conversation": a.turns_per_conversation, "days": 30,
                                                   "price_model": a.price_model},
                                   "before": {"tag": tb, **cb}, "after": {"tag": ta, **ca},
                                   "saving_pct": round(100 * (1 - ca["monthly_cost_usd"] / cb["monthly_cost_usd"]), 1) if cb["monthly_cost_usd"] else None}
        print("\n=== Monthly cost estimate (from measured tokens per turn)")
        print(json.dumps(report["_monthly_cost"], indent=2))
    p = RESULTS_DIR / "log_report.json"
    p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {p}")


if __name__ == "__main__":
    main()
