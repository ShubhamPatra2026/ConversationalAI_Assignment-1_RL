"""Compute report numbers FROM THE LOG (Tasks 1d, 2, 3, 5, 7).

  python eval/report_from_log.py                              # all run tags
  python eval/report_from_log.py --tags groq8b_react groq70b_react
  python eval/report_from_log.py --cost --before mock_nofast --after mock_react \
         --conversations-per-day 400 --turns-per-conversation 6 --price-model llama-3.1-8b-instant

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


def load(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def p95(xs):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(0.95 * len(xs)))] if xs else 0


def summarize_tag(recs):
    llm = [r for r in recs if r["event"] == "llm_call"]
    tools = [r for r in recs if r["event"] == "tool_call"]
    turns = [r for r in recs if r["event"] == "turn_end"]
    cases = [r for r in recs if r["event"] == "case_result"]
    by_purpose = defaultdict(list)
    for r in llm:
        by_purpose[r["purpose"].split("_")[0] if r["purpose"].startswith("respond") else r["purpose"]].append(r)
    out = {
        "run_ids": sorted({r["run_id"] for r in recs}),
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
        "react_stop_reasons": dict(Counter(r.get("stop_reason") for r in recs if r["event"] == "agent_outcome")),
        "refusals_out_of_scope": sum(1 for r in recs if r["event"] == "refusal"),
        "budget_cuts": sum(len(r.get("cut", [])) for r in recs if r["event"] == "budget"),
    }
    if cases:
        out["cases"] = len(cases)
        out["case_pass_rate"] = round(sum(c["passed"] for c in cases) / len(cases), 3)
        out["failed_cases"] = [c["case_id"] for c in cases if not c["passed"]]
    return out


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
    a = ap.parse_args()
    recs = list(load(a.log))
    by_tag = defaultdict(list)
    for r in recs:
        by_tag[r.get("run_tag", "?")].append(r)
    tags = a.tags or sorted(by_tag)
    report = {t: summarize_tag(by_tag[t]) for t in tags if t in by_tag}
    for t, s in report.items():
        print(f"\n=== run_tag={t}  run_ids={s['run_ids']}  models={s['models']}")
        for k, v in s.items():
            if k not in ("run_ids", "models"):
                print(f"  {k}: {v}")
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
