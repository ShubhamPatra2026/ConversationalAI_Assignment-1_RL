"""Run the fixed test plan (tests/test_cases.json) end-to-end.

Every case starts from a fresh copy of the seed database (except returning-
customer series), every session is a fresh program start. All LLM and tool
calls go to the shared JSONL log with run_tag=<tag> and case_id, so that
eval/report_from_log.py can recompute every number from the log.

Examples
  python eval/run_tests.py --tag mock_react                       # offline
  python eval/run_tests.py --tag groq8b_react --provider openai_compat --model llama-3.1-8b-instant
  python eval/run_tests.py --tag groq8b_baseline --agent baseline ...  (Task 3c)
  python eval/run_tests.py --tag v1_prompt --prompt v1 ...             (Task 2a)
  python eval/run_tests.py --tag zero --nlu zero_shot --nlu-only ...   (Task 2b)
  python eval/run_tests.py --tag nofast --no-fast-path ...             (Task 5b)
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from servicemate.agent import ServiceMate  # noqa: E402
from servicemate.config import RESULTS_DIR, get_settings  # noqa: E402
from servicemate.db import init_db, rows  # noqa: E402
from servicemate.llm import make_client  # noqa: E402
from servicemate.logger import JsonlLogger  # noqa: E402
from servicemate.fsutil import reset_dir  # noqa: E402
from servicemate.nlu import NLU  # noqa: E402
from servicemate.console import utf8_console  # noqa: E402

utf8_console()                 # ₹ must print on Windows consoles and pipes too

HARD = {"missing_details", "multi_ask"}


def load_cases(path: Path, ids: list[str] | None):
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data["cases"]
    if ids:
        cases = [c for c in cases if c["id"] in ids or c.get("series") in ids]
    return cases


def fresh_data_dir(run_dir: Path):
    reset_dir(run_dir)                       # Windows-safe (retries, clear error if a file is still open)
    shutil.copy(ROOT / "data" / "rules.json", run_dir / "rules.json")
    init_db(str(run_dir / "library.db"), reset=True).close()


def nlu_scores(expected: dict, frame: dict) -> dict:
    exp_i = sorted(expected.get("intents", []))
    got_i = sorted(i["intent"] for i in frame.get("intents", []))
    intent_ok = exp_i == got_i
    got_slots = {}
    for it in frame.get("intents", []):
        got_slots.update({k: v for k, v in it.get("slots", {}).items()})
    exp_s = expected.get("slots", {})
    def same(a, b):
        try:
            return float(a) == float(b)
        except (TypeError, ValueError):
            return str(a).lower() == str(b).lower()
    slot_hits = sum(1 for k, v in exp_s.items() if same(got_slots.get(k, ""), v))
    slot_total = len(exp_s)
    miss_ok = sorted(expected.get("missing", [])) == sorted(frame.get("missing", []))
    return {"intent_ok": intent_ok, "slot_hits": slot_hits, "slot_total": slot_total,
            "missing_ok": miss_ok, "exact": intent_ok and slot_hits == slot_total and miss_ok}


def run_checks(case, replies, run_dir: Path, settings) -> list[dict]:
    out = []
    conn = sqlite3.connect(run_dir / "library.db")
    mconn = sqlite3.connect(run_dir / "memory.db")
    for chk in case.get("checks", []):
        t = chk["type"]
        ok, got = False, None
        if t in ("reply", "reply_not"):
            si = chk.get("session", -1)
            sess = replies[si] if replies else []
            ti = chk.get("turn", -1)
            text = (sess[ti] if sess else "").lower()
            found = [a for a in chk["any"] if a.lower() in text]
            hit = bool(found)
            ok = hit if t == "reply" else not hit
            got = text[:160]
            target = f"reply session {si} turn {ti}"
            expected = ("contains any of " if t == "reply" else "contains none of ") + json.dumps(chk["any"], ensure_ascii=False)
            # actual = which expected phrases were found (not the reply text: the log stays free of personal text)
            actual = "found " + json.dumps(found, ensure_ascii=False) if found else "found none"
        elif t == "db":
            r = conn.execute(chk["sql"]).fetchone()
            got = r[0] if r else None
            ok = got == chk["equals"] or (isinstance(got, (int, float)) and isinstance(chk["equals"], (int, float)) and abs(got - chk["equals"]) < 1e-6)
            target, expected, actual = chk["sql"], chk["equals"], got
        elif t == "mem":
            r = mconn.execute("SELECT value FROM facts WHERE member_id=? AND key=? AND status='active'", (case["member"], chk["key"])).fetchone()
            got = r[0] if r else None
            ok = got == chk["equals"]
            target, expected = f"memory {chk['key']}", chk["equals"]
            actual = "absent" if got is None else ("same as expected" if ok else "a different value")
        elif t == "mem_absent_everywhere":
            v = chk["value"].lower()
            places = []
            if any(v in str(x).lower() for x in mconn.execute("SELECT key, value FROM facts WHERE member_id=?", (case["member"],))):
                places.append("facts")
            if any(v in str(x).lower() for x in mconn.execute("SELECT text FROM episodes WHERE member_id=?", (case["member"],))):
                places.append("episodes")
            for f in (run_dir / "state").glob(f"{case['member']}*.json"):
                if v in f.read_text(encoding="utf-8").lower():
                    places.append(f.name)
            got = places or "absent"
            ok = not places
            target, expected, actual = "memory store, episodes, saved state", "absent everywhere", got
        out.append({**chk, "ok": ok, "got": got, "target": target, "expected": expected, "actual": actual})
    conn.close()
    mconn.close()
    return out


def check_rows(checks: list[dict]) -> list[dict]:
    """Expected-vs-actual record of every check (passing AND failing) - Task 6 / OI-03."""
    return [{"n": i + 1, "type": ch["type"], "target": ch["target"], "expected": ch["expected"],
             "actual": ch["actual"], "ok": ch["ok"]} for i, ch in enumerate(checks)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="mock")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--base-url")
    ap.add_argument("--agent", choices=["react", "baseline"])
    ap.add_argument("--prompt", choices=["v1", "v2"])
    ap.add_argument("--nlu", choices=["zero_shot", "few_shot"])
    ap.add_argument("--temp-nlu", type=float)
    ap.add_argument("--temp-react", type=float)
    ap.add_argument("--no-fast-path", action="store_true")
    ap.add_argument("--no-guard", action="store_true", help="ablation: guard checks + logs but does not replace (Task 6)")
    ap.add_argument("--allow-llm-errors", action="store_true",
                    help="run even if the model endpoint health check fails (results will be fallback results)")
    ap.add_argument("--nlu-only", action="store_true", help="only run NLU on the first turn of each case (Task 2b/2d)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--sleep", type=float, default=0.0, help="pause between cases (rate limits on free tiers)")
    args = ap.parse_args()

    overrides = dict(provider=args.provider, model=args.model, base_url=args.base_url, agent_mode=args.agent,
                     system_prompt_version=args.prompt, nlu_strategy=args.nlu, temp_nlu=args.temp_nlu, temp_react=args.temp_react)
    if args.no_fast_path:
        overrides["use_fast_path"] = False
    if args.no_guard:
        overrides["use_guard"] = False
    base = get_settings(**overrides)
    if base.provider != "mock":
        # Reliability: never produce "LLM results" from a broken endpoint without noticing
        hc = make_client(base).health_check()
        if not hc["ok"]:
            print(f"\n!! Model endpoint check FAILED: {hc['error']}")
            print("   Fix SM_API_KEY / SM_BASE_URL / SM_MODEL in .env (or pass --allow-llm-errors to run anyway).")
            if not args.allow_llm_errors:
                sys.exit(2)
    run_dir = RESULTS_DIR / f"run_{args.tag}" / "data"
    logger = JsonlLogger(base.log_path, run_tag=args.tag)
    logger.log("run_start", argv=sys.argv[1:], settings=base.public_dict())
    cases = load_cases(ROOT / "tests" / "test_cases.json", args.cases)
    results = []

    if args.nlu_only:
        fresh_data_dir(run_dir)
        conn = init_db(str(run_dir / "library.db"))
        catalog = rows(conn.execute("SELECT book_id, title, author, genre FROM books"))
        for rep in range(args.repeat):
            llm = make_client(base, logger)
            nlu = NLU(llm, base, catalog, logger)
            for c in cases:
                logger.set_context(case_id=c["id"], repeat=rep)
                mark = len(llm.calls)
                t0 = time.perf_counter()
                frame = nlu.understand(c["sessions"][0]["turns"][0], known_slots={})
                sc = nlu_scores(c["nlu"], frame)
                calls = llm.calls[mark:]
                row = {"case": c["id"], "repeat": rep, "category": "|".join(c["category"]),
                       "hard": bool(HARD & set(c["category"])), **sc, "nlu_source": frame.get("nlu_source"),
                       "prompt_tokens": sum(x["prompt_tokens"] for x in calls),
                       "completion_tokens": sum(x["completion_tokens"] for x in calls),
                       "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
                results.append(row)
                # one log line per case and repeat, so every NLU number can be recomputed from the log (OI-01)
                logger.log("nlu_case", **{k: v for k, v in row.items() if k != "case"})
                if args.sleep:
                    time.sleep(args.sleep)
        conn.close()
    else:
        for c in cases:
            if not c.get("continue_series"):
                fresh_data_dir(run_dir)
            s = get_settings(**overrides)
            s.db_path = str(run_dir / "library.db")
            s.state_dir = str(run_dir / "state")
            s.fault_injection = c.get("faults", "")
            Path(s.state_dir).mkdir(parents=True, exist_ok=True)
            all_replies, first_frame, tok, lat, llm_calls, llm_err = [], None, 0, 0.0, 0, 0
            t0 = time.perf_counter()
            error = None
            sm = None
            try:
                for si, sess in enumerate(c["sessions"]):
                    member = sess.get("member", c["member"])          # a session may be another member (FL8)
                    prev_same = [x for x in c["sessions"][:si] if x.get("member", c["member"]) == member]
                    fresh = bool(prev_same) and prev_same[-1]["date"] != sess["date"]
                    sm = ServiceMate(member, sess["date"], s, logger=logger, case_id=c["id"], fresh_session=fresh)
                    sm.opening()
                    replies = []
                    for turn in sess["turns"]:
                        r = sm.handle(turn)
                        replies.append(r.reply)
                        if first_frame is None:
                            first_frame = r.nlu
                        tok += r.tokens["total"]
                        llm_calls += r.tokens["calls"]
                    llm_err += sm.llm.error_count          # failed model calls in this session
                    sm.close()
                    all_replies.append(replies)
            except Exception as e:  # a crash is a failed case, not a crashed run
                import traceback
                error = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            finally:
                if sm is not None:
                    sm.close()                     # idempotent; releases the DB files even after a crash
            lat = round((time.perf_counter() - t0) * 1000, 1)
            checks = run_checks(c, all_replies, run_dir, s) if not error else []
            sc = nlu_scores(c["nlu"], first_frame or {})
            passed = bool(checks) and all(ch["ok"] for ch in checks) and not error
            results.append({"case": c["id"], "category": "|".join(c["category"]), "hard": bool(HARD & set(c["category"])),
                            "passed": passed, "checks_ok": sum(ch["ok"] for ch in checks), "checks_total": len(checks),
                            **sc, "nlu_source": (first_frame or {}).get("nlu_source"), "llm_calls": llm_calls,
                            "llm_errors": llm_err,
                            "tokens": tok, "latency_ms": lat, "error": error,
                            "checks": json.dumps(check_rows(checks), ensure_ascii=False, default=str),
                            "failed_checks": json.dumps([r for r in check_rows(checks) if not r["ok"]], ensure_ascii=False, default=str)})
            # everything needed for Tasks 2(b), 3, 6 is in this one log line (OI-01, OI-03).
            # Expected values come from the fixed test plan (tests/test_cases.json), not from a member's
            # conversation, and reply checks log only which expected phrase was found (never the reply text),
            # so the last session's memory-value masking is switched off for this line.
            logger.redact_terms = None
            logger.log("case_result", case_id=c["id"], passed=passed, checks_ok=sum(ch["ok"] for ch in checks),
                       checks_total=len(checks), tokens=tok, llm_calls=llm_calls, llm_errors=llm_err,
                       latency_ms=lat, error=error, category="|".join(c["category"]),
                       hard=bool(HARD & set(c["category"])), nlu_source=(first_frame or {}).get("nlu_source"),
                       **sc, checks=check_rows(checks))
            print(f"{'PASS' if passed else 'FAIL'} {c['id']:5s} {c['category']} tokens={tok} calls={llm_calls}"
                  + ("" if passed else f"  -> {[ (ch.get('type'), ch.get('got')) for ch in checks if not ch['ok']] or error}"))
            if args.sleep:
                time.sleep(args.sleep)

    out_csv = RESULTS_DIR / f"{args.tag}_cases.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    summary = summarize(results, args.nlu_only)
    summary.update({"tag": args.tag, "run_id": logger.run_id, "model": base.model if base.provider != "mock" else "mock-rule-llm",
                    "settings": base.public_dict()})
    (RESULTS_DIR / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.log("run_end", summary={k: v for k, v in summary.items() if k != "settings"})
    print(json.dumps({k: v for k, v in summary.items() if k != "settings"}, indent=2))
    errs = summary["overall"].get("llm_errors", 0)
    injected = sum(1 for c in cases if "llm:" in c.get("faults", ""))
    if errs and base.provider != "mock":
        print(f"\n!! WARNING: {errs} model call(s) failed during this run ({injected} case(s) inject LLM faults on purpose). "
              "Check the log (event=llm_call, ok=false) before using these numbers.")
    print(f"\nWrote {out_csv} and {RESULTS_DIR / (args.tag + '_summary.json')}  (run_id={logger.run_id})")


def summarize(results: list[dict], nlu_only: bool) -> dict:
    def agg(rs):
        n = len(rs) or 1
        st = sum(r["slot_total"] for r in rs) or 1
        d = {"n": len(rs), "intent_acc": round(sum(r["intent_ok"] for r in rs) / n, 3),
             "slot_recall": round(sum(r["slot_hits"] for r in rs) / st, 3),
             "missing_detect_acc": round(sum(r["missing_ok"] for r in rs) / n, 3),
             "exact_frame_acc": round(sum(r["exact"] for r in rs) / n, 3)}
        if not nlu_only:
            d["task_pass_rate"] = round(sum(r["passed"] for r in rs) / n, 3)
            d["llm_errors"] = sum(r.get("llm_errors", 0) for r in rs)
            d["mean_tokens"] = round(sum(r["tokens"] for r in rs) / n, 1)
            d["mean_llm_calls"] = round(sum(r["llm_calls"] for r in rs) / n, 2)
            d["mean_latency_ms"] = round(sum(r["latency_ms"] for r in rs) / n, 1)
        else:
            d["mean_prompt_tokens"] = round(sum(r["prompt_tokens"] for r in rs) / n, 1)
            d["mean_latency_ms"] = round(sum(r["latency_ms"] for r in rs) / n, 1)
        src = {}
        for r in rs:
            src[r["nlu_source"]] = src.get(r["nlu_source"], 0) + 1
        d["nlu_source"] = src
        return d

    cats = sorted({c for r in results for c in r["category"].split("|")})
    return {"overall": agg(results), "hard_cases": agg([r for r in results if r["hard"]]),
            "easy_cases": agg([r for r in results if not r["hard"]]),
            "by_category": {c: agg([r for r in results if c in r["category"].split("|")]) for c in cats}}


if __name__ == "__main__":
    main()
