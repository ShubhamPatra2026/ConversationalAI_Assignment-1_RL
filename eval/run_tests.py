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
  python eval/run_tests.py --tag react_t03 --temp-react 0.3 --repeat 2 --categories multi_step business_rule  (Task 2d)
  python eval/run_tests.py --tag final_react --isolate-sessions        (every session = its own program start, Task 4c)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from servicemate.agent import ServiceMate  # noqa: E402
from servicemate.config import RESULTS_DIR, get_settings  # noqa: E402
from servicemate.db import init_db, rows  # noqa: E402
from servicemate.llm import DailyLimitReached, make_client  # noqa: E402
from servicemate.logger import JsonlLogger  # noqa: E402
from servicemate.fsutil import reset_dir  # noqa: E402
from servicemate.nlu import NLU  # noqa: E402
from servicemate.console import utf8_console  # noqa: E402
from servicemate.repro import env_info  # noqa: E402
from eval.metrics import consistency, nlu_metrics, signature  # noqa: E402

utf8_console()                 # ₹ must print on Windows consoles and pipes too

HARD = {"missing_details", "multi_ask"}


def load_cases(path: Path, ids: list[str] | None, categories: list[str] | None = None):
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data["cases"]
    if ids:
        cases = [c for c in cases if c["id"] in ids or c.get("series") in ids]
    if categories:
        cases = [c for c in cases if set(categories) & set(c["category"])]
    return cases


def fresh_data_dir(run_dir: Path):
    reset_dir(run_dir)                       # Windows-safe (retries, clear error if a file is still open)
    shutil.copy(ROOT / "data" / "rules.json", run_dir / "rules.json")
    init_db(str(run_dir / "library.db"), reset=True).close()


def _same(a, b):
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a).strip().lower() == str(b).strip().lower()


def predicted_slots(frame: dict) -> dict:
    """All slots the model filled, over all intents of the first turn. `title` is the display name the
    NLU attaches after resolving a book to its catalogue id; when a book_id is present the title carries
    no extra information, so it is not scored separately (otherwise every correct book would count twice)."""
    got = {}
    for it in frame.get("intents", []):
        got.update({k: v for k, v in it.get("slots", {}).items() if v not in (None, "", [], {})})
    if "book_id" in got:
        got.pop("title", None)
    return got


def nlu_scores(expected: dict, frame: dict) -> dict:
    """Per-case NLU scores. Recall: expected slots found with the right value. Precision (OI-04):
    predicted slots that are expected and right; a wrong value or an extra detail lowers it."""
    exp_i = sorted(expected.get("intents", []))
    got_i = sorted(i["intent"] for i in frame.get("intents", []))
    intent_ok = exp_i == got_i
    got_slots = predicted_slots(frame)
    exp_s = expected.get("slots", {})
    slot_hits = sum(1 for k, v in exp_s.items() if k in got_slots and _same(got_slots[k], v))
    slot_correct = sum(1 for k, v in got_slots.items() if k in exp_s and _same(v, exp_s[k]))
    slot_total, slot_pred = len(exp_s), len(got_slots)
    miss_ok = sorted(expected.get("missing", [])) == sorted(frame.get("missing", []))
    return {"intent_ok": intent_ok, "slot_hits": slot_hits, "slot_total": slot_total,
            "slot_correct": slot_correct, "slot_pred": slot_pred,
            "slot_wrong": sorted(k for k in got_slots if k not in exp_s or not _same(got_slots[k], exp_s[k])),
            "missing_ok": miss_ok,
            "exact": intent_ok and slot_hits == slot_total and slot_correct == slot_pred and miss_ok}


def frame_signature(frame: dict) -> str:
    """Fingerprint of an NLU frame, to measure consistency across repeats (OI-05)."""
    return signature({"intents": sorted((i["intent"], sorted((k, str(v)) for k, v in i.get("slots", {}).items()))
                                        for i in frame.get("intents", [])),
                      "missing": sorted(frame.get("missing", [])),
                      "memory": sorted(json.dumps(m, sort_keys=True, default=str) for m in frame.get("memory", [])),
                      "confirmation": frame.get("confirmation")})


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
            # a remembered value is the same fact whatever its capitalisation ("mystery" = "Mystery")
            ok = got == chk["equals"] or (got is not None and chk["equals"] is not None and _same(got, chk["equals"]))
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


def run_session(member: str, date: str, s, logger, case_id: str, fresh: bool, turns: list[str]) -> dict:
    """One session = one ServiceMate start. Returns what the case result needs."""
    sm = ServiceMate(member, date, s, logger=logger, case_id=case_id, fresh_session=fresh)
    out = {"replies": [], "first_frame": None, "tokens": 0, "llm_calls": 0, "llm_errors": 0}
    try:
        sm.opening()
        for turn in turns:
            r = sm.handle(turn)
            out["replies"].append(r.reply)
            if out["first_frame"] is None:
                out["first_frame"] = r.nlu
            out["tokens"] += r.tokens["total"]
            out["llm_calls"] += r.tokens["calls"]
        out["llm_errors"] = sm.llm.error_count          # failed model calls in this session
    finally:
        sm.close()                                      # idempotent; releases the DB files even after a crash
    return out


def run_session_isolated(spec: dict) -> dict:
    """Run one session as a separate program start (a new Python process), like a real
    returning customer after the program was closed (Task 4c, OI-07). The child appends to the
    same log with the same run_id; seq numbers continue from the parent."""
    fd, spec_path = tempfile.mkstemp(prefix="sm_child_", suffix=".json")
    os.close(fd)
    res_path = spec_path[:-5] + "_result.json"
    try:
        Path(spec_path).write_text(json.dumps({**spec, "result_path": res_path}, default=str), encoding="utf-8")
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child-spec", spec_path],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode != 0 or not Path(res_path).exists():
            raise RuntimeError(f"session process failed (exit {p.returncode}): {(p.stderr or p.stdout)[-600:]}")
        return json.loads(Path(res_path).read_text(encoding="utf-8"))
    finally:
        for f in (spec_path, res_path):
            try:
                os.remove(f)
            except OSError:
                pass


def child_main(spec_path: str):
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    s = get_settings(**spec["overrides"])
    s.db_path, s.state_dir, s.fault_injection = spec["db_path"], spec["state_dir"], spec["faults"]
    logger = JsonlLogger(spec["log_path"], run_id=spec["run_id"], run_tag=spec["run_tag"])
    logger.seq = spec["seq"]
    logger.set_context(**spec.get("context", {}), process="isolated", pid=os.getpid())
    out = {"error": None}
    try:
        out.update(run_session(spec["member"], spec["date"], s, logger, spec["case_id"], spec["fresh"], spec["turns"]))
    except Exception as e:  # reported to the parent as a failed case
        import traceback
        traceback.print_exc()
        out["error"] = f"{type(e).__name__}: {e}"
    out["seq"] = logger.seq
    if out["error"] and out["error"].startswith("DailyLimitReached"):
        out["daily_limit"] = True
    Path(spec["result_path"]).write_text(json.dumps(out, ensure_ascii=False, default=str), encoding="utf-8")


def abort_daily_limit(logger, e, done: int):
    """An incomplete run must never be mistaken for a result: log it, write nothing to results/."""
    logger.redact_terms = None
    logger.log("run_aborted", reason="daily_limit", error=str(e)[:300], cases_done=done)
    print(f"\n!! STOPPED: the provider's daily limit is used up ({e}).\n"
          f"   {done} case(s) finished; this run (run_id={logger.run_id}) is INCOMPLETE - "
          "re-run this tag after the limit resets.")
    sys.exit(3)


def check_rows(checks: list[dict]) -> list[dict]:
    """Expected-vs-actual record of every check (passing AND failing) - Task 6 / OI-03."""
    return [{"n": i + 1, "type": ch["type"], "target": ch["target"], "expected": ch["expected"],
             "actual": ch["actual"], "ok": ch["ok"]} for i, ch in enumerate(checks)]


def run_case(c: dict, rep: int, args, overrides: dict, run_dir: Path, logger) -> dict:
    if not c.get("continue_series"):
        fresh_data_dir(run_dir)
    s = get_settings(**overrides)
    s.db_path = str(run_dir / "library.db")
    s.state_dir = str(run_dir / "state")
    s.fault_injection = c.get("faults", "")
    Path(s.state_dir).mkdir(parents=True, exist_ok=True)
    logger.set_context(repeat=rep)
    all_replies, first_frame, tok, llm_calls, llm_err = [], None, 0, 0, 0
    t0 = time.perf_counter()
    error = None
    try:
        for si, sess in enumerate(c["sessions"]):
            member = sess.get("member", c["member"])          # a session may be another member (FL8)
            prev_same = [x for x in c["sessions"][:si] if x.get("member", c["member"]) == member]
            fresh = bool(prev_same) and prev_same[-1]["date"] != sess["date"]
            if args.isolate_sessions:
                spec = {"overrides": overrides, "db_path": s.db_path, "state_dir": s.state_dir,
                        "faults": s.fault_injection, "log_path": s.log_path, "run_id": logger.run_id,
                        "run_tag": logger.run_tag, "seq": logger.seq, "context": {"repeat": rep},
                        "member": member, "date": sess["date"], "case_id": c["id"], "fresh": fresh,
                        "turns": sess["turns"]}
                out = run_session_isolated(spec)
                logger.seq = out["seq"]
                if out.get("daily_limit"):
                    raise DailyLimitReached(out["error"])
                if out["error"]:
                    raise RuntimeError(out["error"])
            else:
                out = run_session(member, sess["date"], s, logger, c["id"], fresh, sess["turns"])
            all_replies.append(out["replies"])
            if first_frame is None:
                first_frame = out["first_frame"]
            tok += out["tokens"]
            llm_calls += out["llm_calls"]
            llm_err += out["llm_errors"]
    except DailyLimitReached:
        raise                                  # stop the whole run (see main)
    except Exception as e:  # a crash is a failed case, not a crashed run
        import traceback
        error = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    lat = round((time.perf_counter() - t0) * 1000, 1)
    checks = run_checks(c, all_replies, run_dir, s) if not error else []
    sc = nlu_scores(c["nlu"], first_frame or {})
    passed = bool(checks) and all(ch["ok"] for ch in checks) and not error
    crow = check_rows(checks)
    frame_sig = frame_signature(first_frame or {})
    outcome_sig = signature([passed, [(r["ok"], r["actual"]) for r in crow], error is not None])
    row = {"case": c["id"], "repeat": rep, "category": "|".join(c["category"]), "hard": bool(HARD & set(c["category"])),
           "passed": passed, "checks_ok": sum(ch["ok"] for ch in checks), "checks_total": len(checks),
           **sc, "frame_sig": frame_sig, "outcome_sig": outcome_sig,
           "nlu_source": (first_frame or {}).get("nlu_source"), "llm_calls": llm_calls,
           "llm_errors": llm_err, "tokens": tok, "latency_ms": lat, "error": error,
           "checks": json.dumps(crow, ensure_ascii=False, default=str),
           "failed_checks": json.dumps([r for r in crow if not r["ok"]], ensure_ascii=False, default=str)}
    # everything needed for Tasks 2(b), 2(d), 3, 6 is in this one log line (OI-01, OI-03, OI-04, OI-05).
    # Expected values come from the fixed test plan (tests/test_cases.json), not from a member's
    # conversation, and reply checks log only which expected phrase was found (never the reply text),
    # so the last session's memory-value masking is switched off for this line.
    logger.redact_terms = None
    logger.log("case_result", case_id=c["id"], passed=passed, checks_ok=row["checks_ok"],
               checks_total=len(checks), tokens=tok, llm_calls=llm_calls, llm_errors=llm_err,
               latency_ms=lat, error=error, category=row["category"], hard=row["hard"],
               nlu_source=row["nlu_source"], **sc, frame_sig=frame_sig, outcome_sig=outcome_sig,
               isolated=bool(args.isolate_sessions), checks=crow)
    print(f"{'PASS' if passed else 'FAIL'} {c['id']:5s} {c['category']} tokens={tok} calls={llm_calls}"
          + (f" repeat={rep}" if args.repeat > 1 else "")
          + ("" if passed else f"  -> {[(ch.get('type'), ch.get('got')) for ch in checks if not ch['ok']] or error}"))
    return row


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
    ap.add_argument("--categories", nargs="*", help="only cases with one of these categories (e.g. multi_step)")
    ap.add_argument("--temp-nlu", type=float)
    ap.add_argument("--temp-react", type=float)
    ap.add_argument("--temp-respond", type=float, help="temperature of LLM-written replies (Task 2d)")
    ap.add_argument("--max-tokens-nlu", type=int)
    ap.add_argument("--max-tokens-react", type=int)
    ap.add_argument("--max-tokens-respond", type=int)
    ap.add_argument("--isolate-sessions", action="store_true",
                    help="run every session in its own Python process = a real program start (Task 4c)")
    ap.add_argument("--child-spec", help=argparse.SUPPRESS)
    ap.add_argument("--no-fast-path", action="store_true")
    ap.add_argument("--no-guard", action="store_true", help="ablation: guard checks + logs but does not replace (Task 6)")
    ap.add_argument("--allow-llm-errors", action="store_true",
                    help="run even if the model endpoint health check fails (results will be fallback results)")
    ap.add_argument("--nlu-only", action="store_true", help="only run NLU on the first turn of each case (Task 2b/2d)")
    ap.add_argument("--repeat", type=int, default=1,
                    help="run every case N times (NLU-only and full runs); reports agreement across repeats")
    ap.add_argument("--sleep", type=float, default=0.0, help="pause between cases (rate limits on free tiers)")
    args = ap.parse_args()
    if args.child_spec:
        return child_main(args.child_spec)

    overrides = dict(provider=args.provider, model=args.model, base_url=args.base_url, agent_mode=args.agent,
                     system_prompt_version=args.prompt, nlu_strategy=args.nlu, temp_nlu=args.temp_nlu,
                     temp_react=args.temp_react, temp_respond=args.temp_respond, max_tokens_nlu=args.max_tokens_nlu,
                     max_tokens_react=args.max_tokens_react, max_tokens_respond=args.max_tokens_respond,
                     stop_on_daily_limit=True)        # an evaluation run never continues on fallbacks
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
    # model id, provider, settings, library versions, Python, OS and git commit (OI-10)
    logger.log("run_start", argv=sys.argv[1:], settings=base.public_dict(), env=env_info(),
               isolate_sessions=args.isolate_sessions, repeat=args.repeat)
    cases = load_cases(ROOT / "tests" / "test_cases.json", args.cases, args.categories)
    if not cases:
        sys.exit("No test cases match --cases / --categories.")
    results = []

    if args.nlu_only:
        try:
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
                           "hard": bool(HARD & set(c["category"])), **sc, "frame_sig": frame_signature(frame),
                           "nlu_source": frame.get("nlu_source"),
                           "prompt_tokens": sum(x["prompt_tokens"] for x in calls),
                           "completion_tokens": sum(x["completion_tokens"] for x in calls),
                           "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
                    results.append(row)
                    # one log line per case and repeat, so every NLU number can be recomputed from the log (OI-01)
                    logger.log("nlu_case", **{k: v for k, v in row.items() if k != "case"})
                    if args.sleep:
                        time.sleep(args.sleep)
            conn.close()
        except DailyLimitReached as e:
            abort_daily_limit(logger, e, len(results))
    else:
        try:
            for rep in range(args.repeat):
                for c in cases:
                    results.append(run_case(c, rep, args, overrides, run_dir, logger))
                    if args.sleep:
                        time.sleep(args.sleep)
        except DailyLimitReached as e:
            abort_daily_limit(logger, e, len(results))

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
        d = nlu_metrics(rs)                                   # same definitions as report_from_log.py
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
    out = {"overall": agg(results), "hard_cases": agg([r for r in results if r["hard"]]),
           "easy_cases": agg([r for r in results if not r["hard"]]),
           "by_category": {c: agg([r for r in results if c in r["category"].split("|")]) for c in cats}}
    cons = consistency(results)
    if cons:
        out["consistency"] = cons                              # Task 2d: agreement across --repeat (OI-05)
    return out


if __name__ == "__main__":
    main()
