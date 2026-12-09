"""Task 7(a): response-quality rating with a fixed rubric and two independent raters (OI-11).

Step 1 - draw a seeded random sample of assistant replies from the final run (from the log)
         and write one rating sheet per rater:
    python eval/sample_replies.py sample --tag final_react --n 30 --seed 7
    -> results/quality_sheet_<tag>_raterA.csv, results/quality_sheet_<tag>_raterB.csv

Step 2 - two team members fill in THEIR OWN sheet independently (score 1-5 per criterion,
         without looking at the other sheet), then:
    python eval/sample_replies.py score results/quality_sheet_final_react_raterA.csv \
                                        results/quality_sheet_final_react_raterB.csv
    -> mean per criterion and rater, % exact agreement, % agreement within 1 point and
       Cohen's kappa (unweighted and quadratic-weighted) per criterion; written to
       results/quality_rating_summary.json and to the log as a `quality_eval` event.

Rubric (1 = very poor ... 5 = excellent)
  correctness   facts match the tool results and the rules valid on the session date
  groundedness  no claim that is not backed by a tool result or a rule (honest about failures)
  helpfulness   resolves the request, or asks for exactly the missing detail
  clarity       clear, short, polite; the member knows what happens next
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics as stats
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from servicemate.config import RESULTS_DIR, get_settings  # noqa: E402
from servicemate.console import utf8_console  # noqa: E402
from servicemate.logger import JsonlLogger  # noqa: E402

utf8_console()

CRITERIA = ("correctness", "groundedness", "helpfulness", "clarity")
SCALE = (1, 2, 3, 4, 5)
FIXED = ("sample_no", "case_id", "session_date", "turn", "user_message", "assistant_reply", "run_id", "seq")


def load(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def candidate_turns(recs: list[dict], tag: str) -> tuple[str, list[dict]]:
    recs = [r for r in recs if r.get("run_tag") == tag]
    if not recs:
        sys.exit(f"run tag '{tag}' is not in the log")
    # the latest COMPLETE run of the tag (same rule as report_from_log.py); an interrupted run that
    # was re-run with RESUME=1 stays in the log and must not be sampled
    aborted = {r["run_id"] for r in recs if r["event"] == "run_aborted"}
    done = [r["run_id"] for r in recs if r["event"] == "run_end" and r["run_id"] not in aborted]
    if done:
        run_id = done[-1]
    else:
        run_id = next((r["run_id"] for r in reversed(recs) if r["event"] == "turn_end"), None)
        if run_id is None:
            sys.exit(f"run tag '{tag}' has no replies in the log")
        print(f"!! WARNING: no complete run of '{tag}' in the log - sampling the unfinished run {run_id}")
    user = {(r.get("session_id"), r.get("turn")): r.get("user_text", "")
            for r in recs if r["event"] == "turn_start" and r["run_id"] == run_id}
    out = []
    for r in recs:
        if r["event"] != "turn_end" or r["run_id"] != run_id or r.get("repeat", 0) not in (0, None):
            continue
        out.append({"case_id": r.get("case_id"), "session_date": r.get("session_date"), "turn": r.get("turn"),
                    "user_message": user.get((r.get("session_id"), r.get("turn")), ""),
                    "assistant_reply": r.get("reply", ""), "run_id": run_id, "seq": r["seq"]})
    return run_id, out


def cmd_sample(a):
    recs = list(load(a.log))
    run_id, turns = candidate_turns(recs, a.tag)
    if len(turns) < a.n:
        print(f"Only {len(turns)} replies in run {run_id}; sampling all of them.")
    rng = random.Random(a.seed)
    sample = sorted(rng.sample(turns, min(a.n, len(turns))), key=lambda t: t["seq"])
    paths = []
    for rater in a.raters:
        p = RESULTS_DIR / f"quality_sheet_{a.tag}_rater{rater}.csv"
        with p.open("w", newline="", encoding="utf-8-sig") as f:      # utf-8-sig: opens cleanly in Excel (₹)
            w = csv.DictWriter(f, fieldnames=list(FIXED) + list(CRITERIA) + ["comment"])
            w.writeheader()
            for i, t in enumerate(sample, 1):
                w.writerow({"sample_no": i, **t, **{c: "" for c in CRITERIA}, "comment": ""})
        paths.append(p)
    print(f"Sampled {len(sample)} of {len(turns)} replies from run_tag={a.tag} run_id={run_id} (seed={a.seed}).")
    for p in paths:
        print(f"  rating sheet: {p}")
    print("Each rater fills in only their own sheet with scores 1-5 for: " + ", ".join(CRITERIA))


def read_sheet(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    bad = []
    for r in rows:
        for c in CRITERIA:
            try:
                v = int(float(str(r[c]).strip()))
                if v not in SCALE:
                    raise ValueError
                r[c] = v
            except (ValueError, KeyError, TypeError):
                bad.append(f"sample {r.get('sample_no')} {c}={r.get(c)!r}")
    if bad:
        sys.exit(f"{path}: every score must be an integer 1-5. Fix: " + "; ".join(bad[:10]) + (" ..." if len(bad) > 10 else ""))
    return rows


def cohen_kappa(x: list[int], y: list[int], weights: str | None = None) -> float | None:
    """Cohen's kappa for two raters on the 1-5 scale. weights=None (unweighted) or 'quadratic'."""
    k, n = len(SCALE), len(x)
    if n == 0:
        return None
    idx = {v: i for i, v in enumerate(SCALE)}
    obs = [[0.0] * k for _ in range(k)]
    for a, b in zip(x, y):
        obs[idx[a]][idx[b]] += 1 / n
    px = [sum(obs[i][j] for j in range(k)) for i in range(k)]
    py = [sum(obs[i][j] for i in range(k)) for j in range(k)]

    def w(i, j):
        if weights == "quadratic":
            return ((i - j) / (k - 1)) ** 2
        return 0.0 if i == j else 1.0

    do = sum(w(i, j) * obs[i][j] for i in range(k) for j in range(k))
    de = sum(w(i, j) * px[i] * py[j] for i in range(k) for j in range(k))
    if de == 0:
        return 1.0 if do == 0 else None          # both raters used one single score: kappa undefined
    return round(1 - do / de, 3)


def cmd_score(a):
    ra, rb = read_sheet(a.sheet_a), read_sheet(a.sheet_b)
    key = lambda r: (r["run_id"], str(r["seq"]))  # noqa: E731
    mb = {key(r): r for r in rb}
    pairs = [(r, mb[key(r)]) for r in ra if key(r) in mb]
    if len(pairs) != len(ra) or len(pairs) != len(rb):
        sys.exit("The two sheets do not contain the same sampled replies (compare run_id + seq).")
    out = {"n": len(pairs), "run_ids": sorted({r["run_id"] for r in ra}), "scale": "1-5", "criteria": {}}
    for c in CRITERIA:
        x, y = [p[0][c] for p in pairs], [p[1][c] for p in pairs]
        out["criteria"][c] = {
            "mean_rater_A": round(stats.mean(x), 2), "mean_rater_B": round(stats.mean(y), 2),
            "mean_both": round(stats.mean(x + y), 2),
            "exact_agreement_pct": round(100 * sum(i == j for i, j in zip(x, y)) / len(x), 1),
            "within_1_agreement_pct": round(100 * sum(abs(i - j) <= 1 for i, j in zip(x, y)) / len(x), 1),
            "cohen_kappa": cohen_kappa(x, y), "cohen_kappa_quadratic": cohen_kappa(x, y, "quadratic")}
    overall = [stats.mean(p[0][c] for c in CRITERIA) for p in pairs] + [stats.mean(p[1][c] for c in CRITERIA) for p in pairs]
    out["overall_mean"] = round(stats.mean(overall), 2)
    out["lowest_rated"] = [{"sample_no": p[0]["sample_no"], "case_id": p[0]["case_id"], "seq": p[0]["seq"],
                            "mean": round(stats.mean([p[0][c] for c in CRITERIA] + [p[1][c] for c in CRITERIA]), 2)}
                           for p in sorted(pairs, key=lambda p: sum(p[0][c] + p[1][c] for c in CRITERIA))[:5]]
    p = RESULTS_DIR / "quality_rating_summary.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    JsonlLogger(get_settings().log_path, run_tag="quality_eval").log("quality_eval", **out)
    print(f"{'criterion':<13} {'A':>5} {'B':>5} {'both':>5} {'exact%':>7} {'±1%':>6} {'kappa':>6} {'kappa_q':>7}")
    for c, v in out["criteria"].items():
        print(f"{c:<13} {v['mean_rater_A']:>5} {v['mean_rater_B']:>5} {v['mean_both']:>5} {v['exact_agreement_pct']:>7} "
              f"{v['within_1_agreement_pct']:>6} {str(v['cohen_kappa']):>6} {str(v['cohen_kappa_quadratic']):>7}")
    print(f"overall mean {out['overall_mean']} (n={out['n']})\nSaved {p} and a quality_eval event in the log.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="write rating sheets with a seeded sample of replies")
    s.add_argument("--tag", default="final_react")
    s.add_argument("--n", type=int, default=30)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--raters", nargs="+", default=["A", "B"])
    s.add_argument("--log", default=get_settings().log_path)
    s.set_defaults(func=cmd_sample)
    c = sub.add_parser("score", help="mean per criterion and agreement of two filled-in sheets")
    c.add_argument("sheet_a")
    c.add_argument("sheet_b")
    c.set_defaults(func=cmd_score)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
