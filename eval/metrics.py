"""Metric definitions shared by eval/run_tests.py (results/*.json) and
eval/report_from_log.py (recomputed from the log), so both always agree.

NLU (Task 2b, OI-04)
  intent_acc          share of cases whose set of intents is exactly right
  slot_recall         expected slots found with the right value / expected slots
  slot_precision      predicted slots that are expected AND have the right value / predicted slots
                      (extra or wrong details are penalised here; recall alone cannot see them)
  slot_f1             harmonic mean of the two
  missing_detect_acc  share of cases whose list of missing details is exactly right
  exact_frame_acc     intents, all expected slots, no wrong slot and missing list all right

Consistency across repeats (Task 2d, OI-05)
  frame_identical_pct    share of repeated cases whose NLU frame was identical in every repeat
  outcome_identical_pct  share of repeated cases whose outcome (pass/fail + every check's actual value)
                         was identical in every repeat (full runs only)
  latency_sd_ms_mean     mean over cases of the standard deviation of the case latency across repeats
"""
from __future__ import annotations

import hashlib
import json
import statistics as stats
from collections import defaultdict


def signature(obj) -> str:
    """Short stable fingerprint of a JSON-able object (frames, outcomes)."""
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:12]


def _n(rows, key):
    return sum(r.get(key, 0) or 0 for r in rows)


def _r(x):
    return None if x is None else round(x, 3)


def nlu_metrics(rows: list[dict]) -> dict:
    n = len(rows) or 1
    st = _n(rows, "slot_total")
    sp = _n(rows, "slot_pred")
    # undefined (None, shown as n/a) when there is nothing to find / nothing was predicted,
    # e.g. a category whose first turns carry no details at all
    rec = _n(rows, "slot_hits") / st if st else None
    prec = _n(rows, "slot_correct") / sp if sp else None
    f1 = (2 * prec * rec / (prec + rec) if (prec + rec) else 0.0) if prec is not None and rec is not None else None
    return {"n": len(rows),
            "intent_acc": round(sum(bool(r["intent_ok"]) for r in rows) / n, 3),
            "slot_recall": _r(rec),
            "slot_precision": _r(prec),
            "slot_f1": _r(f1),
            "slot_wrong_or_extra": _n(rows, "slot_pred") - _n(rows, "slot_correct"),
            "missing_detect_acc": round(sum(bool(r["missing_ok"]) for r in rows) / n, 3),
            "exact_frame_acc": round(sum(bool(r["exact"]) for r in rows) / n, 3)}


def consistency(rows: list[dict]) -> dict:
    """Agreement across repeats of the same case (rows from one run, several `repeat` values)."""
    by_case = defaultdict(list)
    for r in rows:
        by_case[r.get("case") or r.get("case_id")].append(r)
    rep = {c: v for c, v in by_case.items() if len(v) > 1}
    if not rep:
        return {}
    out = {"cases_repeated": len(rep), "repeats": max(len(v) for v in rep.values())}
    if all("frame_sig" in r for v in rep.values() for r in v):
        out["frame_identical_pct"] = round(100 * sum(len({r["frame_sig"] for r in v}) == 1 for v in rep.values()) / len(rep), 1)
    if all("outcome_sig" in r for v in rep.values() for r in v):
        out["outcome_identical_pct"] = round(100 * sum(len({r["outcome_sig"] for r in v}) == 1 for v in rep.values()) / len(rep), 1)
        out["pass_identical_pct"] = round(100 * sum(len({bool(r.get("passed")) for r in v}) == 1 for v in rep.values()) / len(rep), 1)
    lat = [[r["latency_ms"] for r in v if r.get("latency_ms") is not None] for v in rep.values()]
    lat = [x for x in lat if len(x) > 1]
    if lat:
        out["latency_sd_ms_mean"] = round(stats.mean(stats.pstdev(x) for x in lat), 1)
        out["latency_range_ms_mean"] = round(stats.mean(max(x) - min(x) for x in lat), 1)
    unstable = sorted(c for c, v in rep.items()
                      if len({r.get("frame_sig") for r in v}) > 1 or len({r.get("outcome_sig") for r in v}) > 1)
    out["unstable_cases"] = unstable
    return out
