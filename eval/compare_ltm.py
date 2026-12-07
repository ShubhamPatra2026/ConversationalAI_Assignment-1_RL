"""Task 4(c): long-term memory retrieval - hybrid ranking vs recency-only.

Builds a synthetic memory history for one member over several dates (facts +
episodes), then asks labelled queries ("which memory item SHOULD be used?")
and reports hit@1, hit@3 and MRR for both rankings. Also demonstrates fact
update (superseded value never retrieved) and forget (removed everywhere).

  python eval/compare_ltm.py
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from servicemate.config import RESULTS_DIR, get_settings  # noqa: E402
from servicemate.fsutil import reset_dir  # noqa: E402
from servicemate.logger import JsonlLogger  # noqa: E402
from servicemate.memory import LongTermMemory  # noqa: E402
from servicemate.console import utf8_console  # noqa: E402

utf8_console()                 # ₹ must print on Windows consoles and pipes too

M = "M9001"
SETUP_FACTS = [("favourite_genre", "Mystery", "2026-09-01"), ("favourite_author", "Anita Desai", "2026-09-01"),
               ("contact_preference", "SMS", "2026-10-15"), ("preferred_branch", "South", "2026-10-01"),
               ("preferred_branch", "North", "2026-12-10")]        # update: South -> North
SETUP_EPISODES = [
    ("2026-09-05", "Renewal of 'History of the Deccan' refused: limit reached", ["refusal", "renew_loan"], 0.6),
    ("2026-10-20", "Paid ₹40 towards fines", ["pay_fine"], 0.6),
    ("2026-11-02", "Reserved 'Murder at Marine Drive' at Central (R7001, queued)", ["reserve_book"], 0.7),
    ("2026-12-01", "Cancelled reservation R7001, fee ₹0", ["cancel_reservation"], 0.7),
    ("2026-12-12", "Asked about opening hours", ["smalltalk"], 0.2),
    ("2026-12-13", "Searched for cookery books", ["search_book"], 0.3),
    ("2026-12-14", "Checked availability of Monsoon Tales", ["check_availability"], 0.3),
]
# (query, intent, session_date, substring that identifies the right memory item)
QUERIES = [
    ("reserve a new mystery novel for me", "reserve_book", "2026-12-20", "Mystery"),
    ("reserve it", "reserve_book", "2026-12-20", "North"),
    ("any new books by my favourite author?", "search_book", "2026-12-20", "Anita Desai"),
    ("how much do I still owe?", "check_fines", "2026-12-20", "Paid ₹40"),
    ("renew my history book", "renew_loan", "2026-12-20", "Renewal of 'History"),
    ("cancel my reservation", "cancel_reservation", "2026-12-20", "Cancelled reservation"),
    ("how will you contact me when it is ready?", "pay_fine", "2026-12-20", "SMS"),
    ("pickup branch for my hold", "reserve_book", "2027-01-10", "North"),
]


def main():
    d = RESULTS_DIR / "ltm_data"
    reset_dir(d)                       # Windows-safe folder reset
    # every memory operation and every result below goes to the main log (OI-02)
    logger = JsonlLogger(get_settings().log_path, run_tag="ltm_compare")
    logger.log("run_start", script="eval/compare_ltm.py", queries=len(QUERIES))
    ltm = LongTermMemory(str(d / "memory.db"), logger)
    for k, v, dt in SETUP_FACTS:
        ltm.remember(M, k, v, dt, "setup")
    for dt, text, tags, imp in SETUP_EPISODES:
        ltm.add_episode(M, dt, "setup", text, tags, imp)
    res = {}
    detail = []
    for ranking in ("hybrid", "recency"):
        h1 = h3 = mrr = 0.0
        for qn, (q, intent, sd, target) in enumerate(QUERIES, 1):
            items = ltm.retrieve(M, q, intent, sd, k=10, ranking=ranking)
            pos = next((i for i, it in enumerate(items, 1) if target.lower() in it["text"].lower()), None)
            h1 += pos == 1
            h3 += bool(pos and pos <= 3)
            mrr += 1 / pos if pos else 0
            detail.append({"ranking": ranking, "query": q, "target": target, "rank": pos, "top3": [i["text"] for i in items[:3]]})
            # which memory item was the right one: its kind (fact key / episode tags), not its text
            tgt = next((it for it in ltm.retrieve(M, q, intent, sd, k=100) if target.lower() in it["text"].lower()), {})
            logger.log("ltm_eval", ranking=ranking, query_no=qn, intent=intent, query_date=sd,
                       target_kind=f"{tgt.get('type')}:{tgt.get('key')}", rank=pos,
                       hit1=pos == 1, hit3=bool(pos and pos <= 3), rr=round(1 / pos, 3) if pos else 0.0)
        n = len(QUERIES)
        res[ranking] = {"hit@1": round(h1 / n, 3), "hit@3": round(h3 / n, 3), "MRR": round(mrr / n, 3)}
    # update + forget demonstrations
    hist = ltm.history(M, "preferred_branch")
    retrieved = [i["text"] for i in ltm.retrieve(M, "branch", "reserve_book", "2026-12-20", 10)]
    upd_ok = any("North" in t for t in retrieved) and not any("South" in t for t in retrieved)
    rep = ltm.forget(M, "favourite_genre")
    left = json.dumps(ltm.all_for(M))
    out = {"retrieval": res, "update_history_preferred_branch": hist, "superseded_value_never_retrieved": upd_ok,
           "forget_report": rep, "forgotten_value_still_present": "Mystery" in left, "per_query": detail,
           "run_id": logger.run_id}
    for ranking, m in res.items():
        logger.log("ltm_eval_summary", ranking=ranking, n_queries=len(QUERIES), **m,
                   superseded_value_never_retrieved=upd_ok, forgotten_value_still_present=out["forgotten_value_still_present"],
                   forget_file_residue=rep.get("file_residue"))
    ltm.close()                                            # release memory.db (Windows)
    (RESULTS_DIR / "ltm_comparison.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_query"}, indent=2))
    print("Saved results/ltm_comparison.json")


if __name__ == "__main__":
    main()
