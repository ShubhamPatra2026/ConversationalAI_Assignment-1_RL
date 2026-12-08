"""Task 4(b): compare short-term memory strategies on the FIRST session.

The session is the first session of the returning customer in the test plan
(case RC1 in tests/test_cases.json: member M1002 on 2026-11-28, read from the
file, so the plan and this comparison can never drift apart), followed by
ordinary filler questions and a final "cancel it" that needs the reservation
made in RC1. It is replayed under several strategies / window sizes, measuring
per turn the tokens the STM adds to the prompt and, at the end, which 'probe
facts' stated early in the session are still visible to the model.

  python eval/compare_stm.py
"""
import csv
import json
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from servicemate.agent import ServiceMate  # noqa: E402
from servicemate.config import RESULTS_DIR, get_settings  # noqa: E402
from servicemate.fsutil import reset_dir  # noqa: E402
from servicemate.logger import JsonlLogger  # noqa: E402
from servicemate.console import utf8_console  # noqa: E402

utf8_console()                 # ₹ must print on Windows consoles and pipes too

FIRST_CASE = "RC1"             # first session of the returning customer (OI-08)
FILLER = [                     # typical later questions that push the early turns out of a small window
    "what is the loan period?",
    "Do you have books by Leela Thomas?",
    "Is The Last Bookshop available?",
    "what is the cancellation fee?",
    "Show my loans",
    "how many books can I reserve?",
    "thanks",
    "cancel it",               # needs the reservation from RC1 -> carried in STATE, not only in the STM
]


def first_session():
    plan = json.loads((ROOT / "tests" / "test_cases.json").read_text(encoding="utf-8"))
    case = next(c for c in plan["cases"] if c["id"] == FIRST_CASE)
    sess = case["sessions"][0]
    return case["member"], sess["date"], list(sess["turns"])


MEMBER, DATE, PLAN_TURNS = first_session()
SESSION = PLAN_TURNS + FILLER
# probe name -> text that must still be visible to the model (names carry no values, so the log stays clean).
# reservation_id is filled in from the database after the replay (the id the system really created).
PROBES = {"favourite_genre": "mystery", "preferred_branch": "South", "book_title": "Monsoon Tales"}
CONFIGS = [("window", 2), ("window", 4), ("summary_buffer", 2), ("summary_buffer", 4), ("window", 50)]


def reservation_id(db_path: str) -> str | None:
    c = sqlite3.connect(db_path)
    try:
        r = c.execute("SELECT res_id FROM reservations WHERE member_id=? AND book_id='B003' ORDER BY res_id DESC",
                      (MEMBER,)).fetchone()
        return r[0] if r else None
    finally:
        c.close()


def main():
    rows_out, summary = [], []
    # one logger (one run_id) for the whole comparison, so the report can find all results together (OI-02)
    logger = JsonlLogger(get_settings().log_path, run_tag="stm_compare")
    logger.log("run_start", script="eval/compare_stm.py", configs=CONFIGS, turns=len(SESSION),
               session_source=f"tests/test_cases.json {FIRST_CASE} + {len(FILLER)} filler turns", member_id=MEMBER,
               session_date=DATE)
    for strat, k in CONFIGS:
        d = RESULTS_DIR / "stm_data"
        reset_dir(d)                       # Windows-safe folder reset
        shutil.copy(ROOT / "data" / "rules.json", d / "rules.json")
        s = get_settings(stm_strategy=strat, stm_window_turns=k)
        s.db_path, s.state_dir = str(d / "library.db"), str(d / "state")
        sm = ServiceMate(MEMBER, DATE, s, logger=logger, fresh_session=True)
        last_reply = ""
        per_turn = []
        txt_before_last = ""
        for i, t in enumerate(SESSION, 1):
            if i == len(SESSION):
                # what the model can still see from the STM when the final "cancel it" arrives
                txt_before_last = sm.stm.text().lower()
            r = sm.handle(t)
            last_reply = r.reply
            per_turn.append(sm.stm.tokens())
            rows_out.append({"strategy": strat, "k": k, "turn": i, "source": FIRST_CASE if i <= len(PLAN_TURNS) else "filler",
                             "stm_tokens": sm.stm.tokens(), "turns_in_window": len(sm.stm.messages()) // 2})
        res_id = reservation_id(s.db_path)
        probes = {**PROBES, "reservation_id": res_id or "(none created)"}
        remembered = {p: (str(v).lower() in txt_before_last) for p, v in probes.items()}
        total = sum(per_turn)
        cancel_ok = bool(res_id) and res_id.lower() in last_reply.lower()
        summary.append({"strategy": strat, "k": k, "final_stm_tokens": sm.stm.tokens(), "sum_stm_tokens_all_turns": total,
                        **{f"keeps:{p}": v for p, v in remembered.items()},
                        "last_turn_ok('cancel it')": cancel_ok})
        logger.log("stm_eval", strategy=strat, k=k, final_stm_tokens=sm.stm.tokens(), sum_stm_tokens_all_turns=total,
                   stm_tokens_per_turn=per_turn, probes_kept=remembered,
                   probes_forgotten=[p for p, v in remembered.items() if not v],
                   last_turn_ok=cancel_ok, session_source=FIRST_CASE)
        sm.close()
    with (RESULTS_DIR / "stm_per_turn.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    (RESULTS_DIR / "stm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for s_ in summary:
        print(s_)
    print("\nSaved results/stm_per_turn.csv and results/stm_summary.json")


if __name__ == "__main__":
    main()
