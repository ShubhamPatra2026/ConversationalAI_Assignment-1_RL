"""Task 4(b): compare short-term memory strategies on the FIRST session.

Replays a fixed 14-turn first session for M1001 on 2026-12-14 under several
strategies/window sizes and measures, per turn, the tokens the STM adds to the
prompt, and at the end which 'probe facts' (details stated early in the
session) are still visible to the model.

  python eval/compare_stm.py
"""
import csv
import json
import shutil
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

SESSION = [
    "Hi",
    "Is Monsoon Tales available?",                  # probe: Monsoon Tales / B003
    "reserve it at North",                          # probe: North
    "yes",                                          # creates R7101
    "How much do I owe?",                           # probe: ₹90
    "what is the loan period?",
    "Do you have books by Leela Thomas?",
    "Is The Last Bookshop available?",
    "what is the cancellation fee?",
    "Show my loans",
    "Do you have books by R. Menon?",
    "how many books can I reserve?",
    "thanks",
    "cancel it",                                    # needs R7101 from turn 4 -> carried in STATE, not STM
]
# probe name -> text that must still be visible to the model (names carry no values, so the log stays clean)
PROBES = {"book_title": "Monsoon Tales", "branch": "North", "reservation_id": "R7101", "fine_amount": "₹90"}
CONFIGS = [("window", 2), ("window", 4), ("summary_buffer", 2), ("summary_buffer", 4), ("window", 50)]


def main():
    rows_out, summary = [], []
    # one logger (one run_id) for the whole comparison, so the report can find all results together (OI-02)
    logger = JsonlLogger(get_settings().log_path, run_tag="stm_compare")
    logger.log("run_start", script="eval/compare_stm.py", configs=CONFIGS, turns=len(SESSION))
    for strat, k in CONFIGS:
        d = RESULTS_DIR / "stm_data"
        reset_dir(d)                       # Windows-safe folder reset
        shutil.copy(ROOT / "data" / "rules.json", d / "rules.json")
        s = get_settings(stm_strategy=strat, stm_window_turns=k)
        s.db_path, s.state_dir = str(d / "library.db"), str(d / "state")
        sm = ServiceMate("M1001", "2026-12-14", s, logger=logger, fresh_session=True)
        last_reply = ""
        for i, t in enumerate(SESSION, 1):
            r = sm.handle(t)
            last_reply = r.reply
            rows_out.append({"strategy": strat, "k": k, "turn": i, "stm_tokens": sm.stm.tokens(),
                             "turns_in_window": len(sm.stm.messages()) // 2})
        txt = sm.stm.text()
        remembered = {p: (v in txt) for p, v in PROBES.items()}
        total = sum(r["stm_tokens"] for r in rows_out if r["strategy"] == strat and r["k"] == k)
        summary.append({"strategy": strat, "k": k, "final_stm_tokens": sm.stm.tokens(), "sum_stm_tokens_all_turns": total,
                        **{f"keeps:{p}": v for p, v in remembered.items()},
                        "last_turn_ok('cancel it')": "R7101" in last_reply})
        per_turn = [r["stm_tokens"] for r in rows_out if r["strategy"] == strat and r["k"] == k]
        logger.log("stm_eval", strategy=strat, k=k, final_stm_tokens=sm.stm.tokens(), sum_stm_tokens_all_turns=total,
                   stm_tokens_per_turn=per_turn, probes_kept=remembered,
                   probes_forgotten=[p for p, v in remembered.items() if not v],
                   last_turn_ok=("R7101" in last_reply))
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
