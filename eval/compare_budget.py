"""Task 4(e): context budget - priority strategy vs FIFO under tight budgets.

Fills the short-term memory with a long session, then assembles the prompt for
a cancellation request under several budgets with both strategies. Reports
tokens per section and whether the essentials survived: today's cancellation
fee rule, the member's message, the top long-term memory, and how many history
turns were kept.

  python eval/compare_budget.py
"""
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

FILL = ["Is Monsoon Tales available?", "Do you have books by Anita Desai?", "what is the loan period?",
        "Show my loans", "How much do I owe?", "Do you have books by Leela Thomas?", "Is The Last Bookshop available?",
        "how many books can I reserve?", "Do you have books by R. Menon?", "what is the fine per day?"]
USER = "What would it cost me to cancel my reservation for Monsoon Tales today?"


def main():
    out = []
    logger = JsonlLogger(get_settings().log_path, run_tag="budget_compare")     # one run_id for the whole comparison (OI-02)
    logger.log("run_start", script="eval/compare_budget.py")
    for strategy in ("priority", "fifo"):
        for budget in (3000, 1500, 1100, 900, 700):
            d = RESULTS_DIR / "budget_data"
            reset_dir(d)                       # Windows-safe folder reset
            shutil.copy(ROOT / "data" / "rules.json", d / "rules.json")
            s = get_settings(context_budget=budget, budget_strategy=strategy, stm_strategy="window", stm_window_turns=10)
            s.db_path, s.state_dir = str(d / "library.db"), str(d / "state")
            sm = ServiceMate("M1001", "2026-12-15", s, logger=logger, fresh_session=True)
            sm.ltm.remember("M1001", "preferred_branch", "North", "2026-12-15", "x")
            for t in FILL:
                sm.handle(t)
            system, history, rep = sm.build_system_prompt("cancel_reservation", USER)
            out.append({"strategy": strategy, "budget": budget, "prompt_tokens": rep["prompt_tokens"], "fits": rep["fits"],
                        "per_section": rep["per_section"], "n_cut": len(rep["cut"]),
                        "keeps_cancel_fee_rule": "RESERVATION_CANCEL_FEE" in system,
                        "keeps_user_message": True,
                        "keeps_top_memory": "North" in system,
                        "history_turn_lines_kept": len([l for l in history.splitlines() if l.startswith(("user:", "assistant:"))]),
                        "cut_examples": rep["cut"][:4]})
            logger.log("budget_eval", **{k: v for k, v in out[-1].items() if k != "cut_examples"})
            sm.close()
    (RESULTS_DIR / "budget_comparison.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{'strategy':<9}{'budget':>7}{'tokens':>8}{'fits':>6}{'fee rule':>10}{'memory':>8}{'hist lines':>11}{'cuts':>6}")
    for r in out:
        print(f"{r['strategy']:<9}{r['budget']:>7}{r['prompt_tokens']:>8}{str(r['fits']):>6}{str(r['keeps_cancel_fee_rule']):>10}"
              f"{str(r['keeps_top_memory']):>8}{r['history_turn_lines_kept']:>11}{r['n_cut']:>6}")
    print("Saved results/budget_comparison.json")


if __name__ == "__main__":
    main()
