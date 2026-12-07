"""Task 1(d): print the full agent lifecycle (understand -> plan -> act ->
observe -> respond) with tokens per step, for chosen requests, using REAL
output from the system. Uses a fresh demo data directory.

  python scripts/lifecycle_demo.py                 # mock model
  SM_PROVIDER=openai_compat SM_MODEL=llama-3.1-8b-instant SM_API_KEY=... python scripts/lifecycle_demo.py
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
from servicemate.console import utf8_console  # noqa: E402

utf8_console()                 # ₹ must print on Windows consoles and pipes too

REQUESTS = [
    ("M1001", "2026-12-15", ["What is the cancellation fee?"]),                       # workflow (1 tool)
    ("M1001", "2026-12-15", ["Reserve Monsoon Tales at North", "yes"]),               # multi-step ReAct + confirm
    ("M1002", "2026-12-15", ["cancel my reservation for The Last Bookshop"]),         # ReAct: account lookup -> preview/explain
    ("M1001", "2026-12-15", ["Tell me a joke"]),                                      # no agent needed
]


def main():
    d = RESULTS_DIR / "lifecycle_demo_data"
    reset_dir(d)                       # Windows-safe folder reset
    shutil.copy(ROOT / "data" / "rules.json", d / "rules.json")
    out = []
    for member, date, turns in REQUESTS:
        s = get_settings()
        s.db_path, s.state_dir = str(d / "library.db"), str(d / "state")
        sm = ServiceMate(member, date, s, run_tag="lifecycle_demo", fresh_session=True)
        for t in turns:
            r = sm.handle(t)
            print("=" * 100)
            print(f"[{member} @ {date}]  USER: {t}")
            print(f"{'#':>2} {'stage':<10} {'tokens':>7}  detail")
            for i, st in enumerate(r.lifecycle, 1):
                det = st["detail"] if isinstance(st["detail"], str) else json.dumps(st["detail"], default=str)
                print(f"{i:>2} {st['stage']:<10} {st['tokens']:>7}  {det[:150]}")
            print(f"   TOTAL  llm_calls={r.tokens['calls']} prompt={r.tokens['prompt']} completion={r.tokens['completion']} latency={r.latency_ms}ms")
            out.append({"member": member, "date": date, "user": t, "lifecycle": r.lifecycle, "tokens": r.tokens, "reply": r.reply})
        sm.close()
    p = RESULTS_DIR / "lifecycle_demo.json"
    p.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved {p}")


if __name__ == "__main__":
    main()
