"""Task 4(c) / OI-07: the returning customer of the test plan (cases RC1-RC4), each
session run as a SEPARATE PROGRAM START (its own Python process) on its own date.
Between the sessions the script prints what is stored in long-term memory, so the
video / appendix can show that memory survives real restarts, is updated, and forgets.

  python scripts/returning_customer_demo.py
  (with a real model: set SM_PROVIDER / SM_BASE_URL / SM_MODEL / SM_API_KEY in .env first)

The same sessions also run as separate processes inside the test runner with
  python eval/run_tests.py --tag final_react --isolate-sessions
"""
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from servicemate.config import RESULTS_DIR  # noqa: E402
from servicemate.fsutil import reset_dir  # noqa: E402
from servicemate.console import utf8_console  # noqa: E402

utf8_console()                 # ₹ must print on Windows consoles and pipes too

D = RESULTS_DIR / "returning_customer_demo_data"

CHILD = r'''
import os, sys
sys.path.insert(0, {root!r})
from servicemate.console import utf8_console
utf8_console()
from servicemate.agent import ServiceMate
from servicemate.config import get_settings
s = get_settings(); s.db_path = {db!r}; s.state_dir = {st!r}
sm = ServiceMate({member!r}, {date!r}, s, run_tag="returning_customer_demo", case_id={case!r})
print(f"[process id {{os.getpid()}}, session date {date}]")
print("BOT(opening):", sm.opening())
for t in {turns!r}:
    print("USER:", t)
    print("BOT:", sm.handle(t).reply)
sm.close()
'''


def memory_now(member: str) -> str:
    p = D / "memory.db"
    if not p.exists():
        return "(no memory store yet)"
    c = sqlite3.connect(p)
    try:
        facts = c.execute("SELECT key, value, status, updated_date FROM facts WHERE member_id=? ORDER BY key, fact_id",
                          (member,)).fetchall()
        eps = c.execute("SELECT date, text FROM episodes WHERE member_id=? ORDER BY ep_id", (member,)).fetchall()
    except sqlite3.Error as e:
        return f"(could not read memory: {e})"
    finally:
        c.close()
    lines = [f"  fact    {k} = {v}  [{st}, updated {u}]" for k, v, st, u in facts] or ["  (no facts)"]
    lines += [f"  episode {d}: {t}" for d, t in eps]
    return "\n".join(lines)


def main():
    plan = json.loads((ROOT / "tests" / "test_cases.json").read_text(encoding="utf-8"))
    series = [c for c in plan["cases"] if c.get("series") == "RC"]
    reset_dir(D)
    shutil.copy(ROOT / "data" / "rules.json", D / "rules.json")
    member = series[0]["member"]
    for c in series:
        for sess in c["sessions"]:
            print("\n" + "=" * 90)
            print(f"{c['id']}  - new program start - member {member}, date {sess['date']}")
            print("=" * 90)
            code = CHILD.format(root=str(ROOT), db=str(D / "library.db"), st=str(D / "state"), member=member,
                                date=sess["date"], turns=sess["turns"], case=c["id"])
            p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8",
                               errors="replace")
            print(p.stdout.strip())
            if p.returncode:
                print(p.stderr)
                sys.exit(p.returncode)
            print(f"\n--- long-term memory after {c['id']} (read from {D.name}/memory.db) ---")
            print(memory_now(member))


if __name__ == "__main__":
    main()
