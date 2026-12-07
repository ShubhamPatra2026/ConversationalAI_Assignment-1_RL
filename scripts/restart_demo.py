"""Task 3(d): an interrupted task continues from saved state after a restart,
and a repeated confirmation never creates a duplicate change.

Step 1  process A: member asks to reserve -> preview -> state saved -> process A is KILLED (os._exit)
Step 2  process B (fresh program start, same date): loads saved state, asks to confirm, member says yes -> applied once
Step 3  process C: simulates a crash AFTER the DB commit but BEFORE the state was updated -> member says yes again
        -> idempotency key detects it -> "already made earlier", still exactly one reservation.

  python scripts/restart_demo.py
"""
import os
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

D = RESULTS_DIR / "restart_demo_data"

CHILD = r'''
import sys, os, json
sys.path.insert(0, {root!r})
from servicemate.console import utf8_console
utf8_console()
from servicemate.agent import ServiceMate
from servicemate.config import get_settings
s = get_settings(); s.db_path = {db!r}; s.state_dir = {st!r}
sm = ServiceMate("M1001", "2026-12-14", s, run_tag="restart_demo")
print("BOT(opening):", sm.opening())
for t in {turns!r}:
    print("USER:", t); r = sm.handle(t); print("BOT:", r.reply)
if {kill!r}:
    print("*** simulating crash: killing the process without any clean-up ***", flush=True)
    os._exit(1)
sm.close()
'''


def run(turns, kill=False):
    code = CHILD.format(root=str(ROOT), db=str(D / "library.db"), st=str(D / "state"), turns=turns, kill=kill)
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(p.stdout.strip())
    if p.returncode and not kill:
        print(p.stderr)


def count():
    c = sqlite3.connect(D / "library.db")
    try:
        return c.execute("SELECT COUNT(*) FROM reservations WHERE member_id='M1001' AND book_id='B003'").fetchone()[0]
    finally:
        c.close()                       # do not keep the file open (Windows)


def main():
    reset_dir(D)                       # Windows-safe folder reset
    shutil.copy(ROOT / "data" / "rules.json", D / "rules.json")
    print("\n--- Process A: request, then crash before confirming ---")
    run(["Reserve Monsoon Tales at North"], kill=True)
    print(f"reservations in DB: {count()}  (nothing applied yet)")
    saved = (D / "state" / "M1001.json").read_text(encoding="utf-8")
    print("\n--- Process B: fresh start, resumes from saved state ---")
    run(["yes"])
    print(f"reservations in DB: {count()}")
    print("\n--- Process C: crash happened after commit but before state save -> member confirms again ---")
    (D / "state" / "M1001.json").write_text(saved, encoding="utf-8")          # restore the pre-apply state file
    run(["yes"])
    n = count()
    print(f"reservations in DB: {n}  -> {'OK, no duplicate' if n == 1 else 'DUPLICATE!'}")


if __name__ == "__main__":
    main()
