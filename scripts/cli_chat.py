"""Terminal chat (fallback when a browser/port is not available, e.g. on a VDI).

  python scripts/cli_chat.py --member M1001 --date 2026-12-15
Commands: /trace (lifecycle of last turn)  /state  /memory  /quit
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from servicemate.agent import ServiceMate  # noqa: E402
from servicemate.console import utf8_console  # noqa: E402

utf8_console()                 # ₹ must print on Windows consoles and pipes too


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", default="M1001")
    ap.add_argument("--date", default="2026-12-14")
    a = ap.parse_args()
    sm = ServiceMate(a.member, a.date, run_tag="cli")
    print(f"[ServiceMate | member {a.member} | session date {a.date} | model {sm.llm.model}]")
    if not sm.llm.status.get("ok", True):
        print(f"!! WARNING: model endpoint not working ({sm.llm.status.get('error')}). "
              "Replies come from the rule-based fallback - they are NOT model results.")
    print("BOT:", sm.opening())
    last = None
    while True:
        try:
            t = input("YOU: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not t:
            continue
        if t == "/quit":
            break
        if t == "/trace" and last:
            for s in last.lifecycle:
                print(f"  {s['stage']:<9} {s['tokens']:>6}  {json.dumps(s['detail'], default=str)[:140]}")
            print("  tokens:", last.tokens)
            continue
        if t == "/state":
            print(json.dumps(sm.st.snapshot(), indent=1, default=str))
            continue
        if t == "/memory":
            print(json.dumps(sm.ltm.all_for(sm.member_id), indent=1))
            continue
        last = sm.handle(t)
        for w in last.warnings:
            print("!! WARNING:", w)
        print("BOT:", last.reply)
    sm.close()


if __name__ == "__main__":
    main()
