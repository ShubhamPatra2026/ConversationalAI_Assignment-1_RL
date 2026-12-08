"""One-step model setup for a team member or examiner: asks for YOUR OWN API key (input hidden),
writes it into .env (created from .env.example if missing), switches the provider on, and tests it.
The key is stored only in .env on this computer; .env is in .gitignore and is never committed.

  python scripts/set_api_key.py            # Google AI Studio key (free: aistudio.google.com -> Get API key)
  python scripts/set_api_key.py --mock     # no key: switch back to the offline mock
"""
import argparse
import getpass
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV, EXAMPLE = ROOT / ".env", ROOT / ".env.example"


def set_var(text: str, name: str, value: str) -> str:
    line = f"{name}={value}"
    if re.search(rf"(?m)^{name}=.*$", text):
        return re.sub(rf"(?m)^{name}=.*$", lambda m: line, text)
    return text.rstrip("\n") + "\n" + line + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="use the offline mock (no key)")
    a = ap.parse_args()
    if not ENV.exists():
        shutil.copy(EXAMPLE, ENV)
        print("Created .env from .env.example")
    text = ENV.read_text(encoding="utf-8")
    if a.mock:
        ENV.write_text(set_var(text, "SM_PROVIDER", "mock"), encoding="utf-8")
        print("Switched to the offline mock (no key needed).")
        return
    key = getpass.getpass("Paste your Google AI Studio API key (input hidden): ").strip()
    if not key:
        sys.exit("No key entered - nothing changed.")
    text = set_var(text, "SM_API_KEY", key)
    text = set_var(text, "SM_PROVIDER", "openai_compat")
    ENV.write_text(text, encoding="utf-8")
    print("Saved to .env (not committed - .env is in .gitignore). Testing the model endpoint...")
    code = ("from servicemate.config import get_settings; from servicemate.llm import make_client; "
            "s = get_settings(); h = make_client(s).health_check(); "
            "print(('OK - ' + s.model + ' answers') if h['ok'] else ('FAILED: ' + str(h['error'])))")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT)       # new process: reads the new .env


if __name__ == "__main__":
    main()
