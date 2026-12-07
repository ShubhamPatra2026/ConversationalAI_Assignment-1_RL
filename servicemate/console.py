"""Make console output safe on Windows.

When a script's output goes to a pipe or file on Windows (e.g. inside pytest or
`script > out.txt`), Python uses the legacy 'cp1252' code page, which has no ₹
sign, so printing a fee crashes with UnicodeEncodeError. utf8_console() switches
stdout/stderr to UTF-8 (unprintable characters are replaced, never fatal).
"""
import sys


def utf8_console():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:      # not a reconfigurable text stream (e.g. some IDE consoles) - leave it
            pass
