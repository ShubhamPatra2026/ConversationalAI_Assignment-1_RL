"""SQLite database for the library (synthetic data only).

Tables
------
members, books, copies, loans, reservations, charges, payments,
idempotency (dedupe of mutating tool calls), plus memory tables created by
memory.py. All dates are ISO strings and come from the *session date*, never
from the wall clock, so that runs are reproducible and rule versions line up.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS members (
    member_id TEXT PRIMARY KEY, name TEXT, email TEXT, home_branch TEXT,
    status TEXT DEFAULT 'active', joined TEXT, pin TEXT
);
CREATE TABLE IF NOT EXISTS books (
    book_id TEXT PRIMARY KEY, title TEXT, author TEXT, genre TEXT, year INTEGER, isbn TEXT
);
CREATE TABLE IF NOT EXISTS copies (
    copy_id TEXT PRIMARY KEY, book_id TEXT, branch TEXT, status TEXT
);
CREATE TABLE IF NOT EXISTS loans (
    loan_id TEXT PRIMARY KEY, member_id TEXT, copy_id TEXT, book_id TEXT,
    checkout_date TEXT, due_date TEXT, returned_date TEXT, renewals INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS reservations (
    res_id TEXT PRIMARY KEY, member_id TEXT, book_id TEXT, branch TEXT, status TEXT,
    created_date TEXT, ready_date TEXT, pickup_deadline TEXT, copy_id TEXT,
    cancelled_date TEXT, cancel_fee REAL DEFAULT 0, rule_citation TEXT
);
CREATE TABLE IF NOT EXISTS charges (
    charge_id INTEGER PRIMARY KEY AUTOINCREMENT, member_id TEXT, amount REAL,
    reason TEXT, date TEXT, rule_citation TEXT
);
CREATE TABLE IF NOT EXISTS payments (
    payment_id INTEGER PRIMARY KEY AUTOINCREMENT, member_id TEXT, amount REAL, date TEXT
);
CREATE TABLE IF NOT EXISTS idempotency (
    key TEXT PRIMARY KEY, tool TEXT, member_id TEXT, result_json TEXT, created TEXT
);
CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value INTEGER);
"""

BRANCHES = ["Central", "North", "South"]

SEED_MEMBERS = [
    # member_id, name, email, home_branch, status, joined, pin
    ("M1001", "Asha Rao", "asha.rao@example.com", "Central", "active", "2024-03-10", "1111"),
    ("M1002", "Ravi Kumar", "ravi.k@example.com", "North", "active", "2025-01-22", "2222"),
    ("M1003", "Meera Iyer", "meera.i@example.com", "South", "active", "2023-07-05", "3333"),
    ("M1004", "Dev Patel", "dev.p@example.com", "Central", "suspended", "2022-11-30", "4444"),
    ("M1005", "Kiran Shah", "kiran.s@example.com", "North", "active", "2026-02-14", "5555"),
]

SEED_BOOKS = [
    ("B001", "The Silent Library", "Anita Desai", "Mystery", 2019, "978-0-00-000001-1"),
    ("B002", "Data Science for Everyone", "R. Menon", "Technology", 2022, "978-0-00-000002-8"),
    ("B003", "Monsoon Tales", "K. Narayan", "Fiction", 2015, "978-0-00-000003-5"),
    ("B004", "Learning Python the Calm Way", "S. Gupta", "Technology", 2023, "978-0-00-000004-2"),
    ("B005", "History of the Deccan", "P. Rao", "History", 2011, "978-0-00-000005-9"),
    ("B006", "The Last Bookshop", "Leela Thomas", "Fiction", 2021, "978-0-00-000006-6"),
    ("B007", "Murder at Marine Drive", "Anita Desai", "Mystery", 2021, "978-0-00-000007-3"),
    ("B008", "Deep Learning Basics", "R. Menon", "Technology", 2024, "978-0-00-000008-0"),
    ("B009", "Spices and Stories", "Farah Khan", "Cookery", 2018, "978-0-00-000009-7"),
    ("B010", "The Mountain Path", "Tenzing D.", "Travel", 2016, "978-0-00-000010-3"),
    ("B011", "Conversational AI in Practice", "J. Bose", "Technology", 2025, "978-0-00-000011-0"),
    ("B012", "Children of the Coast", "Leela Thomas", "Fiction", 2017, "978-0-00-000012-7"),
    ("B013", "Stars Over Hampi", "M. Kulkarni", "History", 2020, "978-0-00-000013-4"),
    ("B014", "The Quiet Detective", "Anita Desai", "Mystery", 2024, "978-0-00-000014-1"),
    ("B015", "Yoga for Busy People", "N. Iyer", "Health", 2019, "978-0-00-000015-8"),
]

# copy_id, book_id, branch, status
SEED_COPIES = [
    ("C001a", "B001", "Central", "available"), ("C001b", "B001", "North", "on_loan"),
    ("C002a", "B002", "Central", "on_loan"), ("C002b", "B002", "South", "available"),
    ("C003a", "B003", "North", "available"), ("C003b", "B003", "South", "available"),
    ("C004a", "B004", "Central", "on_loan"),
    ("C005a", "B005", "South", "available"),
    ("C006a", "B006", "Central", "available"), ("C006b", "B006", "North", "available"),
    ("C007a", "B007", "Central", "on_loan"), ("C007b", "B007", "South", "on_loan"),
    ("C008a", "B008", "North", "available"),
    ("C009a", "B009", "South", "available"),
    ("C010a", "B010", "Central", "available"),
    ("C011a", "B011", "Central", "on_loan"), ("C011b", "B011", "North", "available"),
    ("C012a", "B012", "South", "available"),
    ("C013a", "B013", "North", "available"),
    ("C014a", "B014", "Central", "on_loan"),
    ("C015a", "B015", "South", "available"),
]

# loan_id, member_id, copy_id, book_id, checkout, due, returned, renewals
SEED_LOANS = [
    # Asha: one loan due 2026-11-20 (overdue across the 1-Dec fine change), one on time
    ("L5001", "M1001", "C002a", "B002", "2026-11-06", "2026-11-20", None, 0),
    ("L5002", "M1001", "C014a", "B014", "2026-11-28", "2026-12-19", None, 1),
    # Ravi: on-time loan, already renewed twice (limit test)
    ("L5003", "M1002", "C004a", "B004", "2026-11-01", "2026-12-12", None, 2),
    ("L5004", "M1002", "C001b", "B001", "2026-11-25", "2026-12-16", None, 0),
    # Meera: long overdue -> high fines (blocked by FINE_BLOCK_THRESHOLD)
    ("L5005", "M1003", "C007a", "B007", "2026-09-01", "2026-09-15", None, 0),
    ("L5006", "M1003", "C007b", "B007", "2026-09-01", "2026-09-15", None, 0),
    ("L5007", "M1003", "C011a", "B011", "2026-08-01", "2026-08-15", None, 0),
    # Returned late historically (fine already fixed)
    ("L5008", "M1005", "C010a", "B010", "2026-10-01", "2026-10-15", "2026-10-20", 0),
]

# res_id, member_id, book_id, branch, status, created, ready, deadline, copy_id
SEED_RES = [
    ("R7001", "M1002", "B006", "North", "ready", "2026-11-28", "2026-11-28", "2026-12-05", "C006b"),
    ("R7002", "M1005", "B007", "Central", "queued", "2026-11-20", None, None, None),
]

SEED_PAYMENTS = [("M1005", 10.0, "2026-10-21")]


def connect(path: str) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10, isolation_level=None, check_same_thread=False)  # autocommit; explicit txns
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection):
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def init_db(path: str, reset: bool = False) -> sqlite3.Connection:
    if reset and Path(path).exists():
        for suffix in ("", "-wal", "-shm"):
            p = Path(path + suffix)
            if p.exists():
                p.unlink()
    conn = connect(path)
    conn.executescript(SCHEMA)
    if conn.execute("SELECT COUNT(*) FROM members").fetchone()[0] == 0:
        seed(conn)
    return conn


def seed(conn: sqlite3.Connection):
    with transaction(conn):
        conn.executemany("INSERT INTO members VALUES (?,?,?,?,?,?,?)", SEED_MEMBERS)
        conn.executemany("INSERT INTO books VALUES (?,?,?,?,?,?)", SEED_BOOKS)
        conn.executemany("INSERT INTO copies VALUES (?,?,?,?)", SEED_COPIES)
        conn.executemany("INSERT INTO loans VALUES (?,?,?,?,?,?,?,?)", SEED_LOANS)
        for r in SEED_RES:
            conn.execute(
                "INSERT INTO reservations (res_id, member_id, book_id, branch, status, created_date, ready_date, pickup_deadline, copy_id) VALUES (?,?,?,?,?,?,?,?,?)",
                r,
            )
        # copy C006b is on hold for R7001
        conn.execute("UPDATE copies SET status='on_hold' WHERE copy_id='C006b'")
        conn.executemany("INSERT INTO payments (member_id, amount, date) VALUES (?,?,?)", SEED_PAYMENTS)
        conn.execute("INSERT INTO counters VALUES ('reservation', 7100)")


def next_id(conn: sqlite3.Connection, name: str, prefix: str) -> str:
    conn.execute("UPDATE counters SET value = value + 1 WHERE name=?", (name,))
    v = conn.execute("SELECT value FROM counters WHERE name=?", (name,)).fetchone()[0]
    return f"{prefix}{v}"


def rows(cur) -> list[dict]:
    return [dict(r) for r in cur.fetchall()]
