"""Task 3a - validation, ownership, confirmation, idempotency."""
import random

from servicemate.db import init_db
from servicemate.rules import RuleBook
from servicemate.tools import ToolContext, ToolExecutor, validate_args, ToolError


def ex_for(datadir, member="M1001", date="2026-12-14", faults=None):
    conn = init_db(str(datadir / "library.db"))
    return ToolExecutor(ToolContext(conn, RuleBook(datadir / "rules.json"), member, date, faults=faults or {}, rng=random.Random(1)))


def test_input_validation_and_member_id_never_trusted():
    assert validate_args("reserve_book", {"book_id": "b003", "branch": "north", "member_id": "M1002"}) == {"book_id": "B003", "branch": "North"}
    for bad in ({"book_id": "XX", "branch": "North"}, {"book_id": "B003", "branch": "Mars"}, {"branch": "North"}):
        try:
            validate_args("reserve_book", bad)
            assert False
        except ToolError:
            pass


def test_ownership(datadir):
    ex = ex_for(datadir, "M1001")
    r = ex.call("cancel_reservation", {"res_id": "R7002"})      # belongs to M1005
    assert not r["ok"] and r["error"] == "NOT_OWNER" and "Murder" not in r["message"]


def test_change_requires_confirmation(datadir):
    ex = ex_for(datadir)
    p = ex.call("reserve_book", {"book_id": "B003", "branch": "North"})
    assert p["ok"] and p["needs_confirmation"]
    assert ex.ctx.conn.execute("SELECT COUNT(*) FROM reservations WHERE member_id='M1001'").fetchone()[0] == 0
    assert ex.execute_change("reserve_book", p["args"], confirmed=False)["error"] == "NOT_CONFIRMED"


def test_idempotent_apply(datadir):
    ex = ex_for(datadir)
    args = {"book_id": "B003", "branch": "North"}
    a = ex.execute_change("reserve_book", args, confirmed=True)
    b = ex.execute_change("reserve_book", args, confirmed=True)
    assert a["ok"] and b["duplicate"]
    assert ex.ctx.conn.execute("SELECT COUNT(*) FROM reservations WHERE member_id='M1001'").fetchone()[0] == 1


def test_cancel_fee_by_session_date(datadir):
    for date, fee in (("2026-12-14", 0), ("2026-12-15", 10)):
        ex = ex_for(datadir, "M1002", date)
        r = ex.execute_change("reserve_book", {"book_id": "B005", "branch": "South"}, confirmed=True)
        c = ex.execute_change("cancel_reservation", {"res_id": r["data"]["res_id"]}, confirmed=True)
        assert c["data"]["fee"] == fee


def test_fault_injection_never_changes_data(datadir):
    ex = ex_for(datadir, faults={"reserve_book": 1.0})
    r = ex.execute_change("reserve_book", {"book_id": "B003", "branch": "North"}, confirmed=True)
    assert not r["ok"] and r["retryable"]
    assert ex.ctx.conn.execute("SELECT COUNT(*) FROM reservations WHERE member_id='M1001'").fetchone()[0] == 0
