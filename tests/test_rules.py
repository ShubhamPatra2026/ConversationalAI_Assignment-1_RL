"""Special challenge 5 - rule versions by date (incl. edge cases)."""
import json

import pytest

from servicemate.rules import RuleBook, RuleError


def test_version_boundaries(datadir):
    rb = RuleBook(datadir / "rules.json")
    assert rb.value("RESERVATION_CANCEL_FEE", "2026-12-14") == 0
    assert rb.value("RESERVATION_CANCEL_FEE", "2026-12-15") == 10      # inclusive on the change date
    assert rb.value("LOAN_PERIOD_DAYS", "2026-11-30") == 14
    assert rb.value("LOAN_PERIOD_DAYS", "2026-12-01") == 21
    assert rb.get("MAX_RENEWALS", "2026-12-14").valid_to.isoformat() == "2026-12-15"


def test_fine_spanning_rate_change_is_not_retroactive(datadir):
    rb = RuleBook(datadir / "rules.json")
    f = rb.compute_overdue_fine("2026-11-20", "2026-12-05")
    assert f["breakdown"]["v1"]["days"] == 10 and f["breakdown"]["v2"]["days"] == 5
    assert f["amount"] == 10 * 2 + 5 * 5


def test_cap_uses_session_date_version(datadir):
    rb = RuleBook(datadir / "rules.json")
    assert rb.compute_overdue_fine("2026-09-15", "2026-11-30")["amount"] == 100
    assert rb.compute_overdue_fine("2026-09-15", "2026-12-01")["amount"] == 150


def test_upcoming_changes(datadir):
    rb = RuleBook(datadir / "rules.json")
    ids = [u["rule_id"] for u in rb.upcoming("2026-12-10", 10)]
    assert "RESERVATION_CANCEL_FEE" in ids and "HOLD_PICKUP_DAYS" not in ids


def test_invalid_rule_file_rejected(datadir):
    p = datadir / "rules.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["rules"][0]["versions"].append({"version": "vX", "valid_from": "2026-12-01", "value": 9})
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RuleError):
        RuleBook(p)


def test_admin_add_version(datadir):
    rb = RuleBook(datadir / "rules.json")
    rb.add_version("RESERVATION_CANCEL_FEE", "2027-03-01", 20)
    assert RuleBook(datadir / "rules.json").value("RESERVATION_CANCEL_FEE", "2027-03-01") == 20
    assert rb.value("RESERVATION_CANCEL_FEE", "2027-02-28") == 10
