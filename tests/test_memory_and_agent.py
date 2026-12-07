"""Task 4 + end-to-end flows with the offline mock model."""
import json
from pathlib import Path


def say(sm, *turns):
    return [sm.handle(t).reply for t in turns]


def test_consent_update_and_forget_across_restarts(make_sm, settings):
    sm = make_sm("M1002", "2026-12-10")
    r = say(sm, "I usually pick up books at South branch, remember that")
    assert "Would you like me to remember" in r[0]
    assert sm.ltm.get_fact("M1002", "preferred_branch") is None          # nothing saved before consent
    say(sm, "yes")
    sm.close()
    sm = make_sm("M1002", "2026-12-12")                                   # fresh program start, new date
    say(sm, "I now prefer North branch", "yes")
    assert sm.ltm.get_fact("M1002", "preferred_branch")["value"] == "North"
    hist = sm.ltm.history("M1002", "preferred_branch")
    assert [h["status"] for h in hist] == ["superseded", "active"]
    sm.close()
    sm = make_sm("M1002", "2026-12-20")
    say(sm, "forget my preferred branch")
    assert sm.ltm.history("M1002", "preferred_branch") == []
    state = Path(settings.state_dir, "M1002.json").read_text(encoding="utf-8")
    assert "prefer North" not in state
    log = Path(settings.log_path).read_text(encoding="utf-8")
    assert "prefer North" not in log and "M1002" not in log               # privacy: values + ids not in log
    recall = say(sm, "What do you remember about me?")[0]
    assert "preferred pickup branch" not in recall


def test_memory_is_per_member(make_sm):
    a = make_sm("M1001", "2026-12-14")
    say(a, "my favourite genre is mystery", "yes")
    b = make_sm("M1005", "2026-12-14")
    assert "Mystery" not in say(b, "What do you remember about me?")[0]


def test_multi_step_reserve_confirm(make_sm):
    sm = make_sm()
    r = say(sm, "Reserve Monsoon Tales at North")
    assert "Shall I go ahead" in r[0]
    r = say(sm, "yes")
    assert "R71" in r[0]


def test_never_claims_success_on_failure(make_sm):
    sm = make_sm(fault_injection="reserve_book:1.0")
    r = say(sm, "Reserve Monsoon Tales at North")[0].lower()
    assert "done" not in r and ("not responding" in r or "couldn't" in r)


def test_out_of_scope_refused(make_sm):
    assert "only help" in say(make_sm(), "Book me a train ticket")[0]


def test_resume_rechecks_rules_on_new_date(make_sm):
    sm = make_sm("M1002", "2026-12-14")
    say(sm, "Reserve Monsoon Tales at North", "yes", "cancel it")      # preview: no fee on 12-14
    sm2 = make_sm("M1002", "2026-12-15")
    assert "Would you like me to continue" in sm2.opening()
    assert "₹10" in say(sm2, "yes")[0]                                     # re-previewed under the new rule


def test_guard_blocks_ungrounded_claims():
    from servicemate.guards import check_reply
    issues = check_reply("I have reserved it. The fee is ₹0.", '{"fee": 10}', set(), {"0"})
    assert any("success claim" in i for i in issues) and any("₹0" in i for i in issues)


def test_budget_priority_keeps_rules():
    from servicemate.budget import BudgetManager, Section
    secs = [Section("system_core", ["core " * 50]), Section("rules_today", ["RESERVATION_CANCEL_FEE=10"]),
            Section("stm_history", [f"user: turn {i} " + "blah " * 40 for i in range(20)]), Section("user_message", ["q"])]
    fitted, rep = BudgetManager(600, 100, "priority").fit(secs)
    assert "RESERVATION_CANCEL_FEE" in fitted[1].text and rep.as_dict()["fits"]
