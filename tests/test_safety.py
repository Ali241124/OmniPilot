"""Safety policy (Phase 8) — the pure rule book behind every action.

`SafetyPolicy.check()` returns ALLOW / ASK / DENY. These tests pin the
priority order: deny list beats live input beats sensitive keywords;
approvals are remembered per step index so a retry doesn't ask twice.
"""
from omnipilot.safety import (
    SafetyPolicy, ActionVerdict, ALLOW, ASK, DENY)
from omnipilot.state.task_state import Task, TaskStep


def _step(index: int, surface: str, text: str) -> TaskStep:
    return TaskStep(index=index, description=text, surface=surface)


# ---- deny list always wins -------------------------------------------------

def test_destructive_is_denied_even_when_live():
    p = SafetyPolicy(live=True)
    s = _step(0, "file", "delete the output folder and its contents")
    v = p.check(s, {})
    assert v.decision == DENY
    assert "deny list" in v.reason


def test_destructive_is_denied_in_dry_run():
    p = SafetyPolicy(live=False)
    s = _step(0, "file", "uninstall chrome")
    assert p.check(s, {}).decision == DENY


def test_deny_beats_sensitive():
    p = SafetyPolicy()
    # "send" is sensitive, "delete" is destructive — deny must win.
    s = _step(0, "file", "send the report after you delete the backup")
    assert p.check(s, {}).decision == DENY


# ---- live desktop input ----------------------------------------------------

def test_live_desktop_step_is_asked_when_live():
    p = SafetyPolicy(live=True)
    s = _step(1, "desktop", "click the save button in the app")
    v = p.check(s, {})
    assert v.decision == ASK
    assert "live desktop" in v.reason


def test_desktop_live_wording_denied_in_dry_run():
    p = SafetyPolicy(live=False)
    s = _step(1, "desktop", "do a live click on the start menu")
    v = p.check(s, {})
    assert v.decision == DENY
    assert "dry-run" in v.reason


def test_desktop_step_without_live_wording_is_routine_in_dry_run():
    p = SafetyPolicy(live=False)
    s = _step(1, "desktop", "capture the screen and read the clock")
    assert p.check(s, {}).decision == ALLOW


# ---- sensitive keywords ------------------------------------------------------

def test_sensitive_action_is_asked():
    p = SafetyPolicy()
    s = _step(2, "browser", "click send on the email draft")
    v = p.check(s, {})
    assert v.decision == ASK
    assert "sensitive" in v.reason


def test_approval_is_remembered_per_step_index():
    p = SafetyPolicy()
    s = _step(2, "browser", "click send on the email draft")
    ctx: dict = {}
    assert p.check(s, ctx).decision == ASK
    SafetyPolicy.remember_approval(s, ctx)
    # retry of the same step — no second question
    assert p.check(s, ctx).decision == ALLOW
    # a different step index is still asked
    s2 = _step(3, "browser", "click send on the email draft")
    assert p.check(s2, ctx).decision == ASK


def test_routine_action_is_allowed():
    p = SafetyPolicy()
    s = _step(0, "browser", "open example.com and read the title")
    v = p.check(s, {})
    assert v.decision == ALLOW
    assert v.level == "routine"


def test_verdict_to_dict_roundtrip():
    v = ActionVerdict(ASK, "sensitive action: send mail", "sensitive")
    d = v.to_dict()
    assert d == {"decision": "ask", "reason": v.reason, "level": "sensitive"}
    assert v.allowed


def test_describe_reports_posture():
    p = SafetyPolicy(live=True)
    assert "live-input=live" in p.describe()
    assert "live-input=dry-run" in SafetyPolicy().describe()


def test_custom_patterns_replace_defaults():
    import re
    p = SafetyPolicy(deny_patterns=[re.compile(r"banana")],
                    sensitive_patterns=[re.compile(r"apple")])
    assert p.check(_step(0, "file", "eat a banana"), {}).decision == DENY
    assert p.check(_step(0, "file", "send an apple to the lab"), {}).decision == ASK
