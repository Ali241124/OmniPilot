"""HITL gate (Phase 8) — the postures that answer a safety ASK.

AutoGate is deterministic; ConsoleGate never approves from a pipe;
UIServerGate blocks on a `TaskRegistry` event until the UI answers.
"""
import threading
import time

from omnipilot.hitl import (
    AutoGate, ConsoleGate, UIServerGate, GateDecision, make_gate)
from omnipilot.safety import ActionVerdict, ASK
from omnipilot.state.task_state import Task, TaskStep


def _ask(reason="sensitive action: send mail") -> ActionVerdict:
    return ActionVerdict(ASK, reason, "sensitive")


def _task_step(index=0, surface="browser", text="send the draft email") -> tuple:
    task = Task(instruction="x", task_id="abc123")
    return task, TaskStep(index=index, description=text, surface=surface)


# ---- GateDecision -----------------------------------------------------------

def test_gate_decision_helpers():
    assert GateDecision.approve("ok").approved
    d = GateDecision.decline("no")
    assert not d.approved and d.note == "no"


# ---- AutoGate ---------------------------------------------------------------

def test_auto_gate_approve_records_every_ask():
    g = AutoGate(approve=True)
    task, step = _task_step()
    d = g.decide(task, step, _ask())
    assert d.approved and d.note == "auto-approve"
    assert g.asks[0] == ("abc123", 0, "ask", "sensitive action: send mail")


def test_auto_gate_decline():
    g = AutoGate(approve=False)
    task, step = _task_step()
    d = g.decide(task, step, _ask())
    assert not d.approved


# ---- ConsoleGate ------------------------------------------------------------

def test_console_gate_declines_non_interactive_input(capsys):
    import io, sys
    real_stdin = sys.stdin
    sys.stdin = io.StringIO("")            # a pipe, not a TTY
    try:
        g = ConsoleGate()
        task, step = _task_step()
        d = g.decide(task, step, _ask())
    finally:
        sys.stdin = real_stdin
    assert not d.approved and d.note == "non-interactive terminal"
    out = capsys.readouterr().out
    assert "Safety check" in out
    assert "no interactive terminal" in out


def test_console_gate_approves_y_on_a_tty(monkeypatch, capsys):
    import builtins
    g = ConsoleGate()

    class _TTY:
        def isatty(self):
            return True

    monkeypatch.setattr("sys.stdin", _TTY())
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    task, step = _task_step()
    d = g.decide(task, step, _ask())
    assert d.approved and d.note == "console-approved"


def test_console_gate_declines_n_on_a_tty(monkeypatch):
    import builtins

    class _TTY:
        def isatty(self):
            return True

    monkeypatch.setattr("sys.stdin", _TTY())
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    g = ConsoleGate()
    task, step = _task_step()
    d = g.decide(task, step, _ask())
    assert not d.approved


# ---- make_gate ------------------------------------------------------------

class _Args:
    def __init__(self, hitl=False, auto_approve=False):
        self.hitl = hitl
        self.auto_approve = auto_approve


def test_make_gate_prioritizes_auto_approve():
    assert isinstance(make_gate(_Args(hitl=True, auto_approve=True)), AutoGate)
    assert isinstance(make_gate(_Args(hitl=True)), ConsoleGate)
    assert isinstance(make_gate(_Args()), AutoGate)
    default = make_gate(_Args())
    assert not default.approve   # no flag → ASKs are declined, never waved through


# ---- UIServerGate -------------------------------------------------------------

def test_ui_gate_blocks_until_the_registry_answers():
    from omnipilot.ui.registry import TaskRegistry
    reg = TaskRegistry()
    g = UIServerGate(reg, timeout=10)
    task, step = _task_step()
    started = threading.Event()

    def decider():
        started.wait(5)
        reg.answer(task.task_id, True, "ui-approved")

    t = threading.Thread(target=decider)
    t.start()
    d0 = time.monotonic()
    d = g.decide(task, step, _ask())
    t.join()
    assert d.approved and d.note == "ui-approved"
    assert time.monotonic() - d0 >= 0.5    # actually waited for the answer
    assert reg.pending_questions() == []


def test_ui_gate_times_out_and_declines():
    from omnipilot.ui.registry import TaskRegistry
    reg = TaskRegistry()
    g = UIServerGate(reg, timeout=0.3)
    task, step = _task_step()
    d = g.decide(task, step, _ask())
    assert not d.approved and "timed out" in d.note
    assert reg.pending_questions() == []


def test_ui_gate_publishes_a_readable_question():
    from omnipilot.ui.registry import TaskRegistry
    reg = TaskRegistry()
    g = UIServerGate(reg, timeout=0.2)
    task, step = _task_step(index=4, surface="browser")
    seen = {}

    def watcher():
        for _ in range(50):
            if reg.pending_questions():
                seen.update(reg.pending_questions()[0])
                break
            time.sleep(0.01)

    t = threading.Thread(target=watcher)
    t.start()
    d = g.decide(task, step, _ask(reason="live desktop input"))
    t.join()
    assert seen["task_id"] == "abc123"
    assert seen["step_index"] == 4
    assert seen["step_surface"] == "browser"
    assert not d.approved  # the watcher read it but never answered → timeout
