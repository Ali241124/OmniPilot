"""Human-in-the-loop gate (Phase 8).

The gate services `ASK` verdicts from the safety policy. It is deliberately
an interface, not an implementation, so the same pipeline works in three
postures:

- `ConsoleGate` — interactive CLI: prompts on stdin (y/N). Non-interactive
  input (piped, CI) is treated as a decline, never as an approval.
- `AutoGate`   — test/CI posture: approve everything, or reject everything.
- `UIServerGate` — the FastAPI/Streamlit posture: records the pending
  question in a shared `TaskRegistry` and blocks until the UI (or a human
  at the API) answers it. The run stays suspended on a worker thread, so
  the API itself stays responsive.

`Gate` is the base class; every concrete gate implements `decide()`.
"""
from __future__ import annotations

import sys
import threading
from dataclasses import dataclass, field
from typing import Optional, Protocol

from omnipilot.safety import ActionVerdict


@dataclass
class GateDecision:
    """A human's answer to one ASK."""
    approved: bool
    note: str = ""

    @classmethod
    def approve(cls, note: str = "") -> "GateDecision":
        return cls(True, note)

    @classmethod
    def decline(cls, note: str = "") -> "GateDecision":
        return cls(False, note)


class Gate(Protocol):
    """Anything that can answer a safety ASK for (task, step, verdict)."""
    def decide(self, task, step, verdict: ActionVerdict) -> GateDecision: ...


# ---- postures -----------------------------------------------------------

class AutoGate:
    """Deterministic gate for tests and non-interactive runs."""

    def __init__(self, approve: bool = True):
        self.approve = approve
        self.asks: list = []

    def decide(self, task, step, verdict: ActionVerdict) -> GateDecision:
        self.asks.append((task.task_id, step.index, verdict.decision,
                         verdict.reason))
        return GateDecision(self.approve, "auto" + ("-approve" if self.approve
                                                    else "-decline"))


class ConsoleGate:
    """Interactive prompt on the terminal.

    Approvals require a literal "y" on a TTY; anything else (including
    EOF from a pipe) declines. This means CI can never accidentally
    approve a live action.
    """

    def __init__(self):
        self.prompt_count = 0

    def decide(self, task, step, verdict: ActionVerdict) -> GateDecision:
        self.prompt_count += 1
        print(f"\n⚠  Safety check #{self.prompt_count} — step #{step.index} "
              f"({step.surface})")
        print(f"   action : {step.description}")
        print(f"   reason : {verdict.reason}")
        if not sys.stdin.isatty():
            print("   (no interactive terminal — declining; run with --auto-approve "
                  "or approve from the UI)")
            return GateDecision.decline("non-interactive terminal")
        try:
            ans = input("   approve? [y/N] ").strip().lower()
        except EOFError:
            return GateDecision.decline("EOF")
        if ans == "y":
            return GateDecision.approve("console-approved")
        return GateDecision.decline("console-declined")


@dataclass
class _PendingQuestion:
    task_id: str
    step_index: int
    step_surface: str
    step_description: str
    reason: str
    event: threading.Event = field(default_factory=threading.Event)
    decision: Optional[GateDecision] = None


class UIServerGate:
    """Gate for the FastAPI/Streamlit posture.

    `decide()` publishes the question to the registry, then blocks the
    (worker) thread on a `threading.Event` until the UI answers via
    `registry.answer()`. Because each run executes on its own thread in
    the API process, blocking here never stalls the API itself.
    """

    def __init__(self, registry, timeout: Optional[float] = None):
        """`registry` is an `omnipilot.ui.registry.TaskRegistry`."""
        self._registry = registry
        self._timeout = timeout

    def decide(self, task, step, verdict: ActionVerdict) -> GateDecision:
        q = _PendingQuestion(
            task_id=task.task_id, step_index=step.index,
            step_surface=step.surface, step_description=step.description,
            reason=verdict.reason)
        self._registry.publish(task.task_id, q)
        if self._timeout is not None:
            got = q.event.wait(self._timeout)
            if not got:
                q.decision = GateDecision.decline("approval timed out")
                self._registry.resolve(task.task_id, q)
                return q.decision
        else:
            q.event.wait()
        self._registry.resolve(task.task_id, q)
        assert q.decision is not None
        return q.decision


def make_gate(args) -> Gate:
    """Build the gate from CLI/UI arguments: --auto-approve wins, then
    --hitl (default for interactive consoles), else auto-decline-ask."""
    if getattr(args, "auto_approve", False):
        return AutoGate(approve=True)
    if getattr(args, "hitl", False):
        return ConsoleGate()
    return AutoGate(approve=False)
