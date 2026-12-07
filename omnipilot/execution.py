"""One-run orchestrator (Phase 8) — plan, gate, execute, verify, finish.

Wraps `execute_task` with the Phase-8 additions so the CLI and the UI
share exactly one code path:

- `SafetyPolicy` decides per step: ALLOW / ASK / DENY.
- ASKs are serviced by a `Gate` (console, auto, or UI-backed).
- The run is budgeted by `max_steps`: a plan (or a correction pass) can
  never grow past the budget.
- `kill_event` is a threading kill-switch: the UI's stop button sets it;
  the loop checks it before every step and stops cleanly.

Decisions are recorded on the task itself (`task.context["approvals"]` /
`["denied"]`) and persisted with it, so a restarted server and the UI's
audit view see the same trail.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Optional

from omnipilot.state.task_state import Task, TaskStep, TaskStatus, StepStatus
from omnipilot.safety import SafetyPolicy, ActionVerdict, DENY, ASK
from omnipilot.hitl import Gate, GateDecision
from omnipilot.agents.planner import Planner
from omnipilot.agents.graph import execute_task, ExecutionResult
from omnipilot.agents.executor import SurfaceDispatcher, StepReport


@dataclass
class RunOptions:
    """Posture for one run — everything that shapes safety behavior."""
    live: bool = False
    headed: bool = False
    verify: bool = True
    max_retries: int = 2
    max_corrections: int = 1
    max_steps: int = 25          # hard action budget per task


@dataclass
class RunReport:
    """Everything the UI needs to display one task's outcome."""
    task_id: str
    succeeded: bool
    summary: str
    status: str
    approvals: list = field(default_factory=list)   # {step, reason, decision, note}
    denied: list = field(default_factory=list)        # {step, reason}
    task: dict = field(default_factory=dict)         # raw task for the detail view

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _cap_steps(task: Task, options: RunOptions) -> None:
    """The action budget applies to the plan AND correction passes:
    steps beyond it are trimmed and the plan notes why."""
    if len(task.steps) > options.max_steps:
        task.steps = task.steps[:options.max_steps]
        task.plan_note = (task.plan_note +
                          f" (trimmed to action budget of {options.max_steps})").strip()


class _GateDispatcher:
    """Wraps a real SurfaceDispatcher, interposing the safety policy +
    gate before every dispatch, enforcing the step budget, and honoring
    the kill-switch.

    The wrapped dispatcher still owns tool lifecycle (one browser per
    run, the MCP catalog, …); this class only adds the rule book.
    Terminal gate outcomes (kill / budget / decline) return a report
    tagged `{"stop": True}` so the graph marks the step final instead of
    burning the retry budget re-asking.
    """

    def __init__(self, inner, task: Task, policy: SafetyPolicy, gate: Gate,
                 options: RunOptions, kill_event: Optional[threading.Event]):
        self._inner = inner
        self._task = task
        self._policy = policy
        self._gate = gate
        self._options = options
        self._kill = kill_event or threading.Event()

    # ---- SurfaceDispatcher pass-through (everything the graph calls) ---
    def __getattr__(self, name):
        return getattr(self._inner, name)

    def close(self):
        self._inner.close()

    def _stop(self, step: TaskStep, task: Task, detail: str,
              flags: dict) -> StepReport:
        """A terminal outcome: record it, stop the step, and skip every
        remaining pending step so the graph routes straight to finish."""
        terminal = StepStatus.SKIPPED if flags.get("cancelled") else StepStatus.FAILED
        step.status = terminal
        step.error = detail
        for s in task.steps:
            if s is not step and s.status == StepStatus.PENDING:
                s.status = StepStatus.SKIPPED
                s.error = "not run — earlier step stopped the task"
        task.status = (TaskStatus.CANCELLED if flags.get("cancelled")
                       else TaskStatus.FAILED)
        task.save()
        return StepReport(False, detail, {"stop": True, **flags})

    def dispatch(self, step: TaskStep, task: Task) -> StepReport:
        # kill-switch: checked before anything else
        if self._kill.is_set():
            task.context.setdefault("approvals", [])
            return self._stop(step, task, "run stopped by user (kill switch)",
                              {"cancelled": True, "stopped": True})

        # action budget
        if step.index >= self._options.max_steps:
            return self._stop(
                step, task,
                f"action budget reached (step {step.index} >= "
                f"max {self._options.max_steps}); stopping",
                {"budget": True})

        # safety policy
        verdict = self._policy.check(step, task.context)
        if verdict.decision == DENY:
            task.context.setdefault("denied", []).append(
                {"step": step.index, "surface": step.surface,
                 "reason": verdict.reason})
            task.save()
            return self._stop(step, task, f"safety policy denied: {verdict.reason}",
                              {"denied": True})

        if verdict.decision == ASK:
            decision = self._gate.decide(task, step, verdict)
            approvals = task.context.setdefault("approvals", [])
            if not decision.approved:
                approvals.append({"step": step.index, "reason": verdict.reason,
                                  "decision": "declined", "note": decision.note})
                task.save()
                return self._stop(step, task, f"human declined: {decision.note}",
                                  {"cancelled": True, "declined": True})
            SafetyPolicy.remember_approval(step, task.context)
            approvals.append({"step": step.index, "reason": verdict.reason,
                              "decision": "approved", "note": decision.note})
            task.save()

        return self._inner.dispatch(step, task)


def run_task(instruction: str, options: RunOptions, gate: Gate,
             llm=None, mcp_client=None,
             kill_event: Optional[threading.Event] = None,
             task_id: Optional[str] = None) -> RunReport:
    """Full Phase-8 pipeline: plan → (gated, budgeted, killable) execute
    → verify → finish. Blocks until the task ends. Returns a report the
    UI/CLI can render; the audit trail lives on the task itself.
    `task_id` pre-allocates the id (the UI's registry needs it before the
    run starts, so pending approvals and stop buttons can address it)."""
    if llm is None:
        from omnipilot.llm import OllamaClient
        llm = OllamaClient()
    if mcp_client is None:
        from omnipilot.mcp import MCPClient
        mcp_client = MCPClient()

    # 1. plan — the discovered MCP catalog shapes the planner's prompt
    catalog: list[str] = []
    for name in mcp_client.available_servers():
        ok, tools, err = mcp_client.discover(name)
        if ok:
            catalog += [f"{name}/{t.name}" for t in tools]
    planner = Planner(llm)
    try:
        task = planner.plan(instruction, mcp_tools=catalog or None)
        if task_id:
            task.task_id = task_id   # keep the pre-allocated id
    except Exception as exc:
        return RunReport(task_id=task_id or "", succeeded=False,
                         summary=f"planning failed: {exc}",
                         status=TaskStatus.FAILED.value,
                         task={"error": str(exc)})
    _cap_steps(task, options)
    task.save()

    # 2. build the layered dispatcher: kill → budget → policy → gate → inner
    policy = SafetyPolicy(live=options.live)
    inner = SurfaceDispatcher(llm=llm, live=options.live,
                              headless=not options.headed,
                              mcp_client=mcp_client)
    dispatcher = _GateDispatcher(inner, task, policy, gate,
                                  options, kill_event)

    # 3. run the verified loop (prints its own log — fine for CLI; the
    #    UI renders the RunReport instead)
    result = execute_task(task, llm=llm, live=options.live,
                          headless=not options.headed,
                          max_retries=options.max_retries,
                          verify=options.verify,
                          max_corrections=options.max_corrections,
                          dispatcher=dispatcher, mcp_client=mcp_client)

    approvals = task.context.get("approvals", [])
    denied = task.context.get("denied", [])
    return RunReport(task_id=task.task_id,
                     succeeded=result.succeeded,
                     summary=result.summary,
                     status=task.status.value,
                     approvals=approvals, denied=denied,
                     task=task.to_dict())
