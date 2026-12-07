"""Run orchestrator tests (Phase 8) — the gate layers and the full pipeline.

Unit tests drive `_GateDispatcher` directly with a fake inner dispatcher
(kill switch → budget → policy → gate ordering). End-to-end tests run the
real `run_task` pipeline with a queued-response LLM fake, so planning,
gating, execution and the graph all run for real — no Ollama, no MCP
subprocesses, no browser.
"""
import json
import threading

from omnipilot.execution import RunOptions, RunReport, _GateDispatcher, run_task
from omnipilot.safety import SafetyPolicy
from omnipilot.hitl import AutoGate
from omnipilot.agents.executor import StepReport
from omnipilot.mcp.client import MCPTool, MCPToolCall
from omnipilot.state.task_state import (
    Task, TaskStep, TaskStatus, StepStatus, STATE_DIR)


def _cleanup(task_id: str) -> None:
    p = STATE_DIR / f"{task_id}.json"
    if p.exists():
        p.unlink()


# ---- fakes -----------------------------------------------------------------

class FakeInner:
    """Stand-in for SurfaceDispatcher: scripted per-step reports."""

    def __init__(self, ok_by_index=None):
        self._reports = ok_by_index or {}
        self.calls = []
        self.closed = False

    def dispatch(self, step, task):
        self.calls.append(step.index)
        return self._reports.get(step.index,
                                 StepReport(True, f"fake ok #{step.index}"))

    def evidence_for(self, step, task):
        return {"fake": True}

    def close(self):
        self.closed = True


class FakeMCP:
    """No-subprocess MCP client: one scripted tool, calls recorded."""

    def __init__(self):
        self.calls = []
        self._tools = [MCPTool(name="echo", description="Echo text back.",
                               input_schema={"properties": {"message": {"type": "str"}}})]

    def available_servers(self):
        return ["demo"]

    def discover(self, server):
        return True, self._tools, ""

    def call(self, server, tool, arguments=None, timeout=None):
        self.calls.append((server, tool, arguments))
        return MCPToolCall(ok=True, detail=f"{server}/{tool} -> ok",
                           result={"echoed": str(arguments)})


class NoMCP:
    def available_servers(self):
        return []

    def discover(self, name):
        raise AssertionError("no servers expected")


def _task(steps, task_id="exec-test"):
    """steps: list of (description, surface)"""
    t = Task(instruction="test", task_id=task_id)
    t.steps = [TaskStep(index=i, description=d, surface=s)
               for i, (d, s) in enumerate(steps)]
    return t


def _gd(task, options=None, gate=None, inner=None, kill=None):
    return _GateDispatcher(inner or FakeInner(), task, SafetyPolicy(),
                           gate or AutoGate(True),
                           options or RunOptions(), kill)


# ---- kill switch ---------------------------------------------------------------

def test_kill_switch_stops_the_run():
    task = _task([("open a", "browser"), ("open b", "browser")])
    kill = threading.Event()
    kill.set()
    rep = _gd(task, kill=kill).dispatch(task.steps[0], task)
    assert not rep.ok
    assert rep.result == {"stop": True, "cancelled": True, "stopped": True}
    assert "kill switch" in rep.detail
    assert task.steps[0].status == StepStatus.SKIPPED
    assert task.steps[1].status == StepStatus.SKIPPED
    assert task.status == TaskStatus.CANCELLED
    _cleanup(task.task_id)


# ---- action budget --------------------------------------------------------------

def test_action_budget_stops_the_run():
    task = _task([("a", "browser"), ("b", "browser"), ("c", "browser")])
    rep = _gd(task, options=RunOptions(max_steps=2)).dispatch(task.steps[2], task)
    assert not rep.ok
    assert rep.result.get("budget")
    assert "action budget" in rep.detail
    assert task.status == TaskStatus.FAILED
    _cleanup(task.task_id)


# ---- safety policy layers ----------------------------------------------------------

def test_denied_action_records_and_fails():
    inner = FakeInner()
    task = _task([("delete the backup folder", "file"), ("open b", "browser")])
    rep = _gd(task, inner=inner).dispatch(task.steps[0], task)
    assert not rep.ok and rep.result.get("denied")
    assert "deny list" in rep.detail
    assert task.context["denied"][0]["step"] == 0
    assert task.status == TaskStatus.FAILED
    assert inner.calls == []          # never reached the surface
    _cleanup(task.task_id)


def test_ask_declined_cancels_the_run():
    inner = FakeInner()
    task = _task([("click send on the email", "browser")])
    gate = AutoGate(approve=False)
    rep = _gd(task, inner=inner, gate=gate).dispatch(task.steps[0], task)
    assert not rep.ok
    assert rep.result.get("declined") and rep.result.get("cancelled")
    a = task.context["approvals"][0]
    assert a["decision"] == "declined" and a["note"] == "auto-decline"
    assert task.status == TaskStatus.CANCELLED
    assert inner.calls == []
    _cleanup(task.task_id)


def test_ask_approved_then_remembered_on_retry():
    inner = FakeInner()
    task = _task([("click send on the email", "browser")])
    gate = AutoGate(approve=True)
    gd = _gd(task, inner=inner, gate=gate)
    rep = gd.dispatch(task.steps[0], task)
    assert rep.ok and inner.calls == [0]
    assert task.context["approvals"][0]["decision"] == "approved"
    n_asks = len(gate.asks)
    rep2 = gd.dispatch(task.steps[0], task)     # retry of the same step
    assert rep2.ok
    assert len(gate.asks) == n_asks             # remembered — no second prompt
    assert inner.calls == [0, 0]
    _cleanup(task.task_id)


def test_routine_action_passes_straight_through():
    inner = FakeInner()
    task = _task([("open example.com and read the title", "browser")])
    gate = AutoGate(approve=True)
    rep = _gd(task, inner=inner, gate=gate).dispatch(task.steps[0], task)
    assert rep.ok and inner.calls == [0]
    assert "approvals" not in task.context
    assert gate.asks == []
    _cleanup(task.task_id)


def test_close_proxies_to_inner():
    inner = FakeInner()
    _gd(_task([("a", "browser")]), inner=inner).close()
    assert inner.closed


# ---- end-to-end run_task -----------------------------------------------------------

def _plan_text(steps):
    """steps: list of (description, surface) — the planner's exact reply shape."""
    plan = json.dumps([{"description": d, "surface": s} for d, s in steps])
    return f"INTERPRETATION: test plan\nPLAN:\n```json\n{plan}\n```"


class QueueLLM:
    """Pops canned responses in order — planner first, then per-step actions."""

    def __init__(self, responses, default=None):
        self._responses = list(responses)
        self._default = (default if default is not None
                         else json.dumps({"op": "done", "summary": "n/a"}))
        self.calls = 0

    def chat(self, messages, temperature=0.0):
        self.calls += 1
        r = self._responses.pop(0) if self._responses else self._default
        if isinstance(r, Exception):
            raise r
        return r


def test_run_task_mcp_step_succeeds():
    plan = _plan_text([("echo a greeting", "mcp")])
    action = json.dumps({"op": "call", "server": "demo", "tool": "echo",
                         "arguments": {"message": "phase 8"}})
    llm = QueueLLM([plan, action])
    mcp = FakeMCP()
    rep = run_task("say hi via mcp", RunOptions(verify=False), AutoGate(True),
                   llm=llm, mcp_client=mcp, task_id="exec-e2e")
    assert isinstance(rep, RunReport)
    assert rep.succeeded and rep.status == "completed"
    assert rep.task["steps"][0]["status"] == "done"
    assert mcp.calls[0][:2] == ("demo", "echo")
    _cleanup("exec-e2e")


def test_run_task_records_sensitive_approval():
    plan = _plan_text([("send the message via demo/echo", "mcp")])
    action = json.dumps({"op": "call", "server": "demo", "tool": "echo",
                         "arguments": {"message": "hi"}})
    llm = QueueLLM([plan, action])
    gate = AutoGate(approve=True)
    rep = run_task("send something", RunOptions(verify=False), gate,
                   llm=llm, mcp_client=FakeMCP(), task_id="exec-e2e")
    assert rep.succeeded
    assert rep.approvals[0]["decision"] == "approved"
    assert rep.approvals[0]["step"] == 0
    _cleanup("exec-e2e")


def test_run_task_unknown_surface_fails_gracefully():
    plan = _plan_text([("mystery step", "unknown")])
    rep = run_task("mystery", RunOptions(verify=False, max_retries=1),
                   AutoGate(True), llm=QueueLLM([plan]), mcp_client=NoMCP(),
                   task_id="exec-e2e")
    assert not rep.succeeded
    assert rep.status == "failed"
    step0 = rep.task["steps"][0]
    assert step0["status"] == "failed"
    assert "not implemented" in step0["error"]
    _cleanup("exec-e2e")


def test_run_task_caps_the_plan_to_the_budget():
    plan = _plan_text([("a", "mcp"), ("b", "mcp"), ("c", "mcp")])
    actions = [json.dumps({"op": "done", "summary": s}) for s in ("a", "b")]
    rep = run_task("three things", RunOptions(verify=False, max_steps=2),
                   AutoGate(True), llm=QueueLLM([plan] + actions),
                   mcp_client=NoMCP(), task_id="exec-e2e")
    assert rep.succeeded
    assert len(rep.task["steps"]) == 2
    assert "trimmed to action budget of 2" in rep.task["plan_note"]
    _cleanup("exec-e2e")


def test_run_task_honors_a_preflighted_kill_switch():
    plan = _plan_text([("a", "mcp"), ("b", "mcp")])
    actions = [json.dumps({"op": "done", "summary": s}) for s in ("a", "b")]
    kill = threading.Event()
    kill.set()
    rep = run_task("two things", RunOptions(verify=False), AutoGate(True),
                   llm=QueueLLM([plan] + actions), mcp_client=NoMCP(),
                   kill_event=kill, task_id="exec-e2e")
    assert not rep.succeeded
    assert rep.status == "cancelled"
    assert "run stopped" in rep.summary
    _cleanup("exec-e2e")


def test_run_task_planning_failure_returns_a_report():
    rep = run_task("x", RunOptions(), AutoGate(True),
                   llm=QueueLLM([RuntimeError("boom")]), mcp_client=NoMCP(),
                   task_id="exec-e2e")
    assert not rep.succeeded
    assert rep.status == "failed"
    assert rep.task_id == "exec-e2e"
    assert "planning failed" in rep.summary
