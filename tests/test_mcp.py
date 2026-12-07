"""Tests for MCP tool integration (Phase 7) — fakes, no subprocesses.

A live round-trip against the bundled demo server is included but skipped
when the `mcp` package or Ollama-independent parts are unavailable.
"""
import json
import sys
from pathlib import Path
from typing import Optional

import pytest

from omnipilot.mcp.config import MCPServerConfig, load_mcp_servers
from omnipilot.mcp.client import MCPClient, MCPTool, MCPToolCall
from omnipilot.state.task_state import Task, TaskStep


# ---- config loading -------------------------------------------------------

def test_load_missing_file_returns_empty(tmp_path):
    assert load_mcp_servers(tmp_path / "nope.json") == []


def test_load_mcp_servers_parses(tmp_path):
    p = tmp_path / "mcp.json"
    p.write_text(json.dumps({
        "servers": [
            {"name": "demo", "command": "python",
             "args": ["-m", "omnipilot.mcp.servers.demo"], "timeout": 15},
            {"no_name": True},          # skipped — no name
        ]
    }))
    cfgs = load_mcp_servers(p)
    assert len(cfgs) == 1
    c = cfgs[0]
    assert isinstance(c, MCPServerConfig)
    assert c.name == "demo"
    assert c.timeout == 15.0
    assert c.resolved_command() == sys.executable   # "python" → bundled venv


def test_resolved_command_passes_through():
    c = MCPServerConfig(name="x", command="npx", args=["some-server"])
    assert c.resolved_command() == "npx"


# ---- executor: mcp surface via fakes --------------------------------------

class FakeMCP:
    """Scripted stand-in for MCPClient — records call() arguments."""

    def __init__(self, result: Optional[MCPToolCall] = None):
        self.calls = []
        self._result = result or MCPToolCall(ok=True,
                                             detail="demo/echo -> ok",
                                             result={"echoed": "hi"})
        self._tools = [MCPTool(name="echo", description="Echo text back.",
                                input_schema={"properties": {"message": {"type": "str"}}})]

    def available_servers(self):
        return ["demo"]

    def discover(self, server):
        return True, self._tools, ""

    def call(self, server, tool, arguments=None, timeout=None):
        self.calls.append((server, tool, arguments))
        return self._result


class FakeLLM:
    def __init__(self, action: dict):
        self._action = action

    def chat(self, messages, temperature=0.0):
        return json.dumps(self._action)


def _task_with_mcp_step():
    t = Task(instruction="say hi via mcp")
    t.steps = [TaskStep(0, "echo a greeting", surface="mcp")]
    return t


def test_run_mcp_calls_tool_and_records_evidence():
    from omnipilot.agents.executor import SurfaceDispatcher
    fake = FakeMCP()
    llm = FakeLLM({"op": "call", "server": "demo", "tool": "echo",
                   "arguments": {"message": "hi"}})
    d = SurfaceDispatcher(llm=llm, mcp_client=fake)
    t = _task_with_mcp_step()
    report = d.dispatch(t.steps[0], t)
    assert report.ok
    assert fake.calls == [("demo", "echo", {"message": "hi"})]
    assert t.context["last_mcp"]["ok"] is True

    ev = d.evidence_for(t.steps[0], t)
    assert ev["surface"] == "mcp"
    assert ev["last_mcp"]["server"] == "demo"


def test_run_mcp_failed_call_fails_step_gracefully():
    """A broken server/tool never crashes the run — the step just fails."""
    from omnipilot.agents.executor import SurfaceDispatcher
    fake = FakeMCP(MCPToolCall(ok=False, detail="demo/echo -> server died",
                                result=None))
    llm = FakeLLM({"op": "call", "server": "demo", "tool": "echo",
                   "arguments": {}})
    d = SurfaceDispatcher(llm=llm, mcp_client=fake)
    t = _task_with_mcp_step()
    report = d.dispatch(t.steps[0], t)
    assert not report.ok
    assert "server died" in report.detail
    assert t.context["last_mcp"]["ok"] is False


def test_run_mcp_done_op():
    from omnipilot.agents.executor import SurfaceDispatcher
    d = SurfaceDispatcher(llm=FakeLLM({"op": "done", "summary": "n/a"}),
                          mcp_client=FakeMCP())
    t = _task_with_mcp_step()
    assert d.dispatch(t.steps[0], t).ok


# ---- graph integration: mcp step through execute_task ----------------------

def test_execute_task_mcp_step_with_injected_client():
    from omnipilot.agents.graph import execute_task
    fake = FakeMCP()
    llm = FakeLLM({"op": "call", "server": "demo", "tool": "echo",
                   "arguments": {"message": "phase 7"}})
    t = _task_with_mcp_step()
    res = execute_task(t, llm=llm, verify=False, mcp_client=fake)
    # dispatcher built internally with the injected client
    assert res.succeeded
    assert fake.calls and fake.calls[0][0] == "demo"


# ---- live round-trip (subprocess) ------------------------------------------

def test_demo_server_round_trip():
    """Real stdio round-trip: discover + call the bundled demo server."""
    pytest.importorskip("mcp")
    c = MCPClient([MCPServerConfig(
        name="omnipilot-demo", command="python",
        args=["-m", "omnipilot.mcp.servers.demo"], cwd=".", timeout=30)])
    ok, tools, err = c.discover("omnipilot-demo")
    assert ok, f"discovery failed: {err}"
    names = {t.name for t in tools}
    assert "echo" in names and "current_time" in names

    call = c.call("omnipilot-demo", "echo", {"message": "round-trip"})
    assert call.ok, call.detail
    assert call.result["echoed"] == "round-trip"
    assert call.result["chars"] == len("round-trip")


def test_call_unknown_server_clean_failure():
    c = MCPClient([MCPServerConfig(name="nope", command="definitely-missing-cmd",
                                   timeout=5)])
    call = c.call("nope", "anything", {})
    assert not call.ok
    assert call.detail
