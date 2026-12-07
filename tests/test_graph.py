"""Tests for the Phase 5 execution loop (LangGraph) — fake dispatcher, no LLM."""
import pytest
from omnipilot.state.task_state import Task, TaskStep, StepStatus
from omnipilot.agents.graph import execute_task


class FakeDispatcher:
    """Deterministic stand-in for SurfaceDispatcher: pre-scripted results
    per step index, first N calls for a step can fail to exercise retries."""

    def __init__(self, script: dict[int, list], fail_times: dict[int, int] = None):
        self.script = script
        self.fail_times = fail_times or {}
        self.calls: dict[int, int] = {}
        self.closed = False

    def close(self):
        self.closed = True

    def dispatch(self, step, task):
        from omnipilot.agents.executor import StepReport
        n = self.calls.get(step.index, 0)
        self.calls[step.index] = n + 1
        out = self.script[step.index][min(n, len(self.script[step.index]) - 1)]
        return StepReport(ok=out[0], detail=out[1], result=out[2] if len(out) > 2 else None)


def _task(steps):
    t = Task(instruction="test")
    t.steps = [TaskStep(i, s) for i, s in enumerate(steps)]
    return t


def test_all_steps_succeed():
    t = _task(["a", "b", "c"])
    dp = FakeDispatcher({0: [(True, "ok0")], 1: [(True, "ok1")], 2: [(True, "ok2")]})
    res = execute_task(t, llm=None, dispatcher=dp)
    assert res.succeeded
    assert all(s.status == StepStatus.DONE for s in t.steps)
    assert t.status.value == "completed"
    assert dp.closed


def test_retry_then_succeed():
    t = _task(["flaky"])
    dp = FakeDispatcher({0: [(False, "boom"), (True, "ok")]})
    res = execute_task(t, llm=None, dispatcher=dp, max_retries=2)
    assert res.succeeded
    assert dp.calls[0] == 2          # one fail + one success
    assert t.steps[0].status == StepStatus.DONE


def test_exhausted_retries_fail_task():
    t = _task(["always-fails"])
    dp = FakeDispatcher({0: [(False, "boom")]})
    res = execute_task(t, llm=None, dispatcher=dp, max_retries=1)
    assert not res.succeeded
    assert t.steps[0].status == StepStatus.FAILED
    assert t.status.value == "failed"
    assert dp.calls[0] == 2         # initial + 1 retry


def test_extract_value_land_in_context():
    t = _task(["extract"])
    dp = FakeDispatcher({0: [(True, "extracted", {"value": "the answer"})]})
    res = execute_task(t, llm=None, dispatcher=dp)
    assert res.succeeded
    assert t.context["step0_value"] == "the answer"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
