"""Tests for the execution loop (Phases 5 + 6) — fakes, no LLM."""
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

    def evidence_for(self, step, task):
        return {"surface": step.surface, "step": step.index,
                "note": "fake evidence"}


class FakeVerifier:
    """Scripted Verifier stand-in. `step_verdicts` maps a step index to a
    list of (ok, reason) tuples consumed in order; the last one repeats.
    `task_ok` is the final goal verdict; `corrections` are returned by
    plan_corrections."""

    def __init__(self, step_verdicts: dict[int, list] = None,
                 task_ok: bool = True, corrections: list = None):
        self.step_verdicts = step_verdicts or {}
        self.task_ok = task_ok
        self.corrections = corrections or []
        self.llm = object()          # truthy -> graph runs verification
        self.calls = []
        self._cursor: dict[int, int] = {}

    def _step_verdict(self, step):
        seq = self.step_verdicts.get(step.index)
        if not seq:
            return True, "fine"
        i = self._cursor.get(step.index, 0)
        if i < len(seq) - 1:
            self._cursor[step.index] = i + 1
        return seq[min(i, len(seq) - 1)]

    def verify_step(self, step, task, evidence):
        from omnipilot.agents.verifier import Verification
        ok, reason = self._step_verdict(step)
        self.calls.append(("step", step.index))
        return Verification(bool(ok), reason,
                            fix_hint="use the other selector" if not ok else "")

    def verify_task(self, task):
        from omnipilot.agents.verifier import Verification
        self.calls.append(("task",))
        seq = getattr(self, "task_verdicts", None)
        if not seq:
            ok, reason = self.task_ok, "final check"
        else:
            i = self._cursor.get("task", 0)
            if i < len(seq) - 1:
                self._cursor["task"] = i + 1
            ok, reason = seq[min(i, len(seq) - 1)]
        return Verification(bool(ok), reason)

    def plan_corrections(self, task, verdict):
        return list(self.corrections)


def _task(steps):
    t = Task(instruction="test")
    t.steps = [TaskStep(i, s, surface="browser") for i, s in enumerate(steps)]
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


# ---- Phase 6: verification & self-correction ---------------------------

def test_verify_pass_trusts_ok_steps():
    """A step that executes fine AND verifies fine completes the task."""
    t = _task(["a"])
    dp = FakeDispatcher({0: [(True, "ok0")]})
    fv = FakeVerifier()
    res = execute_task(t, llm=None, dispatcher=dp, verifier=fv, verify=True)
    assert res.succeeded
    assert ("step", 0) in fv.calls
    assert t.steps[0].status == StepStatus.DONE


def test_verify_reject_retries_with_fix_hint():
    """A rejected step resets to PENDING, plants a fix hint, re-runs,
    then verifies OK. The dispatcher must be called twice."""
    t = _task(["flaky"])
    dp = FakeDispatcher({0: [(True, "ok")]})
    # First verify rejects, the re-run's verify accepts.
    fv = FakeVerifier(step_verdicts={0: [(False, "selector missed"),
                                         (True, "now right")]})
    res = execute_task(t, llm=None, dispatcher=dp, verifier=fv, verify=True,
                       max_retries=2)
    assert res.succeeded
    assert t.context.get("step0_fix"), "fix hint should be planted on rejection"
    assert dp.calls[0] == 2          # original + one re-run after rejection
    assert t.steps[0].status == StepStatus.DONE


def test_verify_reject_exhausts_budget_fails_task():
    """Rejection that can't be corrected within budget fails the task."""
    t = _task(["stubborn"])
    dp = FakeDispatcher({0: [(True, "ok")]})
    fv = FakeVerifier(step_verdicts={0: [(False, "still wrong")]})
    res = execute_task(t, llm=None, dispatcher=dp, verifier=fv, verify=True,
                       max_retries=1, max_corrections=0)
    assert not res.succeeded
    assert t.steps[0].status == StepStatus.FAILED


def test_final_goal_check_appends_corrections():
    """All steps pass but the GOAL is not met -> LLM-planned fix steps
    are appended and executed."""
    t = _task(["a"])
    dp = FakeDispatcher({0: [(True, "ok")]})
    new_step = TaskStep(index=1, description="do the missing part",
                        surface="browser")
    dp.script[1] = [(True, "ok1")]
    # goal check: fails first, passes after the correction step runs
    fv = FakeVerifier(task_ok=True, corrections=[new_step])
    fv.task_verdicts = [(False, "missing part"), (True, "done")]
    res = execute_task(t, llm=None, dispatcher=dp, verifier=fv, verify=True,
                       max_corrections=1)
    assert res.succeeded
    assert ("task",) in fv.calls
    assert any(s.description == "do the missing part" for s in t.steps)


def test_final_goal_check_fail_no_corrections_fails():
    """Goal not met and no correction steps available -> task FAILED."""
    t = _task(["a"])
    dp = FakeDispatcher({0: [(True, "ok")]})
    fv = FakeVerifier(task_ok=False, corrections=[])
    res = execute_task(t, llm=None, dispatcher=dp, verifier=fv, verify=True,
                       max_corrections=1)
    assert not res.succeeded
    assert t.status.value == "failed"


def test_no_verify_disables_checking():
    """verify=False = pure Phase-5: no verifier calls at all."""
    t = _task(["a", "b"])
    dp = FakeDispatcher({0: [(True, "o")], 1: [(True, "o")]})
    fv = FakeVerifier()
    res = execute_task(t, llm=None, dispatcher=dp, verifier=fv, verify=False)
    assert res.succeeded
    assert fv.calls == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
