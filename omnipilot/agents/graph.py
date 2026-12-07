"""Autonomous execution loop (Phases 5 + 6) — a LangGraph state machine.

Phase 5 gave us sequential execution with per-step retries:

    run_step ──(done)──▶ run_step ──▶ ... ──▶ finish
        │
        └──(failed, retries left)──▶ retry same step

Phase 6 layers verification & self-correction on top:

    run_step ──▶ verify ──▶ run_step ──▶ ... ──▶ finish ──(goal not met,
        │               │                                correction budget
        │               └──(verifier rejects)──▶ step back to PENDING
        └──(failed, retries left)──▶ retry same step                    left)
                                                                             │
    finish ──(all steps done)──▶ final goal check ──▶ append corrective steps ─┘

`verify` judges each step against FRESH evidence from its surface
(browser state, screen description, file contents) — not the executor's
self-report. A rejection writes the verifier's `fix_hint` into
`task.context` where the executor's next attempt picks it up.

`run_step` = SurfaceDispatcher.dispatch() on the current pending step.
State is a plain dict flowing through the graph; the Task object (with
its persisted status) is attached alongside.

Verification is opt-out: `execute_task(..., verify=True)` by default;
pass `verify=False` to get pure Phase-5 behavior.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from langgraph.graph import StateGraph, END

from omnipilot.state.task_state import Task, TaskStep, StepStatus, TaskStatus
from omnipilot.agents.executor import SurfaceDispatcher
from omnipilot.agents.verifier import Verifier


@dataclass
class ExecutionResult:
    task: Task
    summary: str
    succeeded: bool


def _run_step(state: dict) -> dict:
    task: Task = state["task"]
    dispatcher: SurfaceDispatcher = state["dispatcher"]
    step = task.current_step
    if step is None:
        return state

    step.status = StepStatus.RUNNING
    task.status = TaskStatus.RUNNING
    task.save()

    report = dispatcher.dispatch(step, task)

    # Phase 8 gate outcomes are terminal (declined / denied / budget /
    # kill-switch): they already set the step + task status and skipped
    # the remaining steps. Don't burn the retry budget re-asking.
    if not report.ok and (report.result or {}).get("stop"):
        state.setdefault("log", []).append(
            f"  [stop  ] #{step.index} ({step.surface:7}) {step.description}\n"
            f"           → {report.detail}")
        return state

    retries = state["retries"]            # exec-failures per step index
    vrejects = state["vrejects"]         # verifier rejections per step index
    max_retries = state["max_retries"]

    if report.ok:
        step.status = StepStatus.DONE
        step.result = report.result
        step.error = None
        if "value" in (report.result or {}):
            task.context[f"step{step.index}_value"] = report.result["value"]
        state.setdefault("log", []).append(
            f"  [done  ] #{step.index} ({step.surface:7}) {step.description}\n"
            f"           → {report.detail}")
        return state

    # step failed — retry if the budget allows
    if retries.get(step.index, 0) < max_retries:
        retries[step.index] = retries.get(step.index, 0) + 1
        step.status = StepStatus.PENDING
        step.error = report.detail
        state.setdefault("log", []).append(
            f"  [retry {retries[step.index]}] #{step.index} ({step.surface:7}) "
            f"{step.description}\n"
            f"           → {report.detail}")
        return _run_step(state)

    step.status = StepStatus.FAILED
    step.error = report.detail
    task.status = TaskStatus.FAILED
    task.save()
    state.setdefault("log", []).append(
        f"  [FAIL  ] #{step.index} ({step.surface:7}) {step.description}\n"
        f"           → {report.detail}")
    return state


def _verify(state: dict) -> dict:
    """Judge the step that just completed against fresh evidence.

    A rejection resets the step to PENDING and plants the verifier's
    `fix_hint` in task.context so the executor's next attempt sees it.
    """
    task: Task = state["task"]
    dispatcher: SurfaceDispatcher = state["dispatcher"]
    verifier: Verifier = state["verifier"]
    if not state.get("verify"):
        return state

    step = next((s for s in task.steps if s.status == StepStatus.DONE
                 and not s.index in state.get("_verified", [])), None)
    if step is None:
        return state
    if getattr(verifier, "llm", None) is None:
        return state  # no LLM available — fall back to trusting the executor
    state.setdefault("_verified", []).append(step.index)

    ev_fn = getattr(dispatcher, "evidence_for", None)
    evidence = ev_fn(step, task) if ev_fn else {"note": "no evidence available"}
    verdict = verifier.verify_step(step, task, evidence)

    if verdict.ok:
        state.setdefault("log", []).append(
            f"  [ok    ] #{step.index} verified: {verdict.reason}")
        task.save()
        return state

    # rejected — budgeted. Reset the step and route back through
    # run_step so the re-run gets re-verified.
    vrejects = state["vrejects"]
    if vrejects.get(step.index, 0) < state["max_retries"]:
        vrejects[step.index] = vrejects.get(step.index, 0) + 1
        step.status = StepStatus.PENDING
        step.error = f"verification rejected: {verdict.reason}"
        task.context[f"step{step.index}_fix"] = (verdict.fix_hint or
                                                  verdict.reason)
        # this step must be verified AGAIN after the re-run
        state["_verified"] = [i for i in state["_verified"] if i != step.index]
        state.setdefault("log", []).append(
            f"  [verify] #{step.index} REJECTED: {verdict.reason}\n"
            f"           → fix: {task.context[f'step{step.index}_fix']}")
        task.save()
        return state

    # out of correction budget — mark it failed, move on
    step.status = StepStatus.FAILED
    step.error = f"verification rejected (budget exhausted): {verdict.reason}"
    task.status = TaskStatus.FAILED
    task.save()
    state.setdefault("log", []).append(
        f"  [verify] #{step.index} REJECTED (budget exhausted): {verdict.reason}")
    return state


def _route_after_verify(state: dict) -> str:
    task: Task = state["task"]
    return "run_step" if task.current_step is not None else "finish"


def _finish(state: dict) -> dict:
    task: Task = state["task"]
    dispatcher: SurfaceDispatcher = state["dispatcher"]
    dispatcher.close()

    done = sum(1 for s in task.steps if s.status in (StepStatus.DONE,
                                                      StepStatus.SKIPPED))
    failed = [s for s in task.steps if s.status == StepStatus.FAILED]

    if failed:
        task.status = TaskStatus.FAILED
        task.save()
        state["succeeded"] = False
        state["summary"] = (f"{done}/{len(task.steps)} steps completed. "
                            f"Failed at #{failed[0].index}: {failed[0].error}")
        return state

    # Phase 8: a run stopped by the gate (declined / denied / budget /
    # kill switch) leaves steps SKIPPED, not FAILED — it is not a
    # success, so don't run the goal check on a stopped task.
    if task.status == TaskStatus.CANCELLED:
        stopped = next((s.error for s in task.steps
                        if s.status == StepStatus.SKIPPED and s.error),
                       "stopped by user")
        state.setdefault("log", []).append(
            f"  [stop ] run cancelled: {stopped}")
        state["succeeded"] = False
        state["summary"] = (f"{done}/{len(task.steps)} steps completed, "
                            f"run stopped: {stopped}")
        return state

    # all steps done — does the GOAL actually hold? (Phase 6 final check)
    verifier: Verifier = state["verifier"]
    if state.get("verify") and getattr(verifier, "llm", None) is not None:
        verdict = verifier.verify_task(task)
        if verdict.ok:
            task.status = TaskStatus.COMPLETED
            task.save()
            state["succeeded"] = True
            state["summary"] = (f"all {len(task.steps)} steps completed "
                                f"({verdict.reason})")
            return state

        # goal not met — self-correction: append LLM-planned fix steps
        budget = state.get("max_corrections", 1)
        used = state.get("corrections_used", 0)
        if used < budget:
            state["corrections_used"] = used + 1
            task.status = TaskStatus.RUNNING
            new_steps = verifier.plan_corrections(task, verdict)
            if new_steps:
                task.steps.extend(new_steps)
                task.save()
                state.setdefault("log", []).append(
                    f"  [final ] goal not met: {verdict.reason}\n"
                    f"           → correction pass #{used + 1}: "
                    + "; ".join(s.description for s in new_steps))
                return state  # routing sends this back to run_step
            task.status = TaskStatus.FAILED
            task.save()
            state["succeeded"] = False
            state["summary"] = (f"all {len(task.steps)} steps completed, "
                                f"but the goal is not met: {verdict.reason}")
            return state

        task.status = TaskStatus.FAILED
        task.save()
        state["succeeded"] = False
        state["summary"] = (f"all {len(task.steps)} steps completed, "
                            f"but the goal is not met: {verdict.reason}")
        return state

    # verification disabled — trust the steps
    task.status = TaskStatus.COMPLETED
    task.save()
    state["succeeded"] = True
    state["summary"] = f"all {len(task.steps)} steps completed"
    return state


def _route_after_finish(state: dict) -> str:
    # _finish returned without a terminal succeeded flag → correction pass
    return "run_step" if state.get("succeeded") is None else "end"


def build_graph() -> StateGraph:
    g = StateGraph(dict)
    g.add_node("run_step", _run_step)
    g.add_node("verify", _verify)
    g.add_node("finish", _finish)
    g.set_entry_point("run_step")
    g.add_edge("run_step", "verify")
    g.add_conditional_edges("verify", _route_after_verify,
                            {"run_step": "run_step", "finish": "finish"})
    g.add_conditional_edges("finish", _route_after_finish,
                            {"run_step": "run_step", "end": END})
    return g


def execute_task(task: Task, llm=None, live: bool = False, headless: bool = True,
                 max_retries: int = 2, dispatcher: Optional[SurfaceDispatcher] = None,
                 verifier: Optional[Verifier] = None, verify: bool = True,
                 max_corrections: int = 1, mcp_client=None) -> ExecutionResult:
    """Plan → run → verify → (correct) → finish. Persists state throughout.

    Pass pre-built `dispatcher`/`verifier` to override tool creation (tests,
    or the Phase 8 UI sharing one browser across tasks). `verify=False`
    restores the pure Phase-5 behavior. `mcp_client` injects a shared
    MCP client so mcp-surfaced steps reuse one discovery catalog.
    """
    if dispatcher is None:
        dispatcher = SurfaceDispatcher(llm=llm, live=live, headless=headless,
                                       mcp_client=mcp_client)
    if verifier is None:
        verifier = Verifier(llm)

    state: dict[str, Any] = {
        "task": task,
        "dispatcher": dispatcher,
        "verifier": verifier,
        "verify": verify,
        "retries": {},
        "vrejects": {},
        "max_retries": max_retries,
        "max_corrections": max_corrections,
        "corrections_used": 0,
        "log": [f"Executing task {task.task_id}: {task.instruction}"],
    }
    task.status = TaskStatus.RUNNING
    task.save()

    graph = build_graph().compile()
    final = graph.invoke(state, {"recursion_limit": 500})

    for line in final.get("log", []):
        print(line)
    print(f"\n{final['summary']}")
    return ExecutionResult(task=task, summary=final["summary"],
                           succeeded=bool(final.get("succeeded")))
