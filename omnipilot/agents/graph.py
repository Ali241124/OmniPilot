"""Autonomous execution loop (Phase 5) — a LangGraph state machine.

The graph walks a planned Task step by step:

    run_step ──(step done)──▶ run_step ──▶ ... ──▶ finish
        │
        └──(step failed, retries left)──▶ retry same step (max `max_retries`)
        └──(step failed, out of retries)──▶ finish (task FAILED)

`run_step` = SurfaceDispatcher.dispatch() on the current pending step.
State is a plain dict flowing through the graph; the Task object (with
its persisted status) is attached alongside.

This keeps Phase 5 deliberately simple: reliable sequential execution
with per-step retries. Phase 6 layers verification/self-correction on
top; Phase 8 wraps the whole thing in a FastAPI/Streamlit UI.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from langgraph.graph import StateGraph, END

from omnipilot.state.task_state import Task, TaskStep, StepStatus, TaskStatus
from omnipilot.agents.executor import SurfaceDispatcher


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

    retries_left = state.get("retries", {})
    used = retries_left.get(step.index, 0)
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
    elif used < max_retries:
        retries_left[step.index] = used + 1
        step.status = StepStatus.PENDING
        step.error = report.detail
        state["retries"] = retries_left
        state.setdefault("log", []).append(
            f"  [retry {used + 1}] #{step.index} ({step.surface:7}) {step.description}\n"
            f"           → {report.detail}")
        return _run_step(state)   # immediately retry within the same node
    else:
        step.status = StepStatus.FAILED
        step.error = report.detail
        task.status = TaskStatus.FAILED
        task.save()
        state.setdefault("log", []).append(
            f"  [FAIL  ] #{step.index} ({step.surface:7}) {step.description}\n"
            f"           → {report.detail}")

    task.save()
    return state


def _route_after_step(state: dict) -> str:
    task: Task = state["task"]
    return "run_step" if task.current_step is not None else "finish"


def _finish(state: dict) -> dict:
    task: Task = state["task"]
    dispatcher: SurfaceDispatcher = state["dispatcher"]
    dispatcher.close()

    done = sum(1 for s in task.steps if s.status == StepStatus.DONE)
    failed = [s for s in task.steps if s.status == StepStatus.FAILED]
    if failed:
        task.status = TaskStatus.FAILED
        task.save()
        state["succeeded"] = False
        state["summary"] = (f"{done}/{len(task.steps)} steps completed. "
                           f"Failed at #{failed[0].index}: {failed[0].error}")
    else:
        task.status = TaskStatus.COMPLETED
        task.save()
        state["succeeded"] = True
        state["summary"] = f"all {len(task.steps)} steps completed"
    return state


def build_graph() -> StateGraph:
    g = StateGraph(dict)
    g.add_node("run_step", _run_step)
    g.add_node("finish", _finish)
    g.set_entry_point("run_step")
    g.add_conditional_edges("run_step", _route_after_step,
                            {"run_step": "run_step", "finish": "finish"})
    g.add_edge("finish", END)
    return g


def execute_task(task: Task, llm=None, live: bool = False, headless: bool = True,
                 max_retries: int = 2, dispatcher: Optional[SurfaceDispatcher] = None
                 ) -> ExecutionResult:
    """Plan → run → finish. Persists task state at every transition.

    Pass a pre-built `dispatcher` to override tool creation (used in tests
    and by the Phase 8 UI to share one browser across tasks).
    """
    if dispatcher is None:
        dispatcher = SurfaceDispatcher(llm=llm, live=live, headless=headless)
    state: dict[str, Any] = {
        "task": task,
        "dispatcher": dispatcher,
        "retries": {},
        "max_retries": max_retries,
        "log": [f"Executing task {task.task_id}: {task.instruction}"],
    }
    task.status = TaskStatus.RUNNING
    task.save()

    graph = build_graph().compile()
    final = graph.invoke(state, {"recursion_limit": 200})

    for line in final.get("log", []):
        print(line)
    print(f"\n{final['summary']}")
    return ExecutionResult(task=task, summary=final["summary"],
                           succeeded=bool(final.get("succeeded")))
