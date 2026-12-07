"""Shared run coordination for the Phase-8 UI (TaskRegistry).

One `TaskRegistry` lives inside the FastAPI process. Run worker threads
coordinate through it:

- `publish(task_id, q)` / `resolve(task_id, q)` — the exact interface
  `UIServerGate` uses: a task blocks on its pending question until the
  UI (or the API) answers it.
- kill switches — `stop(task_id)` sets a `threading.Event` that the
  gated dispatcher checks before every step.
- bookkeeping — active runs, finished reports, and a merged view of
  "all known tasks" (persisted state files + live runs) for the UI.

The Streamlit front end does not import this class directly; it talks
to the same registry through the API's HTTP endpoints.
"""
from __future__ import annotations

import threading
import time
import uuid
from typing import Optional

from omnipilot.hitl import GateDecision
from omnipilot.state import task_state


class TaskRegistry:
    def __init__(self):
        self._lock = threading.RLock()
        # task_id -> the one open question that task is waiting on
        self._pending: dict[str, object] = {}
        # task_id -> kill switch
        self._kills: dict[str, threading.Event] = {}
        # task_id -> {"thread", "instruction", "options", "started_at", "report"}
        self._runs: dict[str, dict] = {}

    # ---- gate protocol (used by UIServerGate) ---------------------------
    def publish(self, task_id: str, q) -> None:
        with self._lock:
            self._pending[task_id] = q

    def resolve(self, task_id: str, q) -> None:
        with self._lock:
            if self._pending.get(task_id) is q:
                del self._pending[task_id]

    def pending_questions(self) -> list[dict]:
        """All open questions, newest first — the UI's approval queue."""
        with self._lock:
            out = []
            for q in self._pending.values():
                out.append({
                    "task_id": q.task_id,
                    "step_index": q.step_index,
                    "step_surface": q.step_surface,
                    "step_description": q.step_description,
                    "reason": q.reason,
                })
        out.sort(key=lambda d: d["task_id"])
        return out

    def answer(self, task_id: str, approved: bool, note: str = "") -> bool:
        """Set the decision on the task's open question and wake the
        blocked run. False if the task has no open question."""
        with self._lock:
            q = self._pending.get(task_id)
            if q is None:
                return False
        q.decision = GateDecision(approved, note)
        q.event.set()
        return True

    # ---- kill switch ------------------------------------------------------
    def new_task_id(self) -> str:
        return uuid.uuid4().hex[:12]

    def ensure_kill(self, task_id: str) -> threading.Event:
        with self._lock:
            ev = self._kills.get(task_id)
            if ev is None:
                ev = threading.Event()
                self._kills[task_id] = ev
            return ev

    def stop(self, task_id: str) -> bool:
        """Signal the run to halt; returns whether it was still running."""
        with self._lock:
            run = self._runs.get(task_id)
            if run is None:
                return False
            ev = self.ensure_kill(task_id)
            thread = run["thread"]
            active = bool(thread is not None and thread.is_alive())
        ev.set()
        return active

    # ---- run bookkeeping ----------------------------------------------------
    def start_run(self, task_id: str, thread: threading.Thread,
                   instruction: str, options: dict) -> None:
        with self._lock:
            self._runs[task_id] = {
                "thread": thread,
                "instruction": instruction,
                "options": options,
                "started_at": time.time(),
                "report": None,
            }

    def record_report(self, task_id: str, report) -> None:
        with self._lock:
            run = self._runs.get(task_id)
            if run is None:
                run = {"thread": None, "instruction": "", "options": {},
                       "started_at": time.time(), "report": None}
                self._runs[task_id] = run
            run["report"] = report

    def run_info(self, task_id: str) -> Optional[dict]:
        with self._lock:
            run = self._runs.get(task_id)
            if run is None:
                return None
            d = {
                "task_id": task_id,
                "instruction": run["instruction"],
                "options": run["options"],
                "started_at": run["started_at"],
                "running": run["thread"].is_alive() if run["thread"] else False,
            }
            if run["report"] is not None:
                d["report"] = run["report"].to_dict()
            else:
                d["report"] = None
            return d

    def active_runs(self) -> list[dict]:
        with self._lock:
            return [r for r in self._runs.values()
                    if r["thread"] is not None and r["thread"].is_alive()]

    # ---- persisted tasks ---------------------------------------------------
    def list_tasks(self, limit: int = 25) -> list[dict]:
        """Merge live-run rows with persisted task files, newest first.
        Live rows win: a running task shows its current status."""
        with self._lock:
            rows: dict[str, dict] = {}
            for task_id, run in self._runs.items():
                thread = run["thread"]
                if thread is not None and thread.is_alive():
                    status = "running"
                elif run["report"] is not None:
                    status = run["report"].to_dict()["status"]
                else:
                    status = "unknown"
                rows[task_id] = {
                    "task_id": task_id,
                    "instruction": run["instruction"],
                    "status": status,
                    "live": True,
                }
            for f in sorted(task_state.STATE_DIR.glob("*.json")):
                try:
                    d = task_state.load_task(f.stem).to_dict()
                except Exception:
                    continue
                rows.setdefault(d["task_id"], {
                    "task_id": d["task_id"],
                    "instruction": d.get("instruction", ""),
                    "status": d.get("status", "unknown"),
                    "live": False,
                })
            out = list(rows.values())
        # live first, then roughly by task id (files carry no mtime)
        out.sort(key=lambda r: (not r["live"], r["task_id"]))
        return out[:limit]

    def task_detail(self, task_id: str) -> Optional[dict]:
        """Full detail view: persisted task + live-run overlay + any
        open question. None if the task is unknown."""
        with self._lock:
            run = self._runs.get(task_id)
        task_d: Optional[dict] = None
        try:
            task_d = task_state.load_task(task_id).to_dict()
        except Exception:
            pass
        if task_d is None and run is None:
            return None
        base = task_d or {"task_id": task_id, "instruction": run["instruction"]}
        if run is not None:
            base["live"] = bool(run["thread"].is_alive() if run["thread"] else False)
            if run["report"] is not None:
                rep = run["report"].to_dict()
                base["report"] = rep
                base["approvals"] = rep.get("approvals", [])
                base["denied"] = rep.get("denied", [])
                if base.get("status") in ("unknown", "running"):
                    base["status"] = rep["status"]
        if "status" not in base:
            base["status"] = "unknown"
        base["pending"] = [q for q in self.pending_questions()
                           if q["task_id"] == task_id]
        return base
