"""FastAPI control plane for Phase 8.

One process, one `TaskRegistry`. Each task runs on its own worker
thread:

- start  → plan + (gated) execute + verify + finish via
  `omnipilot.execution.run_task`, suspended on a worker thread.
- While a task is pending for approval, the run thread blocks on
  `UIServerGate.decide()` — the API itself is responsive.
- stop → kill event → the next step boundary halts the run.

The Streamlit front end talks to this API over HTTP, so both clients
share the same approval queue and run state.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from omnipilot.hitl import UIServerGate
from omnipilot.ui.registry import TaskRegistry

# Resolved on first use in _execution(): importing the LangGraph/LangChain
# execution stack costs ~2 s cold and must not delay the daemon's port bind.
# Kept as module names so callers and tests can patch them.
run_task = None
RunOptions = None


def _execution():
    """Return (RunOptions, run_task), importing the heavy stack once."""
    global run_task, RunOptions
    if run_task is None or RunOptions is None:
        from omnipilot import execution
        run_task = run_task or execution.run_task
        RunOptions = RunOptions or execution.RunOptions
    return RunOptions, run_task


_registry = TaskRegistry()
CONSOLE_HTML = Path(__file__).with_name("console.html")


class StartTaskBody(BaseModel):
    instruction: str = Field(min_length=1)
    live: bool = False
    headed: bool = False
    verify: bool = True
    max_retries: int = 2
    max_corrections: int = 1
    max_steps: int = 25


class AnswerBody(BaseModel):
    approved: bool
    note: str = ""


class StopBody(BaseModel):
    pass  # task_id comes from the path


class AssistantBody(BaseModel):
    text: str = Field(min_length=1)
    live: bool = False
    headed: bool = False
    verify: bool = True
    max_steps: int = 25


def create_app(registry: Optional[TaskRegistry] = None) -> FastAPI:
    """Build a FastAPI app bound to a given registry.

    Defaults to the module-level one (for `uvicorn omnipilot.ui.api:app`).
    Tests can pass their own to stay isolated.
    """
    reg = registry or _registry
    app = FastAPI(title="OmniPilot Control Plane",
                  version="0.1.0",
                  description=("Autonomous computer-use agent: "
                               "start tasks, approve sensitive steps, "
                               "stop runs"))

    @app.get("/", response_class=HTMLResponse)
    def console():
        # Self-contained page served by this app: opening the daemon's URL
        # gives a working chat/task console with no extra process.
        return HTMLResponse(CONSOLE_HTML.read_text(encoding="utf-8"))

    @app.get("/health")
    def health():
        return {"ok": True, "active": len(reg.active_runs())}

    @app.get("/status")
    def status():
        from omnipilot.llm import OllamaClient
        client = OllamaClient()
        up = client.check_health()
        models: list[str] = []
        if up:
            try:
                import requests
                r = requests.get(f"{client.cfg.base_url}/api/tags", timeout=3)
                models = [m.get("name", "") for m in r.json().get("models", [])]
            except Exception:
                models = []
        starting = False
        if not up:
            # A down or wedged server is repaired in the background instead
            # of leaving the console stuck on "not running" forever.
            try:
                from omnipilot.daemon import request_ollama_repair
                starting = request_ollama_repair()
            except Exception:
                starting = False
        return {"ok": True, "ollama": up, "models": models,
                "ollama_starting": starting,
                "text_model": client.cfg.text_model,
                "vision_model": client.cfg.vision_model}

    # ---- document search ---------------------------------------------------
    @app.get("/documents/search")
    def documents_search(q: str, limit: int = 8):
        from omnipilot.tools.documents import search_documents
        hits = search_documents(q, limit=max(1, min(limit, 25)))
        return {"query": q, "hits": [h.to_dict() for h in hits]}

    # ---- tasks -----------------------------------------------------------
    @app.get("/tasks")
    def list_tasks(limit: int = 25):
        return {"tasks": reg.list_tasks(limit)}

    @app.get("/tasks/{task_id}")
    def task_detail(task_id: str):
        d = reg.task_detail(task_id)
        if d is None:
            raise HTTPException(404, "task not found")
        return d

    def _spawn_task(instruction: str, options: "RunOptions") -> str:
        _, run_task = _execution()

        task_id = reg.new_task_id()
        kill = reg.ensure_kill(task_id)
        gate = UIServerGate(reg)

        def _worker() -> None:
            # `report` is the local handle; on exit the registry holds
            # it so late status polls can still find it.
            report = run_task(instruction, options, gate,
                              kill_event=kill, task_id=task_id)
            reg.record_report(task_id, report)

        t = threading.Thread(target=_worker,
                             name=f"omnipilot-{task_id}",
                             daemon=False)
        reg.start_run(task_id, t, instruction,
                      {"live": options.live, "headed": options.headed,
                       "verify": options.verify, "max_steps": options.max_steps})
        t.start()
        return task_id

    @app.post("/tasks", status_code=202)
    def start_task(body: StartTaskBody):
        RunOptions, _ = _execution()
        options = RunOptions(live=body.live, headed=body.headed,
                             verify=body.verify,
                             max_retries=body.max_retries,
                             max_corrections=body.max_corrections,
                             max_steps=body.max_steps)
        return {"task_id": _spawn_task(body.instruction, options)}

    # ---- spoken / typed assistant commands ------------------------------
    @app.post("/assistant")
    def assistant(body: AssistantBody):
        """One sentence in: an instant reply, or a started agent task.

        The console's microphone and any voice client use this route.
        """
        RunOptions, _ = _execution()
        from omnipilot.voice import route_command
        result = route_command(body.text)
        if result.action == "task":
            options = RunOptions(live=body.live, headed=body.headed,
                                 verify=body.verify, max_steps=body.max_steps)
            result.task_id = _spawn_task(body.text, options)
            result.reply = f"Working on it: {body.text}"
        return result.to_dict()

    @app.post("/tasks/{task_id}/stop", status_code=202)
    def stop_task(task_id: str):
        ok = reg.stop(task_id)
        if not ok:
            raise HTTPException(404, "task not running")
        return {"task_id": task_id, "stop_requested": True}

    # ---- approvals --------------------------------------------------------
    @app.get("/pending")
    def pending():
        return {"pending": reg.pending_questions()}

    @app.post("/tasks/{task_id}/approve")
    def approve(task_id: str, body: AnswerBody):
        ok = reg.answer(task_id, True, body.note)
        if not ok:
            raise HTTPException(404, "task has no pending approval")
        return {"task_id": task_id, "approved": True, "note": body.note}

    @app.post("/tasks/{task_id}/decline")
    def decline(task_id: str, body: AnswerBody):
        ok = reg.answer(task_id, False, body.note)
        if not ok:
            raise HTTPException(404, "task has no pending approval")
        return {"task_id": task_id, "approved": False, "note": body.note}

    return app


# default app for `uvicorn omnipilot.ui.api:app`
app = create_app()


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="Run OmniPilot's control plane")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8377)
    p.add_argument("--reload", action="store_true")
    args = p.parse_args()
    uvicorn.run("omnipilot.ui.api:app", host=args.host, port=args.port,
                reload=args.reload)


if __name__ == "__main__":
    main()
