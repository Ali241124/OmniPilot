"""UI & shared-run coordination (Phase 8).

- `registry.py` — `TaskRegistry`: in-memory coordination between the run
  worker threads and the approval UI (pending HITL questions, kill
  switches, started-run bookkeeping).
- `api.py`     — FastAPI app: start/stop tasks, answer approvals, poll
  status. Runs execute on worker threads; the gate blocks only that
  thread, so the API stays responsive while a task waits for a human.
- `app.py`     — Streamlit front end over the same registry.
"""
from .registry import TaskRegistry
from .api import create_app

__all__ = ["TaskRegistry", "create_app"]
