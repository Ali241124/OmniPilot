"""Control-plane API tests (Phase 8) — FastAPI endpoints over a fake run_task.

The fake `run_task` behaves like the real one where it matters: it
receives the registry's `UIServerGate` and blocks on it while
simulating a task that awaits a human. Approvals/declines arrive over
the HTTP endpoints, exactly as the Streamlit front end would send
them. No Ollama, no real execution.
"""
import time

from fastapi.testclient import TestClient

from omnipilot.ui.api import create_app
from omnipilot.ui.registry import TaskRegistry
from omnipilot.execution import RunReport
from omnipilot.safety import ActionVerdict, ASK
from omnipilot.state.task_state import Task, TaskStep


def _client():
    reg = TaskRegistry()
    return reg, TestClient(create_app(registry=reg))


def _wait_report(reg, task_id, timeout=5.0):
    d0 = time.monotonic()
    while time.monotonic() - d0 < timeout:
        info = reg.run_info(task_id)
        if info and info.get("report"):
            return info["report"]
        time.sleep(0.01)
    raise AssertionError(f"no report for {task_id} within {timeout}s")


def _wait_not_running(reg, task_id, timeout=5.0):
    """The thread may outlive record_report() by a beat — wait it out."""
    d0 = time.monotonic()
    while time.monotonic() - d0 < timeout:
        if reg.run_info(task_id)["running"] is False:
            return
        time.sleep(0.01)
    raise AssertionError(f"run {task_id} still alive after {timeout}s")


def _install_fake(monkeypatch, mode):
    """mode: 'plain' returns immediately; 'block' waits on the gate."""
    seen = {"mode": mode}

    def fake(instruction, options, gate, kill_event=None, task_id=None):
        seen["instruction"] = instruction
        seen["options"] = options
        if mode == "block":
            task = Task(instruction=instruction, task_id=task_id)
            step = TaskStep(index=0, description="click send on the email draft",
                            surface="browser")
            verdict = ActionVerdict(ASK, "sensitive action: send mail", "sensitive")
            decision = gate.decide(task, step, verdict)      # blocks for the answer
            seen["decision"] = decision
        rep = (RunReport(task_id=task_id, succeeded=True, summary="all 1 steps completed",
                         status="completed",
                         task={"steps": [{"index": 0, "status": "done"}]})
               if mode != "declined-outcome"
               else RunReport(task_id=task_id, succeeded=False,
                              summary="1/1 steps completed, run stopped: human declined",
                              status="cancelled",
                              task={"steps": [{"index": 0, "status": "skipped"}]}))
        return rep

    monkeypatch.setattr("omnipilot.ui.api.run_task", fake)
    return seen


def _start(client, instruction="do a thing", **overrides):
    body = {"instruction": instruction}
    body.update(overrides)
    return client.post("/tasks", json=body)


# ---- health ----------------------------------------------------------------

def test_health_reports_active_runs():
    reg, client = _client()
    r = client.get("/health")
    assert r.json() == {"ok": True, "active": 0}
    assert client.post("/tasks", json={"instruction": ""}).status_code == 422


# ---- plain start ------------------------------------------------------------

def test_start_task_is_202_and_runs(monkeypatch):
    reg, client = _client()
    seen = _install_fake(monkeypatch, "plain")
    r = _start(client, verify=False, max_steps=7)
    assert r.status_code == 202
    task_id = r.json()["task_id"]
    assert len(task_id) == 12
    report = _wait_report(reg, task_id)
    assert report["succeeded"] and report["status"] == "completed"
    assert seen["options"].max_steps == 7 and not seen["options"].verify
    assert seen["options"].live is False
    # the run is registered as finished now
    _wait_not_running(reg, task_id)
    assert reg.run_info(task_id)["running"] is False


# ---- approvals over HTTP ------------------------------------------------------

def _pending_question(client, task_id, timeout=5.0):
    d0 = time.monotonic()
    while time.monotonic() - d0 < timeout:
        r = client.get("/pending")
        for q in r.json()["pending"]:
            if q["task_id"] == task_id:
                return q
        time.sleep(0.01)
    raise AssertionError(f"no pending question for {task_id} within {timeout}s")


def test_approve_unblocks_a_running_task(monkeypatch):
    reg, client = _client()
    _install_fake(monkeypatch, "block")
    task_id = _start(client, "send the draft email").json()["task_id"]

    q = _pending_question(client, task_id)
    assert q["step_index"] == 0
    assert q["step_surface"] == "browser"
    assert "send mail" in q["reason"]
    assert "click send" in q["step_description"]

    r = client.post(f"/tasks/{task_id}/approve", json={"approved": True, "note": "ui-yes"})
    assert r.status_code == 200 and r.json()["approved"] is True
    report = _wait_report(reg, task_id)
    assert report["succeeded"] is True
    _wait_not_running(reg, task_id)
    assert reg.run_info(task_id)["running"] is False


def test_decline_cancels_a_running_task(monkeypatch):
    reg, client = _client()
    _install_fake(monkeypatch, "block")
    task_id = _start(client).json()["task_id"]
    _pending_question(client, task_id)
    r = client.post(f"/tasks/{task_id}/decline", json={"approved": False, "note": "no thanks"})
    assert r.status_code == 200 and r.json()["approved"] is False
    _wait_report(reg, task_id)


def test_answer_endpoints_404_without_pending(monkeypatch):
    reg, client = _client()
    _install_fake(monkeypatch, "plain")
    r = client.post("/tasks/unknown-123456/approve", json={"approved": True})
    assert r.status_code == 404
    assert "no pending approval" in r.json()["detail"]
    r = client.post("/tasks/unknown-123456/decline", json={"approved": False})
    assert r.status_code == 404


def test_pending_is_empty_when_nothing_waits(monkeypatch):
    reg, client = _client()
    _install_fake(monkeypatch, "plain")
    assert client.get("/pending").json() == {"pending": []}


# ---- stop --------------------------------------------------------------------

def test_stop_is_202_while_running_and_404_afterwards(monkeypatch):
    reg, client = _client()
    _install_fake(monkeypatch, "block")
    task_id = _start(client).json()["task_id"]
    _pending_question(client, task_id)       # fake is blocked → thread alive

    r = client.post(f"/tasks/{task_id}/stop")
    assert r.status_code == 202
    assert r.json() == {"task_id": task_id, "stop_requested": True}

    client.post(f"/tasks/{task_id}/decline", json={"approved": False})   # release the fake
    _wait_report(reg, task_id)
    _wait_not_running(reg, task_id)    # stop() reads thread liveness — wait for death

    r = client.post(f"/tasks/{task_id}/stop")
    assert r.status_code == 404
    assert "task not running" in r.json()["detail"]


def test_stop_unknown_task_is_404():
    reg, client = _client()
    assert client.post("/tasks/no-such-task/stop").status_code == 404


# ---- task views -----------------------------------------------------------------

def test_task_detail_after_run(monkeypatch):
    reg, client = _client()
    _install_fake(monkeypatch, "plain")
    task_id = _start(client, "inspect me").json()["task_id"]
    _wait_report(reg, task_id)
    d = client.get(f"/tasks/{task_id}").json()
    assert d["task_id"] == task_id
    assert d["report"]["succeeded"] is True
    assert "inspect me" in d["instruction"]


def test_task_detail_404_for_unknown_task():
    reg, client = _client()
    r = client.get("/tasks/never-created-0")
    assert r.status_code == 404
    assert "task not found" in r.json()["detail"]


def test_task_list_shows_live_runs(monkeypatch):
    reg, client = _client()
    _install_fake(monkeypatch, "block")
    task_id = _start(client, "live row check").json()["task_id"]
    _pending_question(client, task_id)

    row = next(t for t in client.get("/tasks").json()["tasks"]
               if t["task_id"] == task_id)
    assert row["live"] is True
    assert row["status"] == "running"
    assert "live row check" in row["instruction"]

    client.post(f"/tasks/{task_id}/approve", json={"approved": True})   # let the worker finish
    _wait_report(reg, task_id)
