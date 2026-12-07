"""The console's voice route: instant answers and agent handoff."""
import time

from fastapi.testclient import TestClient

from omnipilot.ui.api import create_app
from omnipilot.ui.registry import TaskRegistry
from omnipilot.execution import RunReport


def test_assistant_answers_instantly():
    reg = TaskRegistry()
    client = TestClient(create_app(registry=reg))
    r = client.post("/assistant", json={"text": "what time is it"})
    assert r.status_code == 200
    body = r.json()
    assert "It's" in body["reply"]
    assert body["action"] == "reply" and body["task_id"] is None
    assert reg.active_runs() == []


def test_assistant_hands_open_ended_requests_to_the_agent(monkeypatch):
    seen = {}

    def fake_run_task(instruction, options, gate, kill_event=None, task_id=None):
        seen["instruction"] = instruction
        seen["options"] = options
        return RunReport(task_id=task_id, succeeded=True,
                         summary="all done", status="completed",
                         task={"steps": []})

    monkeypatch.setattr("omnipilot.ui.api.run_task", fake_run_task)
    reg = TaskRegistry()
    client = TestClient(create_app(registry=reg))

    r = client.post("/assistant", json={"text": "write a poem about my day",
                                        "live": False, "verify": False})
    body = r.json()
    assert r.status_code == 200
    assert body["action"] == "task" and body["task_id"]
    assert "Working on it" in body["reply"]

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        info = reg.run_info(body["task_id"])
        if info and info.get("report"):
            break
        time.sleep(0.01)
    assert info and info["report"]["succeeded"] is True
    assert seen["instruction"] == "write a poem about my day"
    assert seen["options"].verify is False


def test_assistant_rejects_empty_text():
    reg = TaskRegistry()
    client = TestClient(create_app(registry=reg))
    assert client.post("/assistant", json={"text": ""}).status_code == 422
