"""File & excel surfaces — real dispatcher, scripted LLM actions."""
import json
from pathlib import Path

from omnipilot.agents.executor import SurfaceDispatcher
from omnipilot.state.task_state import Task, TaskStep


class ActionLLM:
    def __init__(self, action):
        self.action = action
        self.calls = 0

    def chat(self, messages, temperature=0.0):
        self.calls += 1
        return json.dumps(self.action)


def _task_step(desc, surface="file"):
    task = Task(instruction=desc)
    return task, TaskStep(index=0, description=desc, surface=surface)


def test_file_search_returns_real_paths(tmp_path):
    (tmp_path / "invoice_march.txt").write_text("paid in full", encoding="utf-8")
    (tmp_path / "march_invoice.docx").write_bytes(b"not a zip")   # unreadable, still found by name
    llm = ActionLLM({"op": "search", "query": "invoice march",
                     "kind": "content", "root": str(tmp_path), "limit": 5})
    task, step = _task_step("find the march invoice")
    report = SurfaceDispatcher(llm=llm).dispatch(step, task)
    assert report.ok, report.detail
    paths = {Path(h["path"]).name for h in task.context["search_results"]}
    assert "invoice_march.txt" in paths
    assert "1 document" in report.detail or "2 document" in report.detail


def test_file_read_document_uses_extraction(tmp_path, monkeypatch):
    doc = tmp_path / "notes.txt"
    doc.write_text("hello from disk", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    llm = ActionLLM({"op": "read_file", "path": str(doc)})
    task, step = _task_step("read notes")
    report = SurfaceDispatcher(llm=llm).dispatch(step, task)
    assert report.ok and "hello from disk" in report.result["content"]


def test_unknown_surface_is_rescued_from_wording(tmp_path):
    doc = tmp_path / "budget.txt"
    doc.write_text("budget numbers", encoding="utf-8")
    llm = ActionLLM({"op": "search", "query": "budget", "kind": "name",
                     "root": str(tmp_path)})
    task, step = _task_step("Search my documents for budget", surface="unknown")
    report = SurfaceDispatcher(llm=llm).dispatch(step, task)
    assert report.ok, report.detail
    assert step.surface == "file"


def test_list_step_uses_previous_search_results_without_another_llm_call():
    task, step = _task_step("List the matching files")
    task.context["search_results"] = [
        {"path": "C:/Users/me/Documents/invoice.txt", "name": "invoice.txt",
         "score": 60, "snippet": "Q3 invoice paid", "size": 10,
         "matched": "name+content"}]
    llm = ActionLLM({"op": "search", "query": "placeholder"})
    report = SurfaceDispatcher(llm=llm).dispatch(step, task)
    assert report.ok and llm.calls == 0
    assert "invoice.txt" in report.result["summary"]


def test_placeholder_query_falls_back_to_the_step_wording(tmp_path):
    (tmp_path / "contract.txt").write_text("contract text", encoding="utf-8")
    llm = ActionLLM({"op": "search", "query": "words or a file name",
                     "root": str(tmp_path)})
    task, step = _task_step("Search for the contract")
    report = SurfaceDispatcher(llm=llm).dispatch(step, task)
    assert report.ok, report.detail
    assert task.context["search_results"][0]["name"] == "contract.txt"


def test_open_app_launches_through_the_os(monkeypatch):
    from omnipilot.tools import apps as apps_mod
    seen = []

    def fake_launch(name):
        seen.append(name)
        return apps_mod.LaunchResult(True, f"opened {name}",
                                     apps_mod.AppEntry(name, "x"))

    monkeypatch.setattr(apps_mod, "launch", fake_launch)
    llm = ActionLLM({"op": "open_app", "name": "Chrome"})
    task, step = _task_step("Open Chrome", surface="desktop")
    report = SurfaceDispatcher(llm=llm).dispatch(step, task)
    assert report.ok and seen == ["Chrome"]
    assert "Chrome" in report.detail


def test_app_open_tagged_browser_is_rerouted_to_desktop(monkeypatch):
    from omnipilot.tools import apps as apps_mod
    seen = []
    monkeypatch.setattr(apps_mod, "launch",
                        lambda name: (seen.append(name) or
                                      apps_mod.LaunchResult(True, f"opened {name}")))
    llm = ActionLLM({"op": "open_app", "name": "Notepad"})
    task, step = _task_step("Open Notepad", surface="browser")
    report = SurfaceDispatcher(llm=llm).dispatch(step, task)
    assert report.ok and seen == ["Notepad"]
    assert step.surface == "desktop"


def test_excel_write_and_read(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    llm = ActionLLM({"op": "write_rows", "path": "output/data.xlsx",
                     "rows": [["Name", "Age"], ["Ann", 30]]})
    task, step = _task_step("save rows to a spreadsheet", surface="excel")
    report = SurfaceDispatcher(llm=llm).dispatch(step, task)
    assert report.ok, report.detail
    assert (tmp_path / "output" / "data.xlsx").exists()

    from omnipilot.tools.documents import extract_text
    assert "Ann" in extract_text(tmp_path / "output" / "data.xlsx")
