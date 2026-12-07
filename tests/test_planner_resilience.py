"""Planner resilience — truncated model JSON must still produce a plan."""
import json

from omnipilot.llm.json_utils import extract_json
from omnipilot.agents.planner import Planner, infer_surface


TRUNCATED = (
    "INTERPRETATION: Extract the page title from the web page.\n"
    "PLAN:\n```json\n[\n"
    '  {"description": "Open the URL in the browser", "surface": "browser"},\n'
    '  {"description": "Extract the page title", "surface": "browser"}\n'
)


def test_truncated_array_is_repaired():
    got = extract_json(TRUNCATED)
    assert isinstance(got, list) and len(got) == 2
    assert got[1]["description"] == "Extract the page title"


def test_truncated_mid_object_keeps_what_was_complete():
    text = '[{"description": "a", "surface": "file"}, {"description": "b", "surf'
    got = extract_json(text)
    # The complete first step survives; the cut second step may keep the
    # fields it did finish (its surface is inferred later).
    assert got[0] == {"description": "a", "surface": "file"}
    assert all(isinstance(item, dict) and item.get("description") for item in got)


def test_truncated_inside_string():
    text = '[{"description": "read the rep'
    got = extract_json(text)
    assert isinstance(got, list) and got[0]["description"].startswith("read the rep")


def test_infer_surface_from_wording():
    assert infer_surface("Open https://example.com") == "browser"
    assert infer_surface("Extract the page title") == "browser"
    assert infer_surface("Search my Documents for the invoice") == "file"
    assert infer_surface("Read Documents/report.docx") == "file"
    assert infer_surface("Save the rows to budget.xlsx") == "excel"
    assert infer_surface("Click the Save button in Notepad") == "desktop"
    assert infer_surface("xyzzy") == "unknown"


class OneShotLLM:
    """Returns each scripted reply in order (str or Exception)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def chat(self, messages, temperature=0.0):
        self.calls += 1
        r = self.replies.pop(0) if self.replies else ""
        if isinstance(r, Exception):
            raise r
        return r


def test_planner_parses_truncated_plan():
    llm = OneShotLLM([TRUNCATED])
    task = Planner(llm).plan("Visit https://example.com and extract the page title")
    assert [s.surface for s in task.steps] == ["browser", "browser"]
    assert llm.calls == 1


def test_planner_rescues_unknown_surfaces():
    reply = ('INTERPRETATION: search\nPLAN:\n```json\n'
             '[{"description": "Search my documents for the invoice", '
             '"surface": "unknown"}]\n```')
    task = Planner(OneShotLLM([reply])).plan("find the invoice document")
    assert task.steps[0].surface == "file"


def test_planner_retries_once_then_uses_inferred_fallback():
    llm = OneShotLLM(["I cannot help with that.", "still not json"])
    task = Planner(llm).plan("Visit https://example.com and note the title")
    assert llm.calls == 2
    assert len(task.steps) == 1
    # The fallback step must still be runnable, not "unknown".
    assert task.steps[0].surface == "browser"


def test_document_search_task_forces_file_surface():
    reply = ('INTERPRETATION: find it\nPLAN:\n```json\n['
             '{"description": "Open the Documents app", "surface": "desktop"}, '
             '{"description": "Search for the Q3 invoice", "surface": "desktop"}]\n```')
    task = Planner(OneShotLLM([reply])).plan("Search my Documents for the Q3 invoice")
    assert [s.surface for s in task.steps] == ["file", "file"]


def test_web_search_stays_on_the_browser_surface():
    reply = ('INTERPRETATION: web search\nPLAN:\n```json\n['
             '{"description": "Search the web for OmniPilot", "surface": "browser"]\n```')
    task = Planner(OneShotLLM([reply])).plan("Search the web for OmniPilot")
    assert task.steps[0].surface == "browser"


def test_planner_never_returns_empty_plan():
    task = Planner(OneShotLLM(["nope", "nope"])).plan("do something vague")
    assert len(task.steps) == 1
    assert task.steps[0].description == "do something vague"
