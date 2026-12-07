"""Multi-task routing: app control, app launch and shell commands.

Regression cover for the run where
  * "Close the currently open folder in Visual Studio Code" was answered
    with a document search,
  * "Open PowerShell" failed, and
  * "Run the Python --version command" hit
    `unknown desktop op 'run_command'`.
"""
import pytest

from omnipilot.agents.executor import SurfaceDispatcher
from omnipilot.agents.planner import (
    infer_surface,
    looks_like_app_control,
    looks_like_shell_command,
)
from omnipilot.state.task_state import Task, TaskStep
from omnipilot.tools import apps, shell


class FakeLLM:
    def __init__(self, reply: str = "{}"):
        self.reply = reply
        self.calls = 0

    def chat(self, messages, temperature=0.0):
        self.calls += 1
        return self.reply


# ---- surface routing ------------------------------------------------------

def test_closing_a_folder_in_an_editor_is_desktop_not_a_document_search():
    step = "Close the currently open folder in Visual Studio Code"
    assert looks_like_app_control(step)
    assert infer_surface(step) == "desktop"


def test_open_powershell_routes_to_desktop():
    assert infer_surface("Open PowerShell") == "desktop"


def test_version_check_is_a_shell_command_on_desktop():
    step = "Run the Python --version command"
    assert looks_like_shell_command(step)
    assert infer_surface(step) == "desktop"


def test_document_search_is_still_the_file_surface():
    assert infer_surface("Search my Documents for the Q3 invoice") == "file"
    assert infer_surface("Read Documents/report.docx") == "file"


def test_web_page_steps_stay_on_the_browser_surface():
    assert infer_surface("Open https://example.com") == "browser"
    assert infer_surface("Read the page title on the browser tab") == "browser"


# ---- executor behavior ----------------------------------------------------

def test_misrouted_control_step_is_repaired_at_dispatch(monkeypatch):
    monkeypatch.setattr("omnipilot.tools.desktop.DesktopController.hotkey",
                        lambda self, *keys: True)
    step = TaskStep(0, "Close the folder in Visual Studio Code", "file")
    task = Task(instruction="close the folder", steps=[step])
    dispatcher = SurfaceDispatcher(llm=FakeLLM('{"op": "done", "summary": "ok"}'),
                                   live=False)
    report = dispatcher.dispatch(step, task)
    assert step.surface == "desktop"
    assert report.ok


def test_open_app_is_launched_without_asking_the_llm(monkeypatch):
    started = []
    monkeypatch.setattr(apps, "launch",
                        lambda name, dry_run=False: (started.append(name) or
                                                     apps.LaunchResult(True, f"opened {name}")))
    llm = FakeLLM('{"op": "done"}')
    step = TaskStep(0, "Open PowerShell", "desktop")
    task = Task(instruction="open powershell", steps=[step])
    report = SurfaceDispatcher(llm=llm).dispatch(step, task)
    assert report.ok
    assert started == ["PowerShell"]
    assert llm.calls == 0


def test_run_command_op_executes_the_command(monkeypatch):
    seen = {}

    def fake_run(command, timeout=60, **kw):
        seen["command"] = command
        return shell.ShellResult(True, command, "Python 3.11.9", 0,
                                 "Python 3.11.9")

    monkeypatch.setattr(shell, "run", fake_run)
    llm = FakeLLM('{"op": "run_command", "command": "python --version"}')
    step = TaskStep(0, "Run the Python --version command", "desktop")
    task = Task(instruction="run python --version", steps=[step])
    report = SurfaceDispatcher(llm=llm).dispatch(step, task)
    assert report.ok
    assert seen["command"] == "python --version"
    assert task.context["last_command"]["stdout"] == "Python 3.11.9"


def test_key_sequence_op_presses_chords(monkeypatch):
    calls = []
    monkeypatch.setattr("omnipilot.tools.desktop.DesktopController.hotkey",
                        lambda self, *keys: (calls.append(("hotkey", keys)) or True))
    monkeypatch.setattr("omnipilot.tools.desktop.DesktopController.press",
                        lambda self, key: (calls.append(("press", key)) or True))
    llm = FakeLLM('{"op": "keys", "sequence": [["ctrl", "k"], ["f"]]}')
    step = TaskStep(0, "Close the folder in Visual Studio Code", "desktop")
    task = Task(instruction="close the folder", steps=[step])
    report = SurfaceDispatcher(llm=llm).dispatch(step, task)
    assert report.ok
    assert calls == [("hotkey", ("ctrl", "k")), ("press", "f")]


# ---- shell tool -----------------------------------------------------------

def test_shell_runs_and_captures_output():
    result = shell.run("echo omnipilot-shell")
    assert result.ok and "omnipilot-shell" in result.stdout


def test_shell_refuses_destructive_commands():
    result = shell.run("format c:")
    assert not result.ok and "refused" in result.detail


def test_extract_app_name():
    assert apps.extract_app_name("Open Visual Studio Code") == "Visual Studio Code"
    assert apps.extract_app_name("Launch the Spotify app") == "Spotify"
    assert apps.extract_app_name("Close the folder in Visual Studio Code") == ""
