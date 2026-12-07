"""Planner Agent.

Turns a natural-language instruction into an ordered list of executable
sub-tasks (`TaskStep`s). It runs two passes:

1. **Intent pass** — confirm it understands the goal and surface any
   ambiguity (fills `Task.plan_note`).
2. **Plan pass** — emit a strict JSON array of steps, each tagged with
   the tool *surface* that will perform it.

The plan is pure data: nothing is executed here. Execution is a later
phase. This keeps the Planner cheap and testable in isolation.
"""
from __future__ import annotations

import json
import re
from typing import Optional

from omnipilot.llm import OllamaClient
from omnipilot.llm.json_utils import extract_json
from omnipilot.state.task_state import Task, TaskStep, TaskStatus

SURFACES = ("browser", "desktop", "file", "excel", "mcp", "unknown")

# Heuristics used only to rescue a step the model left as "unknown".
# Deliberately conservative: they pick a plausible surface from wording.
_URL_RE = re.compile(r"https?://|\bwww\.", re.I)
_BROWSER_RE = re.compile(
    r"\b(web ?page|webpage|website|web site|browser|chrome|firefox|edge|safari|"
    r"page|tab|url|navigate|google|search the web|online|link)\b", re.I)
_EXCEL_RE = re.compile(r"\b(xlsx|xlsm|excel|spreadsheet|workbook|csv)\b", re.I)
_DOCUMENT_RE = re.compile(
    r"\b(document|documents|docx|pdf|note|notes|invoice|contract|resume|"
    r"folder|directory|file|files|disk|downloads)\b", re.I)
# "find/search my documents for X" is a file-system search, not an app.
_SEARCH_FILE_RE = re.compile(
    r"\b(search|find|look for|locate|summari[sz]e)\b[^.]*\b(document|"
    r"documents|files?|folders?|pdf|docx|xlsx|csv|invoice|contract)\b", re.I)
_DESKTOP_RE = re.compile(
    r"\b(app|application|window|notepad|calculator|explorer|settings|desktop|"
    r"click|type|typing|keyboard|mouse|screenshot|screen|menu|dialog)\b", re.I)
_APP_NAMES = (
    "chrome", "edge", "firefox", "opera", "brave", "notepad", "word",
    "excel", "powerpoint", "outlook", "spotify", "calculator", "calc",
    "paint", "explorer", "files", "settings", "terminal", "cmd",
    "powershell", "vscode", "visual studio code", "code", "discord",
    "slack", "teams", "steam", "whatsapp", "telegram",
)
_OPEN_APP_RE = re.compile(r"^\s*(?:please\s+)?(open|launch|start|run)\b", re.I)

# Controlling an app that is already running (close its folder, new tab,
# minimize, save) is desktop work — never a disk/document search.
_CONTROL_VERB_RE = re.compile(
    r"\b(close|quit|exit|hide|minimize|maximize|restore|focus|activate|"
    r"switch|bring(?:\s+(?:up|to\s+front))?|toggle|new\s+(?:tab|window|file)|"
    r"save|rename|zoom)\b", re.I)

# "run python --version", "execute the build script", "run `dir`".
_SHELL_RE = re.compile(
    r"\b(?:run|execute|invoke)\b[^.]*\b(?:command|commands|shell|powershell|"
    r"cmd|terminal|script|pip|npm|git)\b"
    r"|\b(?:python|py|pip|git|npm|node|java|curl|winget|dotnet)\s+"
    r"(?:--version|-v|version)\b"
    r"|`[^`]+`",
    re.I)


def looks_like_app_control(description: str) -> bool:
    """True for step text like 'Close the folder in Visual Studio Code'."""
    d = str(description or "").strip()
    if not d or _URL_RE.search(d) or not _CONTROL_VERB_RE.search(d):
        return False
    low = d.lower()
    if any(re.search(rf"\b{re.escape(name)}\b", low) for name in _APP_NAMES):
        return True
    return bool(re.search(r"\b(window|app|application|editor|folder|document)\b", low))


def looks_like_shell_command(description: str) -> bool:
    """True when the step asks for a terminal command to be executed."""
    d = str(description or "").strip()
    if not d or _URL_RE.search(d):
        return False
    return bool(_SHELL_RE.search(d))


def looks_like_app_open(description: str) -> bool:
    """True for step text like 'Open Chrome' / 'Launch Notepad'."""
    d = str(description or "").strip()
    if not _OPEN_APP_RE.match(d) or _URL_RE.search(d):
        return False
    low = d.lower()
    return any(re.search(rf"\b{re.escape(name)}\b", low) for name in _APP_NAMES)


def _is_document_search_instruction(instruction: str) -> bool:
    """True when the whole instruction is about finding a local document."""
    if _URL_RE.search(instruction):
        return False
    if re.search(r"\b(web|internet|google|online|website|site|browser)\b",
                 instruction, re.I):
        return False
    return bool(_SEARCH_FILE_RE.search(instruction))


def infer_surface(description: str, instruction: str = "") -> str:
    """Best-effort surface for a step the planner tagged `unknown`.

    The small default model sometimes writes `"surface": "unknown"` (or
    truncates the reply). This keeps such a plan runnable instead of
    failing the whole task on an unimplemented surface.
    """
    text = f"{description} {instruction}".strip()
    if not text:
        return "unknown"
    if _EXCEL_RE.search(text) and not _URL_RE.search(text):
        return "excel"
    if looks_like_app_open(description):
        return "desktop"
    # "close the currently open folder in Visual Studio Code" must not turn
    # into a document search just because it says "folder".
    if looks_like_app_control(description):
        return "desktop"
    # A terminal command is executed by the desktop surface.
    if looks_like_shell_command(description):
        return "desktop"
    if _URL_RE.search(description) or _BROWSER_RE.search(description):
        return "browser"
    # A document/file search belongs to the file surface even if the step
    # happens to mention an app ("open the Documents app and search").
    if _SEARCH_FILE_RE.search(text):
        return "file"
    if _DESKTOP_RE.search(description):
        return "desktop"
    if _DOCUMENT_RE.search(text):
        return "file"
    if _URL_RE.search(instruction) or _BROWSER_RE.search(instruction):
        return "browser"
    return "unknown"

_SYSTEM = """You are OmniPilot's Planner Agent.
Your job is ONLY to break a user instruction into a clear, ordered list of
executable sub-tasks. Do NOT act on them. For each step, pick the single
best tool surface from: browser, desktop, file, excel, mcp, unknown.

Definitions:
- browser: any action on a web page (open URL, search, click, read, fill a form, navigate).
- desktop: any action on a desktop application (open an app, click, keyboard).
- file: reading/creating/organizing/searching files or folders on disk. This
  includes finding a document by name or by words inside it ("search my
  documents for the invoice", "find the report about Q3"), and reading its text.
- excel: reading/writing a spreadsheet (.xlsx/.csv).
- mcp: calling a tool on an external MCP server configured in config/mcp.json.
- unknown: genuinely cannot be determined yet.

Rules:
- Keep steps atomic (one action each) and in dependency order.
- Prefer the fewest steps that fully cover the instruction.
- Include a final verification step when the instruction has a clear
  success condition (e.g. "a file is saved", "5 results collected").
- "unknown" is a last resort — almost every instruction maps to one of
  the five real surfaces. Do not emit a step with surface "unknown"
  when a real surface fits.
- "note / check / verify / confirm" a thing on a web page is a
  browser step (read the page); doing it on a desktop app is a
  desktop step.
- Finding, opening, reading, summarising or searching a DOCUMENT or FILE
  stored on the computer is the `file` surface. Never plan to open a file
  manager or "Documents app" for that — the agent searches the disk itself.
- To OPEN AN APPLICATION (Chrome, Notepad, Excel, Spotify, Calculator,
  Settings, ...) use ONE desktop step like "Open Chrome". The desktop
  surface launches the app itself — never plan a browser `goto` for it.
- MULTI-TASKING: when the instruction lists several separate actions (one
  per line, or joined by "and then"), emit ONE step per action in the order
  given. Do not merge unrelated actions and do not drop any of them.
- CONTROLLING AN APP THAT IS ALREADY OPEN (close its folder, new tab,
  minimize, focus, save, type into it) is a `desktop` step. It is NOT a
  file/document search — never plan a disk search for it.
- RUNNING A TERMINAL COMMAND ("run python --version", "run `dir`") is a
  `desktop` step; copy the exact command into the description.
- Reply with a short one-line interpretation first, then a JSON block.
- Keep the plan short: at most 8 steps. Always close the JSON array with ].

Worked example
Instruction:
Visit https://en.wikipedia.org/wiki/Apple_Inc. and note the main heading
INTERPRETATION: Open the Wikipedia Apple Inc. article and read its main heading.
PLAN:
```json
[
  {"description": "Open https://en.wikipedia.org/wiki/Apple_Inc. in the browser", "surface": "browser"},
  {"description": "Read and record the main heading (h1) of the page", "surface": "browser"}
]
```

Worked example
Instruction:
Open Visual Studio Code
Close the currently open folder in Visual Studio Code
Open PowerShell
Run the Python --version command
INTERPRETATION: Open VS Code, close its folder, open PowerShell and run a version check.
PLAN:
```json
[
  {"description": "Open Visual Studio Code", "surface": "desktop"},
  {"description": "In Visual Studio Code press Ctrl+K then F to close the folder", "surface": "desktop"},
  {"description": "Open PowerShell", "surface": "desktop"},
  {"description": "Run `python --version` in the PowerShell window", "surface": "desktop"}
]
```

Worked example
Instruction:
Search my Documents for the Q3 invoice and summarise it
INTERPRETATION: Find the Q3 invoice document on disk and summarise it.
PLAN:
```json
[
  {"description": "Search the Documents folder for the Q3 invoice", "surface": "file"},
  {"description": "Read the matching document and summarise it", "surface": "file"}
]
```

Reply EXACTLY in this format:
INTERPRETATION: <one line>
PLAN:
```json
[
  {"description": "...", "surface": "browser"},
  {"description": "...", "surface": "excel"}
]
```"""


class Planner:
    def __init__(self, llm: OllamaClient):
        self.llm = llm

    def plan(self, instruction: str, task: Optional[Task] = None,
             mcp_tools: Optional[list[str]] = None) -> Task:
        task = task or Task(instruction=instruction)
        task.status = TaskStatus.READY

        user_msg = (
            f"Instruction:\n{instruction}\n"
        )
        if mcp_tools:
            user_msg += (
                f"\nConfigured MCP tools (reference them as server/tool): "
                f"{', '.join(mcp_tools)}\n"
            )
        user_msg += "\nNow give your interpretation and step plan."
        raw = self.llm.chat(
            [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": user_msg},
            ]
        )

        task.plan_note = self._interpretation(raw)
        task.steps = self._steps(raw)

        # Small local models sometimes drop the closing bracket or skip the
        # JSON entirely. One strict retry recovers most of those plans.
        if not task.steps:
            raw2 = self.llm.chat(
                [
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": (
                        f"Instruction:\n{instruction}\n\n"
                        "Your previous reply could not be parsed. Reply again with "
                        "ONLY a JSON array, no prose and no code fences, and make "
                        "sure it ends with ]. Example:\n"
                        '[{"description": "Open the URL in the browser", '
                        '"surface": "browser"}, {"description": "Read the page title", '
                        '"surface": "browser"}]'
                    )},
                ],
                temperature=0.0,
            )
            retry_steps = self._steps(raw2)
            if retry_steps:
                task.steps = retry_steps
            elif not task.plan_note:
                task.plan_note = self._interpretation(raw2)

        # A step the model could not classify is rescued from its wording.
        for step in task.steps:
            if step.surface == "unknown":
                step.surface = infer_surface(step.description, instruction)

        # "Search/find my documents for X" is a disk search. Small models
        # sometimes plan to open a file manager for it — send those steps
        # to the file surface, which actually searches the disk.
        if _is_document_search_instruction(instruction):
            for step in task.steps:
                if step.surface in ("desktop", "browser", "unknown") and re.search(
                        r"\b(search|find|list|read|open|summari[sz]e|review|"
                        r"look|collect|report|navigate)\b", step.description, re.I):
                    step.surface = "file"

        if not task.steps:
            # Never return an empty plan — one catch-all step with the most
            # plausible surface, so execution has something to try.
            task.steps = [TaskStep(index=0, description=instruction,
                                   surface=infer_surface(instruction, instruction))]
            task.plan_note = (task.plan_note + " (no structured steps; using catch-all)").strip()

        return task

    # ---- parsing --------------------------------------------------------
    @staticmethod
    def _interpretation(raw: str) -> str:
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("INTERPRETATION:"):
                return line[len("INTERPRETATION:"):].strip()
        # Fallback: first non-PLAN line.
        for line in raw.splitlines():
            line = line.strip()
            if line and not line.startswith("PLAN") and not line.startswith("```"):
                return line
        return ""

    @staticmethod
    def _steps(raw: str) -> list[TaskStep]:
        parsed = extract_json(raw)
        items: list = []
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict):
            # Tolerate a top-level object like {"steps": [...]}.
            items = parsed.get("steps") or parsed.get("plan") or []
        steps: list[TaskStep] = []
        for i, it in enumerate(items):
            if isinstance(it, dict):
                desc = str(it.get("description", "")).strip()
            elif isinstance(it, str):
                desc = it.strip()
            else:
                desc = str(it).strip()
            if not desc:
                continue
            surface = "unknown"
            if isinstance(it, dict):
                s = str(it.get("surface", "unknown")).strip().lower()
                surface = s if s in SURFACES else "unknown"
            steps.append(TaskStep(index=len(steps), description=desc, surface=surface))
        return steps
