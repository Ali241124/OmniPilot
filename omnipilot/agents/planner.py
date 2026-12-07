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
from typing import Optional

from omnipilot.llm import OllamaClient
from omnipilot.llm.json_utils import extract_json
from omnipilot.state.task_state import Task, TaskStep, TaskStatus

SURFACES = ("browser", "desktop", "file", "excel", "mcp", "unknown")

_SYSTEM = """You are OmniPilot's Planner Agent.
Your job is ONLY to break a user instruction into a clear, ordered list of
executable sub-tasks. Do NOT act on them. For each step, pick the single
best tool surface from: browser, desktop, file, excel, mcp, unknown.

Definitions:
- browser: any action on a web page (open URL, search, click, read, fill a form, navigate).
- desktop: any action on a desktop application (open an app, click, keyboard).
- file: reading/creating/organizing files or folders on disk.
- excel: reading/writing a spreadsheet (.xlsx/.csv).
- mcp: calling a tool on an external MCP server configured in config/mcp.json.
- unknown: genuinely cannot be determined yet.

Rules:
- Keep steps atomic (one action each) and in dependency order.
- Prefer the fewest steps that fully cover the instruction.
- Include a final verification step when the instruction has a clear
  success condition (e.g. "a file is saved", "5 results collected").
- Reply with a short one-line interpretation first, then a JSON block.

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

        if not task.steps:
            # Never return an empty plan — fall back to a single catch-all
            # step so downstream execution always has something to do.
            task.steps = [TaskStep(index=0, description=instruction, surface="unknown")]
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
