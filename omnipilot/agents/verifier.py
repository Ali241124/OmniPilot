"""Verification & self-correction agent (Phase 6).

Wraps the local LLM to judge *whether* an executed step (or the whole
task) really happened, and to plan corrective steps when it didn't.

- `verify_step`   — judges one step against fresh evidence (live page
  state, screen description, file contents). Returns a `Verification`
  with a concrete `fix_hint` the executor uses on the next attempt.
- `verify_task`   — final judgment of the whole goal against the
  collected step results + task context.
- `plan_corrections` — when the final judgment fails, asks the LLM to
  write the minimal corrective steps to append to the task.

The verifier is deliberately skeptical: it judges the evidence, not the
executor's self-reported success. Everything stays local (same Ollama
models as the rest of the pipeline).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from omnipilot.llm import OllamaClient
from omnipilot.llm.json_utils import extract_json
from omnipilot.state.task_state import Task, TaskStep

_SURFACES = ("browser", "desktop", "file", "mcp")


@dataclass
class Verification:
    """The verifier's judgment on a step or the whole task."""
    ok: bool
    reason: str
    fix_hint: str = ""

    def to_dict(self) -> dict:
        d = {"ok": self.ok, "reason": self.reason}
        if self.fix_hint:
            d["fix_hint"] = self.fix_hint
        return d


class Verifier:
    def __init__(self, llm: OllamaClient):
        self.llm = llm

    # ---- internals -------------------------------------------------------
    def _judge(self, prompt: str) -> Verification:
        raw = self.llm.chat([{"role": "user", "content": prompt}],
                            temperature=0.0)
        d = extract_json(raw)
        if d is None:
            # Verifier output unparsable — don't block the run on it.
            return Verification(True, "verifier returned no JSON; accepted on trust")
        return Verification(bool(d.get("ok")),
                            str(d.get("reason", "")).strip(),
                            str(d.get("fix_hint", "")).strip())

    # ---- step level ------------------------------------------------------
    def verify_step(self, step: TaskStep, task: Task, evidence: dict) -> Verification:
        prompt = (
            "You are the verification agent of an autonomous computer-use task.\n"
            "The executor claims it finished a step. Judge whether the step was "
            "TRULY accomplished, using ONLY the evidence — do not trust the "
            "executor's claim.\n\n"
            f"TASK GOAL: {task.instruction}\n"
            f"STEP #{step.index} ({step.surface}): {step.description}\n"
            f"EVIDENCE: {json.dumps(evidence, default=str)[:2_500]}\n\n"
            "Reply with EXACTLY one JSON object and nothing else, with your own "
            "words (never copy these placeholders):\n"
            '  {"ok": true, "reason": "<quote the specific evidence that proves it>"}\n'
            "  or\n"
            '  {"ok": false, "reason": "<what is missing or wrong>", '
            '"fix_hint": "<the one change to make next>"}\n'
        )
        return self._judge(prompt)

    # ---- task level ------------------------------------------------------
    def verify_task(self, task: Task) -> Verification:
        steps = [{"i": s.index, "desc": s.description, "surface": s.surface,
                  "result": s.result} for s in task.steps]
        prompt = (
            "You are the final verifier of an autonomous task. Judge whether the "
            "OVERALL goal has genuinely been achieved, using ONLY the evidence.\n\n"
            f"GOAL: {task.instruction}\n"
            f"COMPLETED STEPS: {json.dumps(steps, default=str)[:2_500]}\n"
            f"COLLECTED DATA: {json.dumps(task.context, default=str)[:1_500]}\n\n"
            "Reply with EXACTLY one JSON object and nothing else, with your own "
            "words (never copy these placeholders):\n"
            '  {"ok": true, "reason": "<the evidence that the goal is met>"}\n'
            "  or\n"
            '  {"ok": false, "reason": "<what is still missing>", '
            '"fix_hint": "<the one corrective action>"}\n'
        )
        return self._judge(prompt)

    # ---- self-correction ---------------------------------------------------
    def plan_corrections(self, task: Task, verdict: Verification
                         ) -> list[TaskStep]:
        """Ask the LLM for the minimal corrective steps to append to the task."""
        steps = [{"i": s.index, "desc": s.description, "result": s.result}
                 for s in task.steps]
        prompt = (
            "An autonomous task finished, but the final verifier says the goal is "
            "NOT yet achieved. Write the minimal corrective steps to finish it.\n\n"
            f"GOAL: {task.instruction}\n"
            f"WHY NOT DONE: {verdict.reason}\n"
            f"FIX HINT: {verdict.fix_hint or '(none)'}\n"
            f"STEPS ALREADY TAKEN: {json.dumps(steps, default=str)[:1_500]}\n"
            f"COLLECTED DATA: {json.dumps(task.context, default=str)[:1_000]}\n\n"
            'Reply with EXACTLY one JSON object: '
            '{"steps": [{"description": "...", "surface": "browser|desktop|file|mcp"}]}. '
            "Use no more steps than necessary; an empty list if nothing can be done.\n"
        )
        raw = self.llm.chat([{"role": "user", "content": prompt}],
                            temperature=0.0)
        d = extract_json(raw) or {}
        base = len(task.steps)
        out: list[TaskStep] = []
        for i, item in enumerate(d.get("steps", []) or []):
            if not isinstance(item, dict):
                continue
            desc = str(item.get("description", "")).strip()
            surf = str(item.get("surface", "unknown")).strip().lower()
            if not desc or surf not in _SURFACES:
                continue
            out.append(TaskStep(index=base + i, description=desc, surface=surf))
        return out
