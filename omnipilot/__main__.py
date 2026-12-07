"""OmniPilot CLI.

Usage:
  python -m omnipilot plan "Open Chrome, visit LinkedIn, search for AI
      Engineer Intern jobs in Lahore, collect five listings, save to Excel"
  python -m omnipilot status <task_id>
  python -m omnipilot health
"""
from __future__ import annotations

import argparse
import json
import sys

from omnipilot.llm import OllamaClient, LLMError
from omnipilot.agents.planner import Planner
from omnipilot.state.task_state import Task, load_task, STATE_DIR


def _print_plan(task: Task) -> None:
    print("\n=== OmniPilot plan ===")
    print(f"Task ID : {task.task_id}")
    print(f"Goal    : {task.instruction}")
    if task.plan_note:
        print(f"Interp  : {task.plan_note}")
    print(f"Steps   : {len(task.steps)}")
    for s in task.steps:
        print(f"  [{s.status.value:7}] #{s.index} ({s.surface:7}) {s.description}")
    saved = task.save()
    print(f"\nSaved to: {saved}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="omnipilot")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("plan", help="Plan an instruction into steps")
    sp.add_argument("instruction", help="Natural-language instruction")

    ss = sub.add_parser("status", help="Show a saved task's status")
    ss.add_argument("task_id")

    sub.add_parser("health", help="Check Ollama connectivity")

    args = p.parse_args(argv)
    llm = OllamaClient()

    if args.cmd == "health":
        ok = llm.check_health()
        print(f"Ollama @ {llm.cfg.base_url}: {'OK' if ok else 'UNREACHABLE'}")
        print(f"text model   : {llm.cfg.text_model}")
        print(f"vision model : {llm.cfg.vision_model}")
        return 0 if ok else 1

    if args.cmd == "status":
        task = load_task(args.task_id)
        _print_plan(task)
        return 0

    # plan
    if not llm.check_health():
        print("ERROR: Ollama is not running. Start it with: ollama serve", file=sys.stderr)
        return 1
    try:
        planner = Planner(llm)
        task = planner.plan(args.instruction)
    except LLMError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    _print_plan(task)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
