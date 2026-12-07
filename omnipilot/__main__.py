"""OmniPilot CLI.

Usage:
  python -m omnipilot plan "Open Chrome, visit LinkedIn, ..."
  python -m omnipilot status <task_id>
  python -m omnipilot health
  python -m omnipilot shot [label]
  python -m omnipilot describe <screenshot> [hint]
  python -m omnipilot locate <screenshot> "element to find"
"""
from __future__ import annotations

import argparse
import json
import sys

from omnipilot.llm import OllamaClient, LLMError
from omnipilot.agents.planner import Planner
from omnipilot.agents.vision import VisionAgent
from omnipilot.tools.screenshots import capture
from omnipilot.tools.desktop import DesktopController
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

    sp2 = sub.add_parser("shot", help="Capture the screen to a timestamped PNG")
    sp2.add_argument("label", nargs="?", default="", help="short label for the filename")

    sd = sub.add_parser("describe", help="Describe a screenshot with the vision model")
    sd.add_argument("screenshot")
    sd.add_argument("hint", nargs="?", default="", help="what you are looking for")

    sl = sub.add_parser("locate", help="Locate an element in a screenshot")
    sl.add_argument("screenshot")
    sl.add_argument("target", help="description of the element to find")

    sd3 = sub.add_parser("type", help="Type text (dry-run by default — no real input)")
    sd3.add_argument("text")
    sd3.add_argument("--live", action="store_true",
                      help="actually drive the keyboard (default is dry-run)")

    sc = sub.add_parser("click", help="Click at x,y (dry-run by default)")
    sc.add_argument("x", type=int)
    sc.add_argument("y", type=int)
    sc.add_argument("--live", action="store_true",
                      help="actually move the cursor and click")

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

    if args.cmd == "shot":
        path = capture(label=args.label)
        print(f"Captured: {path}")
        return 0

    if args.cmd in ("describe", "locate") and not llm.check_health():
        print("ERROR: Ollama is not running. Start it with: ollama serve", file=sys.stderr)
        return 1
    if args.cmd == "describe":
        obs = VisionAgent(llm).describe(args.screenshot, prompt_hint=args.hint)
        print(f"Image     : {obs.image_path}")
        print(f"\nDescription:\n{obs.description}\n")
        print("Elements:")
        for e in obs.elements:
            print(f"  - {e}")
        return 0
    if args.cmd == "locate":
        loc = VisionAgent(llm).locate(args.screenshot, args.target)
        print(f"Target  : {loc.element}")
        print(f"Found   : {loc.found}")
        print(f"Region  : {loc.region}")
        print(f"Details : {loc.details}")
        return 0

    if args.cmd in ("type", "click"):
        live = getattr(args, "live", False)
        ctrl = DesktopController(dry_run=not live)
        if args.cmd == "type":
            ctrl.type_text(args.text)
        else:
            ctrl.click(args.x, args.y)
        print(f"mode: {'LIVE' if live else 'dry-run'}\n")
        print(ctrl.summary())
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
