"""OmniPilot CLI.

Usage:
  python -m omnipilot plan "Open Chrome, visit LinkedIn, ..."
  python -m omnipilot status <task_id>
  python -m omnipilot health
  python -m omnipilot shot [label]
  python -m omnipilot describe <screenshot> [hint]
  python -m omnipilot locate <screenshot> "element to find"
  python -m omnipilot run "..." [--live] [--hitl | --auto-approve]
  python -m omnipilot ui [--port 8377]   # Phase-8 control plane + approvals UI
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
    # Windows consoles default to cp1252; LLM output can contain arbitrary
    # unicode — never let an encoding error kill a run.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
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

    sb = sub.add_parser("browse", help="Open a URL in Playwright chromium (headless by default)")
    sb.add_argument("url")
    sb.add_argument("--headed", action="store_true", help="show the browser window")
    sb.add_argument("--find", default="", help="CSS selector to locate on the page")
    sb.add_argument("--find-role", default="", help="accessibility role to locate (e.g. button)")
    sb.add_argument("--find-name", default="", help="role name, e.g. 'Apply'")
    sb.add_argument("--text", action="store_true", help="print a text snippet of the page")

    # ---- Phase 7: MCP tool integration ----------------------------------
    sm = sub.add_parser("mcp-servers", help="List configured MCP servers and their tools")
    sm.add_argument("--config", default="", help="path to an mcp.json (default config/mcp.json)")

    scall = sub.add_parser("mcp-call", help="Call one MCP tool directly")
    scall.add_argument("server", help="server name from config/mcp.json")
    scall.add_argument("tool", help="tool name advertised by that server")
    scall.add_argument("args", nargs="?", default="{}",
                       help="JSON object of tool arguments")
    scall.add_argument("--config", default="", help="path to an mcp.json")
    scall.add_argument("--timeout", type=float, default=0,
                       help="override the server timeout (seconds)")

    sr = sub.add_parser("run", help="Plan AND autonomously execute an instruction (Phase 5)")
    sr.add_argument("instruction")
    sr.add_argument("--live", action="store_true",
                      help="desktop steps actually drive input (default: dry-run)")
    sr.add_argument("--headed", action="store_true",
                      help="show the browser window (default: headless)")
    sr.add_argument("--retries", type=int, default=2,
                      help="max retries per failed step (default 2)")
    sr.add_argument("--no-verify", action="store_true",
                      help="skip verification (pure Phase-5 execution)")
    sr.add_argument("--corrections", type=int, default=1,
                      help="max final goal-correction passes (default 1)")
    # ---- Phase 8: safety / HITL posture --------------------------------
    sr.add_argument("--hitl", action="store_true",
                      help="ask for approval on sensitive actions (interactive "
                           "console; non-interactive input declines)")
    sr.add_argument("--auto-approve", action="store_true",
                      help="auto-approve all safety ASKs (CI / unattended runs)")
    sr.add_argument("--max-steps", type=int, default=25,
                      help="hard action budget per task (default 25)")

    su = sub.add_parser("ui", help="Launch the Phase-8 control plane (FastAPI + uvicorn)")
    su.add_argument("--host", default="127.0.0.1")
    su.add_argument("--port", type=int, default=8377)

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

    if args.cmd in ("mcp-servers", "mcp-call"):
        from pathlib import Path
        from omnipilot.mcp import MCPClient
        from omnipilot.mcp.config import load_mcp_servers
        cfg = Path(args.config) if args.config else None
        client = MCPClient(load_mcp_servers(cfg))
        if args.cmd == "mcp-servers":
            if not client.servers:
                print("No MCP servers configured (config/mcp.json absent or empty).")
                return 0
            rc = 0
            for name in client.available_servers():
                ok, tools, err = client.discover(name)
                print(f"== {name} ==")
                if not ok:
                    print(f"   UNAVAILABLE: {err}")
                    rc = 1
                    continue
                if not tools:
                    print("   (no tools)")
                for t in tools:
                    print(f"   {t.name}: {t.description}")
                    for k, v in (t.input_schema.get("properties") or {}).items():
                        print(f"      - {k}: {v.get('description') or v.get('type', '?')}")
            return rc
        args_dict = json.loads(args.args or "{}")
        call = client.call(args.server, args.tool, args_dict,
                           timeout=args.timeout or None)
        print(f"{'OK' if call.ok else 'ERROR'}: {call.detail}")
        if call.result is not None:
            print(json.dumps(call.result, indent=2, default=str)[:4000])
        return 0 if call.ok else 1

    if args.cmd == "run":
        if not llm.check_health():
            print("ERROR: Ollama is not running. Start it with: ollama serve",
                  file=sys.stderr)
            return 1
        from omnipilot.execution import RunOptions, run_task
        from omnipilot.hitl import make_gate
        from omnipilot.safety import SafetyPolicy
        options = RunOptions(live=args.live, headed=args.headed,
                             verify=not args.no_verify,
                             max_retries=args.retries,
                             max_corrections=args.corrections,
                             max_steps=args.max_steps)
        gate = make_gate(args)
        print("\n=== OmniPilot autonomous run ===")
        print(f"desktop mode : {'LIVE' if args.live else 'dry-run (pass --live to drive input)'}")
        print(f"browser mode : {'headed' if args.headed else 'headless'}")
        print(f"safety       : {SafetyPolicy(live=args.live).describe()}")
        print(f"approval gate: {type(gate).__name__}")
        if type(gate).__name__ == "AutoGate" and not getattr(gate, "approve", False):
            print("               (sensitive actions will be declined — "
                  "pass --hitl or --auto-approve)")
        try:
            report = run_task(args.instruction, options, gate, llm=llm)
        except LLMError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        task = report.task
        if task.get("steps"):
            print("\n=== plan ===")
            for s in task["steps"]:
                print(f"  [{s['status']:7}] #{s['index']} ({s['surface']:7}) "
                      f"{s['description']}")
        for a in report.approvals:
            print(f"  approval: step #{a['step']} → {a['decision']} "
                  f"({a.get('note', '')})")
        for d in report.denied:
            print(f"  denied  : step #{d['step']} — {d['reason']}")
        if report.succeeded:
            print(f"\nTask {report.task_id}: SUCCEEDED — {report.summary}")
            return 0
        print(f"\nTask {report.task_id}: {report.status.upper()} — {report.summary}")
        return 1

    if args.cmd == "ui":
        import uvicorn
        from omnipilot.ui.api import app as api_app
        base = f"http://{args.host}:{args.port}"
        print(f"OmniPilot control plane → {base}  (API docs at {base}/docs)")
        print("UI → ./.venv/Scripts/streamlit run omnipilot/ui/app.py")
        api_app.state.title = "OmniPilot Control Plane"
        uvicorn.run(api_app, host=args.host, port=args.port)
        return 0

    if args.cmd == "browse":
        from omnipilot.tools.browser import BrowserController
        with BrowserController(headless=not args.headed) as b:
            title = b.goto(args.url)
            print(f"URL   : {args.url}")
            print(f"Title : {title}")
            if args.find:
                hit = b.find(args.find)
                print(f"find    : {'OK' if hit.found else 'NOT FOUND'} {args.find}")
                if hit.box:
                    print(f"box     : {hit.box}")
                if hit.text:
                    print(f"text    : {hit.text[:120]}")
            if args.find_role:
                hit = b.find_by_role(args.find_role, name=args.find_name or None)
                print(f"role    : {'OK' if hit.found else 'NOT FOUND'} {args.find_role}"
                      + (f" '{args.find_name}'" if args.find_name else ""))
                if hit.box:
                    print(f"center  : {hit.center}")
            if args.text:
                print("\n--- page text (first 4000 chars) ---")
                print(b.page_text_snippet())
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
