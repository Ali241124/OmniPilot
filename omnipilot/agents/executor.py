"""Surface dispatcher — executes one TaskStep on its tool surface (Phase 5).

The autonomous loop (agents/graph.py) hands a pending step to
`SurfaceDispatcher.dispatch()`. The dispatcher asks the local LLM to
compile the step into a single structured JSON action for that surface,
then applies it to the matching tool:

- browser  → Playwright DOM actions (goto / click / type / extract / done)
- desktop  → PyAutoGUI input (type / press / hotkey / scroll / click).
             Clicks are grounded via the vision model's coarse region.
             Dry-run unless `live=True` (safety-first, see tools/desktop).
- file     → sandboxed read/write under the project root
- mcp      → a tool call on a configured MCP server (Phase 7); the LLM
             picks the server/tool/arguments from the discovered catalog

- **evidence** — `evidence_for(step, task)` collects fresh, cheap evidence
  (live page state, a new screen description, file contents, the last MCP
  call) that the Phase 6 Verifier judges instead of trusting the
  executor's claim.

`excel` and `unknown` surfaces are not implemented yet and fail the step
gracefully so the loop stops instead of guessing.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from omnipilot.llm import OllamaClient
from omnipilot.llm.json_utils import extract_json
from omnipilot.state.task_state import Task, TaskStep

# ---------------------------------------------------------------- actions

@dataclass
class StepReport:
    """Outcome of executing one step on its surface."""
    ok: bool
    detail: str
    result: Optional[dict] = None


_BROWSER_SCHEMA = """\
You drive a headless Chromium browser via JSON actions.
CURRENT PAGE
  URL:   {url}
  TITLE: {title}
  TEXT:  {text}

STEP TO COMPLETE (from the plan): {step}
{fix}

Reply with EXACTLY one JSON object and nothing else:
  {{"op": "goto", "url": "https://..."}}
  {{"op": "click", "selector": "css selector"}}
  {{"op": "click_role", "role": "button", "name": "optional accessible name"}}
  {{"op": "type", "selector": "css selector", "text": "..."}}
  {{"op": "extract", "info": "plain-words question, e.g. 'the page main heading'"}}
  {{"op": "done", "summary": "why this step is already complete"}}
Pick the single action that makes the most progress on the step.
For `extract`, "info" is a natural-language question, NOT a CSS selector.
"""

_DESKTOP_SCHEMA = """\
You drive the physical desktop (mouse/keyboard) via JSON actions.
STEP TO COMPLETE: {step}
Context so far: {context}
{fix}

Reply with EXACTLY one JSON object and nothing else:
  {{"op": "type", "text": "..."}}
  {{"op": "press", "key": "enter"}}
  {{"op": "hotkey", "keys": ["ctrl", "c"]}}
  {{"op": "scroll", "amount": -3}}
  {{"op": "click", "target": "short description of what to click"}}
  {{"op": "done", "summary": "..."}}
"""

_FILE_SCHEMA = """\
You perform file operations relative to the project root via JSON actions.
STEP TO COMPLETE: {step}
Context so far: {context}
{fix}

Reply with EXACTLY one JSON object and nothing else:
  {{"op": "write_file", "path": "output/notes.txt", "content": "..."}}
  {{"op": "read_file", "path": "output/notes.txt"}}
  {{"op": "done", "summary": "..."}}
"""

_MCP_SCHEMA = """\
You call tools on configured MCP (Model Context Protocol) servers.
AVAILABLE MCP TOOLS:
{tools}

STEP TO COMPLETE: {step}
Context so far: {context}
{fix}

Reply with EXACTLY one JSON object and nothing else:
  {{"op": "call", "server": "server name", "tool": "tool name", "arguments": {{...}}}}
  {{"op": "done", "summary": "..."}}
Pick the single tool call that makes the most progress on the step;
"arguments" must match that tool's input schema.
"""


class SurfaceDispatcher:
    def __init__(self, llm: OllamaClient, live: bool = False,
                 headless: bool = True, mcp_client=None):
        self.llm = llm
        self.live = live
        self.headless = headless
        self._browser = None
        self._desktop = None
        self._mcp = mcp_client
        self._mcp_tools: dict[str, list] = {}

    # ---- lazy tool handles (one browser for the whole run) -------------
    def _get_browser(self):
        if self._browser is None:
            from omnipilot.tools.browser import BrowserController
            self._browser = BrowserController(headless=self.headless)
        return self._browser

    def _get_desktop(self):
        if self._desktop is None:
            from omnipilot.tools.desktop import DesktopController
            self._desktop = DesktopController(dry_run=not self.live)
        return self._desktop

    def close(self):
        if self._browser is not None:
            try:
                self._browser.close()
            finally:
                self._browser = None

    # ---- public ---------------------------------------------------------
    def dispatch(self, step: TaskStep, task: Task) -> StepReport:
        handler = {
            "browser": self._run_browser,
            "desktop": self._run_desktop,
            "file": self._run_file,
            "mcp": self._run_mcp,
        }.get(step.surface)
        if handler is None:
            return StepReport(False,
                              f"surface {step.surface!r} is not implemented yet "
                              "(browser/desktop/file/mcp are; excel comes later)")
        return handler(step, task)

    def _fix_hint(self, step: TaskStep, task: Task) -> str:
        """A Phase-6 correction to feed back into the next attempt."""
        return str(task.context.get(f"step{step.index}_fix", "")).strip()

    # ---- evidence for the Phase 6 Verifier ------------------------------
    def evidence_for(self, step: TaskStep, task: Task) -> dict:
        """Fresh, cheap evidence about the current state of a step's surface.

        The Verifier judges this, not the executor's self-report.
        """
        ev: dict = {"surface": step.surface, "step": step.index}
        if step.surface == "browser":
            b = self._browser
            if b is not None:
                ev.update(url=b.url, title=b.title,
                          body=b.page_text_snippet(1_500))
            else:
                ev["note"] = "browser was not opened during this run"
        elif step.surface == "desktop":
            try:
                from omnipilot.agents.vision import VisionAgent
                from omnipilot.tools.screenshots import capture
                shot = capture(label=f"verify_{step.index}")
                obs = VisionAgent(self.llm).describe(shot)
                ev.update(screenshot=str(shot), description=obs.description,
                          elements=obs.elements[:10])
            except Exception as exc:  # verification must never crash a run
                ev["note"] = f"screen evidence unavailable: {exc}"
        elif step.surface == "file":
            ev.update(
                last_write=str((task.context.get("last_write") or {}).get("path", "")),
                extracts=task.context.get("extracts", [])[-5:],
            )
        elif step.surface == "mcp":
            ev.update(last_mcp=task.context.get("last_mcp"))
        ev["claimed"] = step.error or (step.result or {}).get("summary") or \
            step.result
        return ev

    # ---- browser --------------------------------------------------------
    def _compile(self, llm, prompt: str) -> Optional[dict]:
        raw = llm.chat([{"role": "user", "content": prompt}],
                       temperature=0.0)
        return extract_json(raw)

    def _run_browser(self, step: TaskStep, task: Task) -> StepReport:
        b = self._get_browser()
        url, title = b.url, b.title
        text = b.page_text_snippet(1_500) if b.url else "(no page loaded yet)"
        fix = self._fix_hint(step, task)
        action = self._compile(self.llm, _BROWSER_SCHEMA.format(
            url=url, title=title, text=text, step=step.description,
            fix=f"PREVIOUS ATTEMPT FAILED — correction to apply: {fix}" if fix else ""))
        if action is None:
            return StepReport(False, "browser: LLM returned no JSON action")
        op = action.get("op")

        if op == "goto":
            try:
                t = b.goto(action["url"])
                return StepReport(True, f"navigated to {action['url']}",
                                  {"title": t, "url": b.url})
            except Exception as exc:
                return StepReport(False, f"goto failed: {exc}")

        if op == "click":
            hit = b.find(action.get("selector", ""))
            if not hit.found:
                return StepReport(False, f"selector not found: {action.get('selector')}")
            ok = b.click_element(hit)
            return StepReport(ok, f"click {hit.selector} center={hit.center}",
                              {"selector": hit.selector})

        if op == "click_role":
            hit = b.find_by_role(action.get("role", ""),
                                  name=action.get("name") or None)
            if not hit.found:
                return StepReport(False,
                                  f"role not found: {action.get('role')} {action.get('name')}")
            ok = b.click_element(hit)
            return StepReport(ok, f"click role {hit.selector} center={hit.center}")

        if op == "type":
            ok = b.type(action.get("selector", ""), action.get("text", ""))
            return StepReport(ok, f"type into {action.get('selector')}")

        if op == "extract":
            query = str(action.get("info") or action.get("query") or "the page contents")
            body = b.page_text_snippet(6_000)
            answer = self.llm.chat([
                {"role": "user",
                 "content": (
                     f"Current page title: {b.title}\n"
                     f"The following is the visible body text of the current web page:\n"
                     f'<page_text>\n{body}\n</page_text>\n\n'
                     f"Task: {query}\n\n"
                     "Reply with ONLY the exact text from the page title or body that "
                     "answers it — no explanations, no labels, no CSS selectors. "
                     "If neither contains the answer, reply exactly: not found."
                 )}
            ], temperature=0.0)
            extracts = task.context.setdefault("extracts", [])
            extracts.append({"step": step.index,
                             "query": query,
                             "value": answer.strip()[:2_000]})
            return StepReport(True, f"extracted: {query}",
                              {"query": query, "value": answer.strip()})

        if op == "done":
            return StepReport(True, str(action.get("summary", "done")))

        return StepReport(False, f"unknown browser op {op!r}")

    # ---- desktop --------------------------------------------------------
    def _run_desktop(self, step: TaskStep, task: Task) -> StepReport:
        d = self._get_desktop()
        context = json.dumps(task.context, default=str)[:500]
        fix = self._fix_hint(step, task)
        action = self._compile(self.llm, _DESKTOP_SCHEMA.format(
            step=step.description, context=context,
            fix=f"PREVIOUS ATTEMPT FAILED — correction to apply: {fix}" if fix else ""))
        if action is None:
            return StepReport(False, "desktop: LLM returned no JSON action")
        op = action.get("op")

        if op == "type":
            ok = d.type_text(action.get("text", ""))
            return StepReport(ok, f"typed {len(action.get('text', ''))} chars "
                                  f"({'dry-run' if not self.live else 'live'})")
        if op == "press":
            ok = d.press(action.get("key", ""))
            return StepReport(ok, f"pressed {action.get('key')}")
        if op == "hotkey":
            keys = action.get("keys", [])
            ok = d.hotkey(*keys)
            return StepReport(ok, f"hotkey {keys}")
        if op == "scroll":
            ok = d.scroll(int(action.get("amount", 0)))
            return StepReport(ok, f"scrolled {action.get('amount')}")
        if op == "click":
            return self._vision_click(d, step, task, action.get("target", ""))
        if op == "done":
            return StepReport(True, str(action.get("summary", "done")))
        return StepReport(False, f"unknown desktop op {op!r}")

    def _vision_click(self, d, step: TaskStep, task: Task, target: str) -> StepReport:
        """Ground a click via the vision model's coarse region (best effort;
        Phase 6 upgrades this to precise grounding + verification)."""
        from omnipilot.agents.vision import VisionAgent
        from omnipilot.tools.screenshots import capture
        shot = capture(label=f"click_{step.index}")
        loc = VisionAgent(self.llm).locate(shot, target)
        w, h = self._screen_size()
        region_pts = {
            "top": (w // 2, int(h * 0.15)), "bottom": (w // 2, int(h * 0.85)),
            "left": (int(w * 0.15), h // 2), "right": (int(w * 0.85), h // 2),
            "center": (w // 2, h // 2), "unknown": (w // 2, h // 2),
        }
        x, y = region_pts.get(loc.region, region_pts["unknown"])
        if not loc.found:
            return StepReport(False, f"vision could not find {target!r} "
                                     f"({loc.details})")
        ok = d.click(x, y)
        return StepReport(ok, f"vision click {target!r} at ({x},{y}) "
                              f"[{loc.region}] ({'dry-run' if not self.live else 'live'})",
                          {"target": target, "region": loc.region, "point": [x, y]})

    @staticmethod
    def _screen_size() -> tuple[int, int]:
        try:
            import pyautogui
            w, h = pyautogui.size()
            return int(w), int(h)
        except Exception:
            return 1920, 1080

    # ---- file -----------------------------------------------------------
    def _run_file(self, step: TaskStep, task: Task) -> StepReport:
        context = json.dumps(task.context, default=str)[:500]
        fix = self._fix_hint(step, task)
        action = self._compile(self.llm, _FILE_SCHEMA.format(
            step=step.description, context=context,
            fix=f"PREVIOUS ATTEMPT FAILED — correction to apply: {fix}" if fix else ""))
        if action is None:
            return StepReport(False, "file: LLM returned no JSON action")
        op = action.get("op")

        if op == "write_file":
            try:
                p = self._safe_path(action.get("path", ""))
            except ValueError as exc:
                return StepReport(False, str(exc))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(action.get("content", ""), encoding="utf-8")
            task.context["last_write"] = {"path": str(p),
                                          "chars": len(action.get("content", ""))}
            return StepReport(True, f"wrote {p}", {"path": str(p)})
        if op == "read_file":
            try:
                p = self._safe_path(action.get("path", ""))
            except ValueError as exc:
                return StepReport(False, str(exc))
            if not p.exists():
                return StepReport(False, f"file not found: {p}")
            return StepReport(True, f"read {p}", {"path": str(p),
                                                   "content": p.read_text(encoding="utf-8")[:4000]})
        if op == "done":
            return StepReport(True, str(action.get("summary", "done")))
        return StepReport(False, f"unknown file op {op!r}")

    @staticmethod
    def _safe_path(rel: str) -> Path:
        """File ops are sandboxed to the project root (cwd)."""
        root = Path.cwd().resolve()
        p = (root / rel).resolve()
        if p != root and root not in p.parents:
            raise ValueError(f"path {rel!r} escapes the project sandbox")
        return p

    # ---- mcp ------------------------------------------------------------
    def _mcp_client(self):
        if self._mcp is None:
            from omnipilot.mcp import MCPClient
            self._mcp = MCPClient()
        return self._mcp

    def _mcp_catalog(self) -> list:
        """Discover tools once per run (lazy); [] when no server answers."""
        mcp = self._mcp_client()
        if not self._mcp_tools:
            for name in mcp.available_servers():
                ok, tools, err = mcp.discover(name)
                self._mcp_tools[name] = tools
        return [f"{s}/{t.name}: {t.description}"
                for s, tools in self._mcp_tools.items() for t in tools]

    def _run_mcp(self, step: TaskStep, task: Task) -> StepReport:
        mcp = self._mcp_client()
        catalog = self._mcp_catalog()
        context = json.dumps(task.context, default=str)[:500]
        fix = self._fix_hint(step, task)
        action = self._compile(self.llm, _MCP_SCHEMA.format(
            tools="\n".join(catalog) if catalog
            else "(none discovered — servers in config/mcp.json are not responding)",
            step=step.description, context=context,
            fix=f"PREVIOUS ATTEMPT FAILED — correction to apply: {fix}" if fix else ""))
        if action is None:
            return StepReport(False, "mcp: LLM returned no JSON action")
        op = action.get("op")

        if op == "call":
            server = str(action.get("server", "")).strip()
            tool = str(action.get("tool", "")).strip()
            call = mcp.call(server, tool, action.get("arguments") or {})
            task.context["last_mcp"] = {"server": server, "tool": tool,
                                        "ok": call.ok, "detail": call.detail,
                                        "result": call.result}
            return StepReport(call.ok, f"mcp {server}/{tool}: {call.detail}",
                              {"server": server, "tool": tool,
                               "result": call.result})
        if op == "done":
            return StepReport(True, str(action.get("summary", "done")))
        return StepReport(False, f"unknown mcp op {op!r}")
