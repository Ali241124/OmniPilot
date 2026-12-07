# OmniPilot AI

Autonomous computer-use & workflow-automation agent — local-first, multi-agent.
Understands a natural-language instruction, observes the screen, plans,
executes, and verifies.

## Quick start

```powershell
# 1. Ollama running with the models (ultra-light, CPU-friendly defaults)
ollama serve
ollama pull qwen2.5:1.5b      # text / planner (~1 GB total, ~2.6 GB RAM at 3B context)
ollama pull moondream         # vision, screenshots (~1.7 GB, ~2.5 GB RAM)
#   Heavier / more accurate: qwen2.5:7b + qwen2.5vl:7b (~4.7 + 6 GB),
#   or middle: llama3.2:3b (planner) + qwen2.5vl:3b (vision).
#   Override in config/llm.json ("text_model"/"vision_model").

# 2. Set up the project
python -m venv .venv
./.venv/Scripts/activate
pip install -r requirements.txt

# 3. Use the CLI
python -m omnipilot health
python -m omnipilot plan "Open Chrome, visit example.com, note the title"
python -m omnipilot run "Visit https://example.com and extract the main heading"
python -m omnipilot status <task_id>
python -m omnipilot browse https://example.com --find "h1" --text
python -m omnipilot shot demo
python -m omnipilot describe screenshots/<png> "what app is open"
python -m omnipilot type "Hello"          # dry-run, no real input

# Phase 7: MCP tools
python -m omnipilot mcp-servers                        # configured servers + tools
python -m omnipilot mcp-call omnipilot-demo echo '{"message":"hi"}'

# Phase 8: control plane + approvals UI
python -m omnipilot ui                     # terminal 1 — FastAPI on :8377
./.venv/Scripts/streamlit run omnipilot/ui/app.py   # terminal 2 — approvals UI

# Phase 9: always-on agent, console, document search
python -m omnipilot daemon                 # background agent + console, opens the browser
python -m omnipilot install-autostart      # start with Windows, greet you, ask for a task
python -m omnipilot install-autostart --voice-live   # ...and let tasks control keyboard/mouse
python -m omnipilot autostart-status       # is it installed?
python -m omnipilot uninstall-autostart
python -m omnipilot find "Q3 invoice"      # search documents by name OR content
python -m omnipilot find "budget" --content  # print the first hit's extracted text
python -m omnipilot find contract --root "C:/Users/me/Documents" --name
```

### Always-on agent

`install-autostart` writes a tiny launcher into your per-user Windows
Startup folder (no admin rights, no service, no registry). At login it
runs `pythonw -m omnipilot daemon --voice` with no console window: the
daemon serves the control plane on `http://127.0.0.1:8377`, opens the
built-in console, brings Ollama up in the background (so the page is not
held while the model host boots), says out loud
*“OmniPilot online. Which task would you like me to work on?”*, and then
listens for the answer (no wake word needed for that first reply). The console is a
single page served by the API — type a task, watch the steps, approve
sensitive actions, and search your documents there. `daemon` is safe to
run again: a second launch just re-opens the console.

### Voice commands (JARVIS mode)

The assistant can listen, answer, and control the computer by voice —
offline, with Windows' built-in speech engine (no API keys, no extra
Python packages):

```powershell
python -m omnipilot voice --check     # voices + recognizer available?
python -m omnipilot voice             # talk here (wake word: "jarvis")
python -m omnipilot voice --no-wake   # no wake word needed
python -m omnipilot daemon --voice    # background agent + microphone
python -m omnipilot install-autostart          # greet + listen from login
python -m omnipilot install-autostart --voice-live  # + real keyboard/mouse
```

Say **“Jarvis …”** then the command. Instant commands are handled
without the LLM (fast and reliable):

| Spoken command | What happens |
|---|---|
| “Open Chrome” / “Launch Notepad” / “Start Calculator” | launches any indexed Start Menu app |
| “Open example.com” | opens the website |
| “Open my Downloads folder” | opens the folder in Explorer |
| “Search my documents for the Q3 invoice” | local document search |
| “What time is it?” / “What's the date?” | spoken answer |
| “Take a screenshot” | saves a PNG |
| anything else (“write a summary of …”, “book a table on …”) | handed to the autonomous agent; its result is read back |

The browser console has the same microphone (Web Speech API) with a
wake-word box, plus spoken replies — that path works even where Windows
SAPI dictation isn't available. Apps can also be managed directly:

```powershell
python -m omnipilot apps list            # everything indexed from the Start Menu
python -m omnipilot apps find chrome
python -m omnipilot apps open notepad    # --dry-run to resolve without opening
```

Voice input uses the offline Windows recognizer; the console microphone
uses your browser's speech service. Desktop typing/clicking stays
dry-run unless you pass `--live` / `--voice-live`, and destructive
commands remain blocked by the safety policy.

### Documents

The agent can search the files a person actually has: it walks
Documents / Desktop / Downloads / OneDrive (and the project), matches file
names and text inside documents, and extracts readable text from `.txt`,
`.md`, `.csv`, `.json`, `.docx`, `.pptx`, `.xlsx`, and — when `pypdf` is
installed — `.pdf`. Reads are confined to your home folder and the
project; searches skip system and cache folders. Ask in plain language:

```
python -m omnipilot run "Search my Documents for the Q3 invoice and summarise it"
```

`run` = full pipeline: **Plan → execute step-by-step (LangGraph) → verify
each step → self-correct → verify final goal**. Browser steps run in
headless Chromium; desktop steps are dry-run unless you pass `--live`.
Verification is on by default; add `--no-verify` for pure Phase-5
execution, or `--corrections N` to allow up to N final goal-correction
passes. Steps the planner tags `mcp` run tools from any MCP server in
`config/mcp.json` (a bundled `omnipilot-demo` server is included).

## Architecture

```
        instruction (natural language)
                    │
                ┌───▼───┐
                │ Planner│  agents/planner.py
                └───┬───┘   → TaskStep[] tagged by surface
                    │
        ┌───────────┼───────────────┐
        │           │               │
   browser      desktop          file/excel     mcp
   (Phase 4)    (Phases 3/5)     (later)        (Phase 7)
        │           │               │              │
   Playwright  PyAutoGUI         openpyxl     MCP stdio
   DOM grounding  vision grounding                   servers
                    │
                ┌───▼───┐
                │ Verify│  Phase 6
                └───────┘
```

- **Planner** (`omnipilot/agents/planner.py`) — breaks the goal into
  atomic, ordered steps, each tagged with the tool *surface* that
  performs it. Pure data, nothing executed.
- **Vision** (`omnipilot/agents/vision.py`) — `describe()` and
  `locate()` against a screenshot via the local vision model.
- **Desktop** (`omnipilot/tools/desktop.py`) — PyAutoGUI wrapper with a
  `dry_run` mode; every action is logged for later verification.
- **Browser** (`omnipilot/tools/browser.py`) — Playwright chromium wrapper.
  DOM-based grounding: locate elements by CSS selector or accessibility
  role, get their real viewport boxes, click/type without raw coordinates.
  Headless by default; `--headed` shows the window.
- **Executor** (`omnipilot/agents/executor.py`) — `SurfaceDispatcher`:
  compiles each step into one JSON action via the local LLM and applies
  it to the browser / desktop (dry-run or `--live`) / file surface.
- **Graph** (`omnipilot/agents/graph.py`) — the LangGraph state machine
  that walks a planned Task step by step, verifies each step, and
  self-corrects when the goal isn't met. `omnipilot run` drives this.
- **Verifier** (`omnipilot/agents/verifier.py`) — a skeptical LLM judge:
  checks each step against fresh evidence (live page state, a new screen
  description, file contents, the last MCP call), and checks the final
  goal. Rejections
  plant a `fix_hint` that the next executor attempt uses; a failed goal
  check triggers LLM-planned corrective steps (budgeted).
- **MCP** (`omnipilot/mcp/`) — Phase 7. `MCPClient` talks to stdio MCP
  servers from `config/mcp.json` (a short-lived subprocess per
  discover/call, so a broken server never crashes a task). The executor
  gained a fourth surface: `mcp` — the LLM picks server/tool/arguments
  from the discovered catalog. `omnipilot.mcp.servers.demo` is a bundled
  stdio server (echo, current_time, screenshot, read_file) that proves
  the whole round-trip.
- **Safety & HITL** (`omnipilot/safety.py`, `omnipilot/hitl.py`,
  `omnipilot/execution.py`) — Phase 8. A pure rule book (`SafetyPolicy`
  → ALLOW / ASK / DENY) is interposed before every surface dispatch;
  ASKs go to a gate (console, auto, or UI-backed `UIServerGate`).
  `run_task()` is the shared orchestrator: plan → gate → execute →
  verify, with a per-run kill switch and a hard step budget.
- **UI** (`omnipilot/ui/`) — a FastAPI control plane (`api.py` +
  `TaskRegistry` in `registry.py`) where tasks run on worker threads
  and pause for approvals; a Streamlit front end (`app.py`) polls it
  and renders the approvals queue and task audit trail.
- **Voice** (`omnipilot/voice.py`, `voice_*.ps1`) — offline speech in/out
  (Windows SAPI), wake word, and fast routing of spoken commands;
  unrecognised phrases go to the full agent.
- **Apps** (`omnipilot/tools/apps.py`) — indexes the Start Menu and opens
  applications, URLs and folders by name.
- **Documents** (`omnipilot/tools/documents.py`) — local document search
  (file name + content) and text extraction for text, Office and PDF
  files, confined to the home folder and the project.
- **Daemon & autostart** (`omnipilot/daemon.py`, `omnipilot/autostart.py`)
  — the always-on control plane that serves the console page at `/`,
  warms Ollama in the background, and the per-user login launcher that
  starts it.
- **Console** (`omnipilot/ui/console.html`) — the dependency-free page the
  daemon opens: run tasks, watch steps, approve/decline, search documents.
- **Screenshots** (`omnipilot/tools/screenshots.py`) — capture the
  primary screen to timestamped PNGs.
- **State** (`omnipilot/state/task_state.py`) — `Task` / `TaskStep`
  models, persisted to `omnipilot/state/<task_id>.json`.
- **LLM** (`omnipilot/llm/__init__.py`) — local Ollama client
  (OpenAI-compatible API); `chat()` for text, `chat_with_image()` for
  vision. No API keys, 100% free.

## Phases

| Phase | Status |
|---|---|
| 0 — scaffolding, Ollama client | ✅ |
| 1 — NLU + Planner + task state | ✅ |
| 2 — screenshot capture + Vision agent | ✅ |
| 3 — mouse/keyboard automation (dry-run) | ✅ |
| 4 — browser automation (Playwright, DOM grounding) | ✅ |
| 5 — multi-step autonomous workflow (LangGraph loop) | ✅ |
| 6 — verification & self-correction | ✅ |
| 7 — MCP tool integration | ✅ |
| 8 — human-in-the-loop, safety, FastAPI + Streamlit UI | ✅ |
| 9 — document search, always-on daemon, login autostart | ✅ |
| 10 — voice assistant: wake word, app launching, spoken replies | ✅ |

## Grounding strategy (decided)

- **Browser:** Playwright's DOM / accessibility tree gives reliable
  coordinates — use it. Vision is a fallback.
- **Desktop apps:** no DOM, so a vision model locates elements —
  default `moondream` (light, ~2.5 GB RAM; weaker on fine details);
  bump to `qwen2.5vl:3b` (better grounding) or `qwen2.5vl:7b`
  (highest precision) in `config/llm.json` on machines with more RAM.
  OCR (Tesseract) is the planned high-precision fallback.

## Safety

- Desktop input is **dry-run by default** (`omnipilot type`/`click`).
  Pass `--live` to actually drive the mouse/keyboard.
- `pyautogui.FAILSAFE` is on: slam the mouse to the top-left corner to
  abort any live automation.
- **Safety policy** (`omnipilot/safety.py`) — every step is checked
  before execution: destructive wording is denied outright, live desktop
  input and sensitive wording (sending mail, submitting forms) require
  approval. Approvals are remembered per step so a retry never asks
  twice.
- **Approval gates** (`omnipilot/hitl.py`) — a safety ASK is answered by
  a `Gate`:
  - `python -m omnipilot run "..."` with **no flag** declines every ASK
    (the safe default for unattended runs).
  - `--hitl` asks on the console (`y`/`n`); non-interactive input
    declines.
  - `--auto-approve` approves all ASKs (CI).
  - `--max-steps N` caps the action budget per task.
- **Control plane** (`omnipilot/ui/`) — `omnipilot ui` starts a FastAPI
  app; tasks run on worker threads and block on a UI-backed gate while a
  sensitive step waits. The Streamlit page polls the same API, shows the
  pending approvals, and offers Approve / Decline / Stop buttons.

## Testing

```
./.venv/Scripts/python -m pytest tests/ -q
```
