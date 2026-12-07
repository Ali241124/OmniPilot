"""Background agent: control plane + browser console, started at login.

`python -m omnipilot daemon`:

1. makes sure Ollama is running (starts it detached if it is installed),
2. serves the FastAPI control plane on 127.0.0.1:8377,
3. opens the built-in console page in the default browser.

The console is a dependency-free page served by the API itself, so there
is no second process to babysit. If the port is already serving
OmniPilot, a second launch just re-opens the console (single instance).
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Optional

import requests

from omnipilot.state.task_state import STATE_DIR

LOG_PATH = STATE_DIR / "daemon.log"

DETACHED_PROCESS = 0x00000008
CREATE_NO_WINDOW = 0x08000000


def _log_setup() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8")],
        force=True,
    )


def ollama_up(base_url: str = "http://127.0.0.1:11434") -> bool:
    try:
        return requests.get(f"{base_url}/api/tags", timeout=2).status_code == 200
    except requests.RequestException:
        return False


def find_ollama() -> Optional[str]:
    found = shutil.which("ollama")
    if found:
        return found
    if os.name == "nt":
        candidate = (Path(os.environ.get("LOCALAPPDATA", "")) /
                     "Programs" / "Ollama" / "ollama.exe")
        if candidate.exists():
            return str(candidate)
    return None


def _listening_pid(port: int = 11434) -> Optional[int]:
    """PID owning the LISTENING socket on `port` (Windows only)."""
    if os.name != "nt":
        return None
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "tcp"],
                             capture_output=True, text=True, timeout=10,
                             creationflags=CREATE_NO_WINDOW)
        suffix = f":{port}"
        for line in out.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[3].upper() == "LISTENING" \
                    and parts[1].endswith(suffix):
                try:
                    return int(parts[4])
                except ValueError:
                    continue
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _process_name(pid: int) -> str:
    """Lower-case image name for `pid`, or '' when it cannot be read."""
    if os.name != "nt":
        return ""
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}",
                              "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=10,
                             creationflags=CREATE_NO_WINDOW)
        line = (out.stdout or "").strip().splitlines()
        if line:
            return line[0].split(",")[0].strip('"').lower()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def _kill_pid(pid: int) -> bool:
    try:
        out = subprocess.run(["taskkill", "/F", "/PID", str(pid)],
                             capture_output=True, text=True, timeout=10,
                             creationflags=CREATE_NO_WINDOW)
        return out.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _wait_port_closed(port: int = 11434, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _listening_pid(port) is None:
            return True
        time.sleep(0.3)
    return False


# One repair at a time: the console poll, the warmup thread and the
# watchdog can all ask at once. Ollama binds 11434 a few seconds before
# /api/tags answers, so a second check used to kill the server the first
# one had just started, and every retry repeated the loop.
_ensure_lock = threading.Lock()
_last_start_at = 0.0
START_GRACE = 45.0


def _clear_hung_ollama(wait_seconds: float = 10.0) -> Optional[str]:
    """Kill an Ollama server that listens but never answers.

    A crashed or wedged `ollama serve` keeps port 11434 bound, so simply
    launching a second one exits with "address already in use" and the
    agent stays without a model host forever. Owned by Ollama or not,
    leaving that PID alone means every retry fails.

    Returns None when the port is free, otherwise a short reason why it
    could not be cleared.
    """
    pid = _listening_pid(11434)
    if pid is None:
        return None
    if time.monotonic() - _last_start_at < START_GRACE:
        return "ollama is still starting"
    name = _process_name(pid)
    if "ollama" not in name:
        return f"port 11434 is used by {name or f'PID {pid}'}"
    logging.warning("ollama: PID %s is listening but not answering — restarting",
                    pid)
    if not _kill_pid(pid):
        return f"could not stop the hung ollama server (PID {pid})"
    if not _wait_port_closed(11434, wait_seconds):
        return "the hung ollama server still holds port 11434"
    return None


def ensure_ollama(wait_seconds: float = 25.0) -> str:
    """Return 'running', 'started', or a short failure reason.

    Handles the three states a login can land in: Ollama already serving,
    Ollama not started yet, and Ollama running but hung on its port (the
    case that used to leave the console saying "not running" forever).
    """
    if not _ensure_lock.acquire(blocking=False):
        return "already starting"
    try:
        return _ensure_ollama_locked(wait_seconds)
    finally:
        _ensure_lock.release()


def _ensure_ollama_locked(wait_seconds: float) -> str:
    global _last_start_at
    if ollama_up():
        return "running"
    stuck = _clear_hung_ollama()
    if stuck:
        return stuck
    exe = find_ollama()
    if not exe:
        return "not installed (install it from https://ollama.com/download)"
    flags = 0
    if os.name == "nt":
        flags = DETACHED_PROCESS | CREATE_NO_WINDOW
    try:
        subprocess.Popen([exe, "serve"], cwd=str(Path.home()),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         stdin=subprocess.DEVNULL, creationflags=flags)
    except OSError as exc:
        return f"could not start ollama: {exc}"
    _last_start_at = time.monotonic()
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if ollama_up():
            return "started"
        time.sleep(0.5)
    return "startup timed out"


_repair_lock = threading.Lock()
_last_repair = 0.0


def request_ollama_repair(min_interval: float = 10.0) -> bool:
    """Start one background repair if Ollama has been down a while.

    The console polls /status every 15 s; this keeps a wedged server from
    becoming permanent without spawning a repair thread per poll.
    """
    global _last_repair
    with _repair_lock:
        now = time.monotonic()
        if now - _last_repair < min_interval:
            return False
        _last_repair = now
    ensure_ollama_async()
    return True


def start_ollama_watchdog(interval: float = 30.0, failures: int = 3,
                          stop: Optional[threading.Event] = None) -> threading.Thread:
    """Keep Ollama alive for as long as the daemon runs.

    Three consecutive misses (about 90 s by default) mean it is really
    gone rather than busy loading a model, so it gets restarted.
    """
    def watch() -> None:
        misses = 0
        while stop is None or not stop.is_set():
            if stop is not None:
                stop.wait(interval)
            else:
                time.sleep(interval)
            if stop is not None and stop.is_set():
                return
            if ollama_up():
                misses = 0
                continue
            misses += 1
            if misses >= failures:
                misses = 0
                try:
                    logging.info("ollama watchdog: %s", ensure_ollama())
                except Exception:  # never let the watchdog die
                    logging.exception("ollama watchdog failed")

    thread = threading.Thread(target=watch, daemon=True,
                              name="omnipilot-ollama-watchdog")
    thread.start()
    return thread


def ensure_ollama_async() -> threading.Thread:
    """Bring Ollama up on a worker thread; never hold the console for it.

    At login Ollama and this daemon start together, so the probe below
    usually misses it and the old synchronous wait cost up to 25 s before
    the control plane bound its port. Now the server, the console and the
    voice greeting come up first and Ollama joins a moment later.
    """
    def worker() -> None:
        try:
            logging.info("ollama: %s", ensure_ollama())
        except Exception as exc:  # a missing model host must not kill us
            logging.exception("ollama warmup failed: %s", exc)

    thread = threading.Thread(target=worker, daemon=True,
                              name="omnipilot-ollama")
    thread.start()
    return thread


def port_in_use(host: str, port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def _send_std_streams_to_log() -> None:
    """pythonw.exe starts with stdout/stderr = None; give them a file so
    uvicorn's logging handler never writes to None."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    handle = open(STATE_DIR / "daemon.out.log", "a", encoding="utf-8", errors="replace")
    if sys.stdout is None:
        sys.stdout = handle
    if sys.stderr is None:
        sys.stderr = handle


def _open_console_when_ready(url: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if requests.get(f"{url}/status", timeout=1).status_code == 200:
                webbrowser.open(url)
                return
        except requests.RequestException:
            pass
        time.sleep(0.3)


def _start_voice(voice_live: bool, wake_word: str,
                 greeting: Optional[str] = None) -> None:
    """Start the always-listening assistant in a background thread."""
    from omnipilot.voice import DEFAULT_GREETING, VoiceAssistant

    def run_agent(instruction: str) -> str:
        from omnipilot.execution import RunOptions, run_task
        from omnipilot.hitl import AutoGate
        options = RunOptions(live=voice_live, verify=True, max_steps=25)
        report = run_task(instruction, options, AutoGate(approve=False))
        return report.summary

    assistant = VoiceAssistant(on_task=run_agent,
                               wake_words=(wake_word,) if wake_word else None,
                               require_wake=True,
                               greeting=greeting or DEFAULT_GREETING)
    logging.info("voice: listening (wake word: %s, live=%s)",
                 wake_word or "any", voice_live)
    threading.Thread(target=assistant.run, daemon=True,
                     name="omnipilot-voice").start()


def run_daemon(host: str = "127.0.0.1", port: int = 8377,
               open_browser: bool = True, voice: bool = False,
               voice_live: bool = False, wake_word: str = "jarvis",
               greeting: Optional[str] = None) -> int:
    _send_std_streams_to_log()
    _log_setup()
    url = f"http://{host}:{port}"

    if port_in_use(host, port):
        logging.info("already running at %s — opening console", url)
        if open_browser:
            webbrowser.open(url)
        return 0

    ollama = "running"
    if not ollama_up():
        ollama = "warming up in background"
    logging.info("ollama: %s", ollama)
    print(f"OmniPilot daemon → {url}  (ollama: {ollama})")

    if ollama != "running":
        ensure_ollama_async()
    start_ollama_watchdog()

    if voice:
        try:
            _start_voice(voice_live, wake_word, greeting)
        except Exception as exc:  # audio must never take the agent down
            logging.exception("voice failed to start: %s", exc)

    if open_browser:
        threading.Thread(target=_open_console_when_ready, args=(url,),
                         daemon=True).start()

    import uvicorn
    from omnipilot.ui.api import create_app

    try:
        uvicorn.run(create_app(), host=host, port=port, log_level="info")
    except Exception as exc:  # keep the failure in the log, not a silent death
        logging.exception("daemon crashed: %s", exc)
        return 1
    return 0
