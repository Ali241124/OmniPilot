"""JARVIS-style voice layer for OmniPilot.

Speech **in**: Windows SAPI dictation (`voice_listen.ps1`) — offline, no
API keys, no Python audio dependencies. Speech **out**: Windows SAPI
text-to-speech (`voice_speak.ps1`).

Spoken commands split into two kinds:

- **Instant commands** handled without the LLM (fast, predictable):
  open/launch an app, open a website or folder, search a document,
  tell the time/date, take a screenshot.
- **Everything else** is routed to the full autonomous agent
  (plan → execute → verify), and its summary is read back.

The browser console also speaks: it uses the Web Speech API and posts
transcripts to `/assistant`, which calls `route_command()` too.
"""
from __future__ import annotations

import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Optional

PACKAGE_DIR = Path(__file__).resolve().parent
LISTEN_SCRIPT = PACKAGE_DIR / "voice_listen.ps1"
SPEAK_SCRIPT = PACKAGE_DIR / "voice_speak.ps1"

DEFAULT_WAKE_WORDS = ("jarvis", "omni", "omnipilot", "friday")

DEFAULT_GREETING = "OmniPilot online. Which task would you like me to work on?"

DETACHED_PROCESS = 0x00000008
CREATE_NO_WINDOW = 0x08000000

WEBSITE_RE = re.compile(
    r"^(?:the\s+)?(?:website|site|webpage|page)?\s*"
    r"(https?://\S+|www\.\S+|[\w-]+(?:\.[\w-]+)+(?:/\S*)?)$", re.I)
OPEN_RE = re.compile(r"^(?:please\s+)?(open|launch|start|run)\s+(?:the\s+|my\s+)?(.+?)[.!?]*$",
                     re.I)
SEARCH_DOCS_RE = re.compile(
    r"^(?:please\s+)?(?:search|look)\s+(?:for\s+)?(?:my\s+|the\s+)?"
    r"(?:documents?|files?|folder)\s*(?:for|about|containing)?\s*(.+?)[.!?]*$", re.I)
FIND_DOC_RE = re.compile(
    r"^(?:please\s+)?find\s+(?:the\s+|my\s+|a\s+)?(.+?)\s+"
    r"(?:document|file|pdf|docx|spreadsheet)[.!?]*$", re.I)
FIND_DOC_OF_RE = re.compile(
    r"^(?:please\s+)?find\s+(?:a\s+|the\s+)?(?:document|file)\s+"
    r"(?:about|called|named|for)\s+(.+?)[.!?]*$", re.I)

_FOLDER_NAMES = {
    "documents": "Documents", "document folder": "Documents",
    "my documents": "Documents", "downloads": "Downloads",
    "download folder": "Downloads", "desktop": "Desktop",
    "home folder": "", "project folder": "", "project": "",
}


@dataclass
class CommandResult:
    reply: str
    action: str = "reply"          # reply | task
    task_id: Optional[str] = None

    def to_dict(self) -> dict:
        return {"reply": self.reply, "action": self.action,
                "task_id": self.task_id}


# --------------------------------------------------------------- speaking

class Speaker:
    """Read replies out loud through Windows SAPI.

    Utterances queue up and are spoken one at a time so overlapping
    replies never talk over each other.
    """

    def __init__(self, enabled: bool = True, rate: int = 1):
        self.enabled = enabled and os.name == "nt"
        self.rate = rate
        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self.spoken: list[str] = []          # used by tests / audit
        if self.enabled:
            self._thread = threading.Thread(target=self._worker, daemon=True,
                                            name="omnipilot-tts")
            self._thread.start()

    def say(self, text: str, wait: bool = False) -> None:
        clean = re.sub(r"[*_`#>]+", "", str(text or "")).strip()
        if not clean:
            return
        self.spoken.append(clean)
        if not self.enabled:
            return
        self._queue.put(clean)
        if wait:
            self._queue.join()

    def stop(self) -> None:
        if self.enabled:
            self._queue.put(None)

    def _worker(self) -> None:
        while True:
            text = self._queue.get()
            try:
                if text is None:
                    return
                self._speak_blocking(text)
            finally:
                self._queue.task_done()

    def _speak_blocking(self, text: str) -> None:
        handle = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                             encoding="utf-8")
        try:
            handle.write(text)
            handle.close()
            subprocess.run(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                 "-File", str(SPEAK_SCRIPT), "-TextFile", handle.name],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=120, creationflags=CREATE_NO_WINDOW)
        except Exception:
            pass
        finally:
            try:
                Path(handle.name).unlink(missing_ok=True)
            except OSError:
                pass


# ------------------------------------------------------------- listening

class VoiceListener:
    """Offline dictation via Windows SAPI.

    Yields (text, confidence). A missing microphone raises RuntimeError
    with the SAPI message instead of hanging.
    """

    def __init__(self, min_confidence: float = 0.0):
        self.min_confidence = min_confidence
        self._proc: Optional[subprocess.Popen] = None

    def __enter__(self) -> "VoiceListener":
        if os.name != "nt":
            raise RuntimeError("native voice input is Windows-only; "
                               "use the browser console's microphone instead")
        self._proc = subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-File", str(LISTEN_SCRIPT)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
            errors="replace", bufsize=1, creationflags=CREATE_NO_WINDOW)
        first = self._proc.stdout.readline().strip() if self._proc.stdout else ""
        if not first.startswith("READY"):
            self.__exit__()
            raise RuntimeError(first or "speech recognizer did not start")
        return self

    def __exit__(self, *exc) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def phrases(self) -> Iterable[tuple[str, float]]:
        if self._proc is None or self._proc.stdout is None:
            return
        for line in self._proc.stdout:
            line = line.strip()
            if not line:
                continue
            if line.startswith("ERROR:"):
                raise RuntimeError(line[6:].strip())
            confidence, _, text = line.partition("|")
            try:
                conf = float(confidence)
            except ValueError:
                conf = 0.0
            text = text.strip()
            if text and conf >= self.min_confidence:
                yield text, conf


# --------------------------------------------------------------- routing

def _docs():
    from omnipilot.tools import documents
    return documents


def _apps():
    from omnipilot.tools import apps
    return apps


def _url_from(target: str) -> Optional[str]:
    t = re.sub(r"^(?:the\s+)?(?:website|site|webpage|page)\s+", "", target.strip(),
               flags=re.I)
    m = WEBSITE_RE.match(t)
    if not m:
        return None
    candidate = m.group(1)
    if ("." in candidate and " " not in candidate) or candidate.startswith(("http://", "https://")):
        return candidate
    return None


def _folder_target(target: str) -> Optional[Path]:
    key = target.strip().lower()
    for phrase, folder in _FOLDER_NAMES.items():
        if phrase in key:
            return Path.home() / folder if folder else Path.home()
    return None


def _format_hits(hits: list) -> str:
    if not hits:
        return ""
    names = ", ".join(h.name for h in hits[:3])
    return names


def route_command(
    text: str,
    launcher: Optional[Callable[[str], object]] = None,
    opener: Optional[Callable[[str], object]] = None,
    folder_opener: Optional[Callable[[str], object]] = None,
    searcher: Optional[Callable[[str], list]] = None,
    clock: Optional[Callable[[], datetime]] = None,
) -> CommandResult:
    """Turn one spoken sentence into a reply or an agent task.

    Instant answers never touch the LLM. Anything unrecognised returns
    `action="task"` so the caller can hand it to the autonomous agent.
    """
    raw = re.sub(r"\s+", " ", str(text or "")).strip()
    low = raw.lower().strip(" .!?")
    if not low:
        return CommandResult("I didn't catch that.")

    launcher = launcher or (lambda name: _apps().launch(name))
    opener = opener or (lambda url: _apps().open_url(url))
    folder_opener = folder_opener or (lambda path: _apps().open_path(path))
    searcher = searcher or (lambda q: _docs().search_documents(q, limit=5))
    clock = clock or datetime.now

    # greetings / pleasantries
    if re.fullmatch(r"(hi|hello|hey|good morning|good evening|hello jarvis|hey jarvis|thanks|thank you)", low):
        if "thank" in low:
            return CommandResult("You're welcome.")
        return CommandResult("Online and listening. What would you like me to do?")

    if re.fullmatch(r"(stop|cancel|never mind|nevermind|that's all|thats all)", low):
        return CommandResult("Okay.")

    # time / date
    if re.search(r"\b(what(?:'s| is)? the time|what time is it|current time)\b", low):
        return CommandResult(f"It's {clock().strftime('%I:%M %p').lstrip('0')}")
    if re.search(r"\b(what(?:'s| is)? (?:the )?date|what day is it|today's date)\b", low):
        return CommandResult(f"Today is {clock().strftime('%A, %B %d')}.")

    # screenshot
    if re.fullmatch(r"(take a |take |grab a )?(screenshot|screen shot|capture the screen)", low):
        try:
            from omnipilot.tools.screenshots import capture
            path = capture(label="voice")
            return CommandResult(f"Saved a screenshot to {path.name}.")
        except Exception as exc:
            return CommandResult(f"I couldn't take a screenshot: {exc}")

    # document search
    m = (SEARCH_DOCS_RE.match(raw) or FIND_DOC_RE.match(raw)
         or FIND_DOC_OF_RE.match(raw))
    if m:
        query = m.group(1).strip()
        try:
            hits = searcher(query)
        except Exception as exc:
            return CommandResult(f"The document search failed: {exc}")
        if not hits:
            return CommandResult(f"I couldn't find a document matching {query}.")
        names = _format_hits(hits)
        where = Path(hits[0].path).parent
        return CommandResult(
            f"I found {len(hits)} document{'s' if len(hits) != 1 else ''} "
            f"for {query}: {names}. The first one is in {where}.")

    # open / launch
    m = OPEN_RE.match(raw)
    if m and " and " not in m.group(2):
        target = m.group(2).strip()
        url = _url_from(target)
        if url:
            result = opener(url)
            return CommandResult(getattr(result, "detail", f"Opening {url}."))
        folder = _folder_target(target)
        if folder is not None and re.search(r"\b(folder|drive|explorer)\b", low):
            result = folder_opener(str(folder))
            return CommandResult(getattr(result, "detail", f"Opening {folder}."))
        if target.lower() in _FOLDER_NAMES:
            result = folder_opener(str(_folder_target(target)))
            return CommandResult(getattr(result, "detail", f"Opening {target}."))
        result = launcher(target)
        ok = bool(getattr(result, "ok", True))
        detail = str(getattr(result, "detail", f"Opening {target}."))
        if ok:
            return CommandResult(detail)
        return CommandResult(f"{detail}. Should I give the full task to the agent?",
                             action="task")

    # anything else → the autonomous agent
    return CommandResult("Working on it.", action="task")


# ------------------------------------------------------------ assistant

class VoiceAssistant:
    """The always-listening loop shared by `omnipilot voice` and the daemon."""

    def __init__(self, speaker: Optional[Speaker] = None,
                 wake_words: Iterable[str] = DEFAULT_WAKE_WORDS,
                 require_wake: bool = True,
                 on_task: Optional[Callable[[str], str]] = None,
                 min_confidence: float = 0.0,
                 conversation_seconds: float = 12.0,
                 greeting: Optional[str] = DEFAULT_GREETING):
        self.speaker = speaker or Speaker()
        self.wake_words = tuple(w.lower() for w in wake_words)
        self._wake_len = 0
        self.require_wake = require_wake
        self.on_task = on_task
        self.min_confidence = min_confidence
        self.conversation_seconds = conversation_seconds
        self.greeting = greeting
        self._awake_until = 0.0
        self._stop = threading.Event()

    # ---- text in (used by CLI and tests) -----------------------------
    def handle_text(self, text: str, from_voice: bool = True) -> CommandResult:
        clean = text.strip()
        if not clean:
            return CommandResult("")
        if self.require_wake and from_voice:
            low = clean.lower()
            idx = -1
            wake_len = 0
            for wake in self.wake_words:
                pos = low.find(wake)
                if pos >= 0 and (idx < 0 or pos < idx):
                    idx, wake_len = pos, len(wake)
            if idx >= 0:
                clean = clean[idx + wake_len:].lstrip(" ,.:;!?")
                self._awake_until = time.monotonic() + self.conversation_seconds
            elif time.monotonic() > self._awake_until:
                return CommandResult("")          # not addressed
            if not clean:
                return CommandResult("Yes?")

        result = route_command(clean)
        if result.action == "task" and self.on_task is not None:
            detail = self.on_task(clean)
            result.reply = detail or result.reply
            result.action = "task"
        if result.reply:
            self.speaker.say(result.reply)
        return result

    def stop(self) -> None:
        self._stop.set()

    # ---- microphone loop ----------------------------------------------
    def greet(self) -> None:
        """Say the startup line and accept a reply without the wake word."""
        if not self.greeting:
            return
        self.speaker.say(self.greeting)
        self._awake_until = time.monotonic() + max(self.conversation_seconds, 20.0)

    def run(self) -> None:
        self.greet()
        try:
            with VoiceListener(min_confidence=self.min_confidence) as listener:
                for text, _conf in listener.phrases():
                    if self._stop.is_set():
                        break
                    self.handle_text(text, from_voice=True)
        except RuntimeError as exc:
            print(f"voice: {exc}", file=sys.stderr)
            self.speaker.say("I can't reach the microphone, so voice input is off.")


def check() -> dict:
    """Report TTS/STT availability without touching the microphone."""
    if os.name != "nt":
        return {"ok": False, "platform": os.name,
                "note": "native voice is Windows-only; the browser console "
                        "microphone works everywhere Chrome does"}
    script = (
        "Add-Type -AssemblyName System.Speech;"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        "'TTS: ' + (($s.GetInstalledVoices() | ForEach-Object "
        "{ $_.VoiceInfo.Name }) -join ', ');"
        "'STT: ' + (([System.Speech.Recognition.SpeechRecognitionEngine]::"
        "InstalledRecognizers() | ForEach-Object { $_.Name }) -join ', ')"
    )
    try:
        out = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", script],
            capture_output=True, text=True, timeout=30,
            creationflags=CREATE_NO_WINDOW).stdout
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    tts = stt = ""
    for line in out.splitlines():
        if line.startswith("TTS:"):
            tts = line[4:].strip()
        elif line.startswith("STT:"):
            stt = line[4:].strip()
    return {"ok": bool(tts and stt), "tts": tts, "stt": stt,
            "scripts": {"listen": str(LISTEN_SCRIPT), "speak": str(SPEAK_SCRIPT)}}
