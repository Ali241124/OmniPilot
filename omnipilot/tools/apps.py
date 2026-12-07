"""Open applications on this computer by name.

JARVIS-style commands ("open chrome", "launch notepad", "start
spotify") need to resolve a spoken/informal name to something Windows
can start. This module:

1. indexes the Start Menu shortcuts (per-user + all-users) and friendly
   aliases for built-in apps,
2. fuzzy-matches a request against that index,
3. starts the match (or a URL / folder) detached from the agent.

Nothing here drives the mouse or keyboard: it opens things through the
OS, which is safe to allow unattended.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import webbrowser
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_SKIP_WORDS = (
    "uninstall", "readme", "read me", "help", "license", "website",
    "documentation", "docs", "release notes", "changelog", "update",
    "manual", "support", "report a bug", "command prompt",
)

# Executables Windows always has on PATH (or in a known location).
SYSTEM_APPS: dict[str, list[str]] = {
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "calc": ["calc.exe"],
    "paint": ["mspaint.exe"],
    "explorer": ["explorer.exe"],
    "files": ["explorer.exe"],
    "file explorer": ["explorer.exe"],
    "cmd": ["cmd.exe"],
    "command prompt": ["cmd.exe"],
    "terminal": ["wt.exe", "cmd.exe"],
    "powershell": ["powershell.exe"],
    "task manager": ["taskmgr.exe"],
    "snipping tool": ["snippingtool.exe"],
    "settings": ["ms-settings:"],
    "control panel": ["control.exe"],
}

# Common browsers/editors, tried by absolute path then PATH.
KNOWN_PATHS: dict[str, list[str]] = {
    "chrome": [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
               r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"],
    "google chrome": [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                      r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"],
    "edge": [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
             r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"],
    "microsoft edge": [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                       r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"],
    "firefox": [r"C:\Program Files\Mozilla Firefox\firefox.exe"],
    "vscode": [r"C:\Users\Public\AppData\Local\Programs\Microsoft VS Code\Code.exe"],
    "visual studio code": [r"C:\Users\Public\AppData\Local\Programs\Microsoft VS Code\Code.exe"],
    "spotify": [r"C:\Users\%USERNAME%\AppData\Roaming\Spotify\Spotify.exe"],
}


@dataclass
class AppEntry:
    name: str
    path: str
    kind: str = "shortcut"     # shortcut | exe | protocol | alias

    def to_dict(self) -> dict:
        return {"name": self.name, "path": self.path, "kind": self.kind}


@dataclass
class LaunchResult:
    ok: bool
    detail: str
    target: Optional[AppEntry] = None

    def to_dict(self) -> dict:
        return {"ok": self.ok, "detail": self.detail,
                "target": self.target.to_dict() if self.target else None}


def _is_windows() -> bool:
    return os.name == "nt"


def start_menu_dirs() -> list[Path]:
    """Per-user and all-users Start Menu 'Programs' folders."""
    if not _is_windows():
        return [Path("/usr/share/applications"), Path.home() / ".local/share/applications"]
    dirs = []
    appdata = os.environ.get("APPDATA")
    if appdata:
        dirs.append(Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
    programdata = os.environ.get("PROGRAMDATA", r"C:\ProgramData")
    dirs.append(Path(programdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
    return [d for d in dirs if d.is_dir()]


def normalize(name: str) -> str:
    s = name.lower().strip()
    s = re.sub(r"\.(lnk|exe|url|appref-ms)$", "", s)
    s = re.sub(r"\b(the|app|application|program|please|for me)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def extract_app_name(description: str) -> str:
    """The app name inside a step like 'Open Visual Studio Code'.

    Returns "" when the text is not a plain launch request, so callers can
    fall back to the LLM instead of launching the wrong thing.
    """
    d = str(description or "").strip()
    d = re.sub(r"^\s*(?:please\s+)?(?:open|launch|start|run)\s+", "", d, flags=re.I)
    d = re.sub(r"^(?:the|my|a|an)\s+", "", d, flags=re.I)
    d = re.sub(r"^(?:app|application|program)\s+", "", d, flags=re.I)
    d = re.sub(r"\s+(?:app|application|program)$", "", d, flags=re.I)
    d = re.sub(r"\s+(?:for me|please)\s*$", "", d, flags=re.I)
    d = d.strip(" .\t\"'")
    if not d or re.search(r"\s(?:and|then|in|on|with|to|from)\s", d, re.I):
        return ""
    return d


def _looks_like_noise(stem: str) -> bool:
    low = stem.lower()
    return any(word in low for word in _SKIP_WORDS)


def installed_apps(refresh: bool = False) -> list[AppEntry]:
    """Index Start Menu shortcuts (cached per process)."""
    cached = _INDEX.get("apps")
    if cached is not None and not refresh:
        return cached

    apps: dict[str, AppEntry] = {}
    for directory in start_menu_dirs():
        for path in directory.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in (".lnk", ".url", ".appref-ms"):
                continue
            stem = path.stem
            if not stem or _looks_like_noise(stem):
                continue
            # "App (x64)" / "App - Shortcut" -> "App"
            clean = re.sub(r"\s*[-–]\s*Shortcut$", "", stem, flags=re.I)
            clean = re.sub(r"\s*\((?:x64|x86|32-bit|64-bit)\)$", "", clean, flags=re.I)
            key = normalize(clean)
            if key and key not in apps:
                apps[key] = AppEntry(clean, str(path))
    _INDEX["apps"] = list(apps.values())
    return list(_INDEX["apps"])


_INDEX: dict[str, list[AppEntry]] = {}


def _score(query: str, name: str) -> float:
    q, n = normalize(query), normalize(name)
    if not q or not n:
        return 0.0
    if q == n:
        return 100.0
    if q in n:
        return 80.0
    if n in q:
        return 70.0
    q_tokens, n_tokens = set(q.split()), set(n.split())
    if q_tokens and q_tokens <= n_tokens:
        return 65.0
    overlap = len(q_tokens & n_tokens)
    if overlap:
        return 40.0 + 10.0 * overlap
    return 60.0 * SequenceMatcher(None, q, n).ratio()


def find_app(query: str, limit: int = 5) -> list[AppEntry]:
    """Rank installed apps against a spoken name."""
    query = query.strip()
    if not query:
        return []
    hits: list[tuple[float, AppEntry]] = []

    for alias, candidates in {**KNOWN_PATHS, **SYSTEM_APPS}.items():
        score = _score(query, alias)
        if score >= 60:
            for candidate in candidates:
                p = Path(os.path.expandvars(candidate))
                if candidate.startswith(("ms-", "shell:")) or p.exists():
                    hits.append((score + 5, AppEntry(alias, candidate,
                                                     "protocol" if not p.suffix
                                                     else "exe")))
                    break
            else:
                exe = shutil.which(candidates[0])
                if exe:
                    hits.append((score + 3, AppEntry(alias, exe, "exe")))

    for entry in installed_apps():
        score = _score(query, entry.name)
        if score >= 35:
            hits.append((score, entry))

    hits.sort(key=lambda t: (-t[0], t[1].name.lower()))
    seen: set[str] = set()
    out: list[AppEntry] = []
    for _, entry in hits:
        key = normalize(entry.name)
        if key in seen:
            continue
        seen.add(key)
        out.append(entry)
        if len(out) >= limit:
            break
    return out


def _start(path: str) -> None:
    """Start something through the OS, detached."""
    if _is_windows():
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        subprocess.Popen([path], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)


def launch(name: str, dry_run: bool = False) -> LaunchResult:
    """Open an app by name (or by an absolute path)."""
    raw = str(name or "").strip().strip("\"'")
    if not raw:
        return LaunchResult(False, "no application name given")

    target = Path(os.path.expanduser(raw))
    if target.exists():
        if dry_run:
            return LaunchResult(True, f"would open {target}", AppEntry(target.name, str(target)))
        try:
            _start(str(target))
            return LaunchResult(True, f"opened {target.name}", AppEntry(target.name, str(target)))
        except Exception as exc:
            return LaunchResult(False, f"could not open {target}: {exc}")

    matches = find_app(raw)
    if not matches:
        return LaunchResult(False,
                            f"could not find an app called {raw!r} — try the exact "
                            "Start Menu name")
    best = matches[0]
    if dry_run:
        return LaunchResult(True, f"would open {best.name} ({best.path})", best)
    try:
        _start(best.path)
        return LaunchResult(True, f"opened {best.name}", best)
    except Exception as exc:
        return LaunchResult(False, f"could not open {best.name}: {exc}", best)


def open_url(url: str, dry_run: bool = False) -> LaunchResult:
    url = str(url or "").strip().strip("\"'")
    if not url:
        return LaunchResult(False, "no URL given")
    if not re.match(r"^[a-z]+://", url, re.I):
        url = "https://" + url
    if dry_run:
        return LaunchResult(True, f"would open {url}")
    try:
        webbrowser.open(url)
        return LaunchResult(True, f"opened {url}")
    except Exception as exc:
        return LaunchResult(False, f"could not open {url}: {exc}")


def open_path(path: str, dry_run: bool = False) -> LaunchResult:
    """Open a folder (or file) in Explorer / the default app."""
    p = Path(os.path.expanduser(str(path or "").strip()))
    if not p.is_absolute():
        p = Path.home() / p
    if not p.exists():
        return LaunchResult(False, f"not found: {p}")
    if dry_run:
        return LaunchResult(True, f"would open {p}", AppEntry(p.name, str(p)))
    try:
        _start(str(p))
        return LaunchResult(True, f"opened {p}", AppEntry(p.name, str(p)))
    except Exception as exc:
        return LaunchResult(False, f"could not open {p}: {exc}")
