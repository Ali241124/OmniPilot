"""Run shell commands on the user's computer (Windows-first).

The agent needs to do things that are not mouse work: check a version,
list a folder, run a small script. This module executes one command and
returns its output as data so the step report (and the verifier) can see
what actually happened.

Safety:
- obvious destructive system commands are refused outright;
- a hard timeout keeps a hung command from wedging a run;
- output is capped so a chatty command cannot flood the task log.

`python -m omnipilot ...` runs on the user's own machine, so commands use
the same shell a person would (cmd.exe through `shell=True` on Windows).
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Commands that can destroy the machine or its data. No approval overrides
# these — the agent simply refuses and reports why.
_BLOCKED_RE = re.compile(
    r"(rm\s+-rf\s+/|rm\s+-rf\s+~|format\s+[a-z]:|mkfs\b|diskpart|"
    r"\bshutdown\b|\breboot\b|del\s+/[fsq]\b|rd\s+/s\s+/q\b|"
    r"remove-item[^\n]*-recurse[^\n]*[a-z]:\\|stop-computer|"
    r"restart-computer|clear-disk|initialize-disk|bcdedit|"
    r"\bcipher\s+/w\b|vssadmin\s+delete)",
    re.I,
)


@dataclass
class ShellResult:
    ok: bool
    command: str
    detail: str
    exit_code: Optional[int] = None
    stdout: str = ""
    stderr: str = ""

    def to_dict(self) -> dict:
        return {"ok": self.ok, "command": self.command, "detail": self.detail,
                "exit_code": self.exit_code, "stdout": self.stdout,
                "stderr": self.stderr}


def run(command: str, timeout: int = 60, cwd: Optional[str] = None,
        max_output: int = 4_000) -> ShellResult:
    """Run one command and capture its output (never raises)."""
    cmd = str(command or "").strip()
    if not cmd:
        return ShellResult(False, cmd, "no command given")

    if _BLOCKED_RE.search(cmd):
        return ShellResult(False, cmd,
                           "refused: this command can damage the computer")

    try:
        seconds = max(1, min(int(timeout or 60), 300))
    except (TypeError, ValueError):
        seconds = 60

    workdir = None
    if cwd:
        p = Path(str(cwd)).expanduser()
        if p.is_dir():
            workdir = str(p)

    try:
        proc = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, errors="replace",
            timeout=seconds, cwd=workdir,
        )
    except subprocess.TimeoutExpired:
        return ShellResult(False, cmd, f"timed out after {seconds}s")
    except Exception as exc:  # noqa: BLE001 - report, never crash a run
        return ShellResult(False, cmd, f"could not run the command: {exc}")

    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    ok = proc.returncode == 0
    detail = (out or err or f"exit code {proc.returncode}")[:500]
    return ShellResult(ok, cmd, detail, proc.returncode,
                       out[-max_output:], err[-max_output:])
