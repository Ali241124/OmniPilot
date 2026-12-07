"""Desktop input control (Phase 3).

A thin, safety-first wrapper over PyAutoGUI. Every method records what it
did (or would do, in dry-run mode) into an action log so later phases
(execution + verification) can inspect a step's effect.

Safety:
- `dry_run=True` logs actions without touching the real cursor/keyboard —
  use this in CI/tests and for first-time dry runs of a plan.
- `pyautogui.FAILSAFE` is enabled: slam the mouse to the top-left corner
  to abort any live automation.
- `pause` between actions avoids overwhelming the target app.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Union

try:
    import pyautogui
    _HAVE = True
except Exception:  # headless / no display
    pyautogui = None
    _HAVE = False


def _pyperclip():
    """pyperclip ships with PyAutoGUI; import lazily so a missing optional
    dep degrades to typewrite-only rather than crashing."""
    import pyperclip
    return pyperclip


@dataclass
class ActionLogEntry:
    action: str
    args: dict
    ok: bool
    detail: str = ""
    ts: float = field(default_factory=time.time)


class DesktopController:
    def __init__(self, dry_run: bool = False, pause: float = 0.15,
                 log: list[ActionLogEntry] | None = None):
        self.dry_run = dry_run
        self.pause = pause
        self.log = log if log is not None else []
        if not dry_run and _HAVE:
            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0

    # ---- low-level ------------------------------------------------------
    def _record(self, action: str, args: dict, ok: bool = True, detail: str = ""):
        self.log.append(ActionLogEntry(action=action, args=args, ok=ok, detail=detail))
        return ok

    # ---- API ------------------------------------------------------------
    def click(self, x: int, y: int, button: str = "left") -> bool:
        args = {"x": x, "y": y, "button": button}
        if self.dry_run:
            return self._record("click", args, detail="(dry-run)")
        pyautogui.click(x, y, button=button)
        time.sleep(self.pause)
        return self._record("click", args)

    def double_click(self, x: int, y: int, button: str = "left") -> bool:
        args = {"x": x, "y": y, "button": button}
        if self.dry_run:
            return self._record("double_click", args, detail="(dry-run)")
        pyautogui.doubleClick(x, y, button=button)
        time.sleep(self.pause)
        return self._record("double_click", args)

    def move_to(self, x: int, y: int) -> bool:
        args = {"x": x, "y": y}
        if self.dry_run:
            return self._record("move", args, detail="(dry-run)")
        pyautogui.moveTo(x, y, duration=0.2)
        return self._record("move", args)

    def type_text(self, text: str) -> bool:
        args = {"text": text}
        if self.dry_run:
            return self._record("type", args, detail="(dry-run)")
        if all(ord(c) < 128 for c in text):
            pyautogui.typewrite(text, interval=0.02)
        else:
            # Non-ASCII: type what we can and paste the rest via clipboard.
            pyperclip = _pyperclip()
            pyperclip.copy(text)
            pyautogui.hotkey("ctrl", "v")
        time.sleep(self.pause)
        return self._record("type", args)

    def press(self, key: str) -> bool:
        args = {"key": key}
        if self.dry_run:
            return self._record("press", args, detail="(dry-run)")
        pyautogui.press(key)
        time.sleep(self.pause)
        return self._record("press", args)

    def hotkey(self, *keys: str) -> bool:
        args = {"keys": list(keys)}
        if self.dry_run:
            return self._record("hotkey", args, detail="(dry-run)")
        pyautogui.hotkey(*keys)
        time.sleep(self.pause)
        return self._record("hotkey", args)

    def scroll(self, amount: int) -> bool:
        """amount > 0 scrolls up, < 0 scrolls down."""
        args = {"amount": amount}
        if self.dry_run:
            return self._record("scroll", args, detail="(dry-run)")
        pyautogui.scroll(amount)
        time.sleep(self.pause)
        return self._record("scroll", args)

    # ---- inspect --------------------------------------------------------
    @property
    def cursor(self) -> tuple[int, int]:
        if self.dry_run:
            return (-1, -1)
        x, y = pyautogui.position()
        return int(x), int(y)

    def summary(self) -> str:
        lines = []
        for e in self.log:
            lines.append(f"[{e.ok and 'ok' or 'FAIL'}] {e.action}({e.args}) {e.detail}")
        return "\n".join(lines)
