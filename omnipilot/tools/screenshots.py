"""Screenshot capture.

Captures the primary monitor via PyAutoGUI (pyscreeze) and saves a
timestamped PNG under `screenshots/`. Later phases add window-level
capture and OCR-free visual diffing; this is the minimal surface the
Vision Agent needs.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Union

import pyautogui

SHOTS_DIR = Path(__file__).resolve().parent.parent.parent / "screenshots"


def _safe_pyautogui():
    """Headless environments (no display) raise on import-time setup;
    surface a clean error instead of a raw traceback."""
    pyautogui.FAILSAFE = True  # slam mouse to top-left corner aborts automation
    return pyautogui


def capture(label: str = "", save: bool = True,
            directory: Optional[Path] = None) -> Path:
    """Capture the primary screen. Returns the saved PNG path.

    Filename: <label>_<unix_ms>.png, e.g. `linkedin_search_1717000000000.png`
    """
    _safe_pyautogui()
    img = pyautogui.screenshot()
    out_dir = directory or SHOTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{label.replace(' ', '_')}" if label else "shot"
    path = out_dir / f"{name}_{int(time.time() * 1000)}.png"
    img.save(path, format="PNG")
    return path


def capture_as_bytes(img: Union[Path, str]) -> Optional[bytes]:
    """Return raw PNG bytes for an existing file (for direct LLM calls)."""
    p = Path(img)
    if p.exists():
        return p.read_bytes()
    return None
