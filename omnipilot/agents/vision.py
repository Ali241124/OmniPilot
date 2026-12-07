"""Vision Agent.

Wraps the local vision model (moondream by default) to answer
structured questions about a screen capture. Two primitives:

- `describe(screen)` — a short narrative of what is on screen plus a
  list of the most important interactive elements.
- `locate(screen, target)` — finds a specific UI element and returns a
  coarse region hint plus a confidence note.

Small local vision models are imprecise with exact pixel coordinates,
so `locate` returns a **coarse region** (top/bottom/left/right/center)
rather than pixels. Later phases upgrade to OpenCV template matching
and OCR-based grounding when precision is required.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from omnipilot.llm import OllamaClient

_REGIONS = ("top", "bottom", "left", "right", "center")


@dataclass
class ScreenObservation:
    """What the vision model saw in one capture."""
    image_path: Path
    description: str
    elements: list[str] = field(default_factory=list)


@dataclass
class LocatedElement:
    element: str
    region: str            # coarse region from _REGIONS, or "unknown"
    details: str
    found: bool


class VisionAgent:
    def __init__(self, llm: OllamaClient):
        self.llm = llm

    def describe(self, screen: Union[Path, str],
                  prompt_hint: str = "") -> ScreenObservation:
        hint = f" I am especially looking for: {prompt_hint}." if prompt_hint else ""
        p = Path(screen)
        raw = self.llm.chat_with_image(
            p,
            "Describe this computer screen in 2-4 sentences: which application is "
            "open, what the main UI elements are, and what state it is in. Then "
            "list the most important interactive elements (buttons, text fields, "
            "menus) you can see, one per line, each starting with a dash."
            + hint,
        )
        description, elements = self._split(raw)
        return ScreenObservation(image_path=p, description=description, elements=elements)

    def locate(self, screen: Union[Path, str], target: str) -> LocatedElement:
        p = Path(screen)
        raw = self.llm.chat_with_image(
            p,
            f"Find the UI element that matches: {target!r}. Reply with EXACTLY "
            "three lines: "
            "1) FOUND: yes or no  "
            f"2) REGION: one of {', '.join(_REGIONS)}, or unknown  "
            "3) DETAILS: one short sentence about what you see there.",
        )
        found, region, details = self._parse_locate(raw, target)
        return LocatedElement(element=target, region=region, details=details, found=found)

    # ---- parsing --------------------------------------------------------
    @staticmethod
    def _split(raw: str) -> tuple[str, list[str]]:
        """Split a 'narrative + dash list' response into (description, elements)."""
        lines = [ln.rstrip() for ln in raw.strip().splitlines() if ln.strip()]
        description, elements = "", []
        for ln in lines:
            s = ln.strip()
            if s.startswith(("-", "*", "•")):
                elements.append(s.lstrip("-*• ").strip())
            elif not elements:
                description += (" " if description else "") + s
            else:
                elements.append(s)  # continuation of the element list
        return description.strip(), elements

    @staticmethod
    def _parse_locate(raw: str, target: str) -> tuple[bool, str, str]:
        found, region, details = False, "unknown", raw
        for ln in raw.splitlines():
            s = ln.strip()
            key, _, val = s.partition(":")
            val = val.strip()
            if key.strip().upper() == "FOUND":
                found = val.lower().startswith("y")
            elif key.strip().upper() == "REGION":
                region = val.lower() if val.lower() in _REGIONS else "unknown"
            elif key.strip().upper() == "DETAILS":
                details = val or details
        return found, region, details
