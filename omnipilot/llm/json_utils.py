"""Utilities for getting clean structured JSON out of local LLMs.

Small local models frequently wrap JSON in prose or code fences, or
drop a stray trailing comma. `extract_json` is defensive: it strips
fences, finds the outermost balanced object/array, and falls back to a
lenient brace-matching scan before giving up.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> Optional[Any]:
    """Best-effort parse of the first JSON value embedded in `text`.

    Returns the parsed object (usually a dict or list), or None when no
    valid JSON is found. Never raises.
    """
    if not text:
        return None

    # 1. Try direct parse of the whole thing.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. Look inside code fences.
    for m in _FENCE_RE.finditer(text):
        candidate = m.group(1).strip()
        parsed = _try_parse(candidate)
        if parsed is not None:
            return parsed

    # 3. Scan for the first balanced {...} or [...].
    parsed = _first_balanced(text)
    if parsed is not None:
        return parsed

    # 4. Small local models routinely stop before the closing bracket
    #    (the plan is valid JSON up to the last token). Repair it.
    return _repair_truncated(text)


def _try_parse(s: str) -> Optional[Any]:
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # Common model mistake: a trailing comma before } or ].
        cleaned = re.sub(r",\s*([}\]])", r"\1", s)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return None


def _scan_state(body: str) -> tuple[list[str], bool]:
    """Bracket stack + whether the text ends inside a string literal."""
    stack: list[str] = []
    in_str = False
    escape = False
    for ch in body:
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
    return stack, in_str


def _repair_truncated(text: str) -> Optional[Any]:
    """Parse a JSON value whose tail was cut off by the model.

    Example (real qwen2.5:1.5b output):
        [{"description": "Open the URL", "surface": "browser"},
         {"description": "Extract the title", "surface": "unknown"}

    The closing bracket is missing. We close the open string/brackets,
    and if the final element is itself incomplete we drop it and try
    again with the previous complete elements.
    """
    start = next((i for i, ch in enumerate(text) if ch in "{["), None)
    if start is None:
        return None
    body = text[start:].rstrip()

    for _ in range(50):
        stack, in_str = _scan_state(body)
        candidate = body + ('"' if in_str else "")
        closers = "".join("}" if c == "{" else "]" for c in reversed(stack))
        parsed = _try_parse(candidate + closers)
        if parsed is not None:
            return parsed
        # Cut the trailing (incomplete) element and retry with the rest.
        cut = max(body.rfind(","), body.rfind("{"), body.rfind("["))
        if cut <= 0:
            return None
        body = body[:cut].rstrip()
    return None


def _first_balanced(text: str) -> Optional[Any]:
    """Find the first top-level balanced object or array and parse it."""
    start = None
    opener = None
    for i, ch in enumerate(text):
        if ch in "{[":
            start, opener = i, ch
            break
    if start is None:
        return None
    closer = "}" if opener == "{" else "]"
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return _try_parse(text[start:i + 1])
    return None
