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

    return None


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
