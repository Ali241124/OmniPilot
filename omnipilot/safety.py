"""Safety policy (Phase 8) — the rule book every action must pass.

Sits between the planner and the executor:

    step (surface + description) → SafetyPolicy.check(step, live)
        → ActionVerdict(ALLOW | DENY | ASK, reason, level)

`ASK` means "a human must approve this before it runs" — the HITL gate
(omnipilot/hitl.py) services those. `DENY` is terminal: the step fails
with the policy's reason and the run stops. `ALLOW` runs unattended.

Rules, in priority order:

1. **Deny list** — a step matching a destructive pattern (delete,
   uninstall, format, …) is blocked outright; no approval overrides it.
2. **Live desktop input** — real mouse/keyboard control of the human's
   machine: DENY unless the run was started with `--live`, ASK when it
   was (the gate confirms before every live step).
3. **Sensitive keywords** — sending mail, submitting forms, paying…
   ASK once per step; an approval is remembered in `task.context` so
   a retry of the same step doesn't ask twice.
4. Everything else — ALLOW.

The policy is pure (no I/O, no LLM): every verdict carries its reason,
which the gate and UI surface for audit.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from omnipilot.state.task_state import TaskStep

ALLOW = "allow"
ASK = "ask"
DENY = "deny"

# Actions that cannot be undone.
_DESTRUCTIVE_RE = re.compile(
    r"\b(delete|remove|rm|uninstall|format|drop\s+table|wipe|erase|"
    r"shutdown|reboot|truncate|kill)\b", re.I)

# Sensitive, mostly-irreversible web actions.
_SENSITIVE_RE = re.compile(
    r"\b(send|submit|post|publish|upload|pay|purchase|order|buy|"
    r"confirm|deploy|share|transfer)\b(\s+(mail|email|message|form|"
    r"comment|post|payment|order|transaction|link|file|report|form))?",
    re.I)

# Real input on the human's machine (vs. a dry-run plan).
_LIVE_INPUT_RE = re.compile(
    r"\b(live|real)\s+(desktop\s+)?(input|mouse|keyboard|click|type|typing)\b",
    re.I)

# Ordinary launches don't touch the mouse/keyboard, so they stay unattended
# even in a live run (only real input actions need a human).
_ROUTINE_DESKTOP_RE = re.compile(r"^\s*(?:please\s+)?(?:open|launch|start)\b", re.I)

_LEVELS = {DENY: "deny", ASK: "sensitive", ALLOW: "routine"}


@dataclass(frozen=True)
class ActionVerdict:
    """Outcome of the safety policy for one step."""
    decision: str            # ALLOW | ASK | DENY
    reason: str
    level: str               # "deny" | "sensitive" | "routine"

    @property
    def allowed(self) -> bool:
        return self.decision in (ALLOW, ASK)

    def to_dict(self) -> dict:
        return {"decision": self.decision, "reason": self.reason,
                "level": self.level}


class SafetyPolicy:
    """Decides, per step, whether an action may run, needs approval,
    or is forbidden — for a run with the given live posture."""

    def __init__(self, live: bool = False,
                 deny_patterns: Optional[list] = None,
                 sensitive_patterns: Optional[list] = None):
        self.live = live
        self.deny_patterns = list(deny_patterns or [_DESTRUCTIVE_RE])
        self.sensitive_patterns = list(sensitive_patterns or [_SENSITIVE_RE])

    # ---- public ---------------------------------------------------------
    def check(self, step: TaskStep, context: Optional[dict] = None) -> ActionVerdict:
        """Judge one planned step. `context` is task.context — used to
        remember approvals so a retried step doesn't ask twice."""
        text = step.description
        ctx = context or {}

        # 1. deny list — always wins
        for pat in self.deny_patterns:
            if pat.search(text):
                return ActionVerdict(
                    DENY, f"blocked by safety deny list: {text[:80]}",
                    _LEVELS[DENY])

        # 2. live desktop input — gated by the run's --live flag
        if step.surface == "desktop" and self.live:
            if _ROUTINE_DESKTOP_RE.search(text):
                return ActionVerdict(ALLOW, "routine app launch", _LEVELS[ALLOW])
            return ActionVerdict(
                ASK, "live desktop input — the agent will drive your "
                     "real mouse and keyboard", _LEVELS[ASK])
        if step.surface == "desktop" and _LIVE_INPUT_RE.search(text):
            return ActionVerdict(
                DENY, "step asks for live desktop input but this run is "
                      "dry-run; start with --live to allow it", _LEVELS[DENY])

        # 3. sensitive keywords — ask once per step, remember in context
        for pat in self.sensitive_patterns:
            m = pat.search(text)
            if m:
                key = f"sensitive:{step.index}"
                if ctx.get(key) is True:
                    return ActionVerdict(ALLOW,
                                         "previously approved in this run",
                                         _LEVELS[ALLOW])
                return ActionVerdict(ASK, f"sensitive action: {text[:80]}",
                                     _LEVELS[ASK])

        return ActionVerdict(ALLOW, "routine action", _LEVELS[ALLOW])

    # ---- helpers ---------------------------------------------------------
    @staticmethod
    def remember_approval(step: TaskStep, context: dict) -> None:
        """After a human approves an ASK, remember it in task.context so
        a retry of the same step doesn't ask again."""
        context[f"sensitive:{step.index}"] = True

    def describe(self) -> str:
        """One-line description of this policy's posture (logs/UI)."""
        mode = "live" if self.live else "dry-run"
        return (f"live-input={mode}, {len(self.deny_patterns)} deny rule(s), "
                f"{len(self.sensitive_patterns)} sensitive rule(s)")
