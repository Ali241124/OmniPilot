"""MCP server configuration (Phase 7).

Servers are configured in `config/mcp.json`:

    {
      "servers": [
        {
          "name": "omnipilot-demo",
          "command": "python",
          "args": ["-m", "omnipilot.mcp.servers.demo"],
          "env": {}, "cwd": ".", "timeout": 30
        }
      ]
    }

`command` is the executable that launches the server over stdio. A bare
`python`/`python3` is resolved to the interpreter OmniPilot itself is
running under (so bundled servers keep working from any venv).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "config" / "mcp.json"

_PYTHON_ALIASES = {"python", "python3", "python.exe", "python3.exe"}


@dataclass
class MCPServerConfig:
    """One stdio MCP server entry."""
    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str = "."
    timeout: float = 30.0

    def resolved_command(self) -> str:
        """`python` aliases resolve to the running interpreter."""
        return sys.executable if self.command in _PYTHON_ALIASES else self.command


def load_mcp_servers(path: Optional[Path] = None) -> list[MCPServerConfig]:
    """Load configured MCP servers; an absent/empty file means "none"."""
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    out: list[MCPServerConfig] = []
    for item in data.get("servers", []):
        if not isinstance(item, dict) or not item.get("name"):
            continue
        out.append(MCPServerConfig(
            name=str(item["name"]),
            command=str(item.get("command", "python")),
            args=[str(a) for a in item.get("args", [])],
            env={str(k): str(v) for k, v in (item.get("env") or {}).items()},
            cwd=str(item.get("cwd", ".")),
            timeout=float(item.get("timeout", 30.0)),
        ))
    return out
