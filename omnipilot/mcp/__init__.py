"""MCP (Model Context Protocol) integration — Phase 7.

Lets OmniPilot discover and call tools from external MCP servers
(stdio transport): configure them in `config/mcp.json`, discover their
tools with `omnipilot mcp-servers`, call one directly with
`omnipilot mcp-call`, or let the planner/executor use them as the
`mcp` step surface.

- `config.py`  — `MCPServerConfig` + loader for `config/mcp.json`
- `client.py`  — async MCP client (stdio subprocesses) with a sync API
- `servers/`   — bundled demo server (`omnipilot mcp-servers` smoke test)
"""
from __future__ import annotations

from .config import MCPServerConfig, load_mcp_servers

__all__ = ["MCPServerConfig", "load_mcp_servers", "MCPClient"]


def __getattr__(name):
    # Lazy so `import omnipilot.mcp` stays cheap; client pulls in `mcp` SDK.
    if name == "MCPClient":
        from .client import MCPClient
        return MCPClient
    raise AttributeError(f"module 'omnipilot.mcp' has no attribute {name!r}")
