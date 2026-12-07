"""OmniPilot demo MCP server (Phase 7).

A small stdio MCP server that exercises the whole client path: tool
discovery, typed arguments, text results, and error results.

Run directly:  python -m omnipilot.mcp.servers.demo
Configure:      "command": "python", "args": ["-m", "omnipilot.mcp.servers.demo"]
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from mcp.server.mcpserver import MCPServer

server = MCPServer(name="omnipilot-demo")


@server.tool(description="Return the local time (ISO-8601 UTC).")
async def current_time() -> dict:
    return {"iso_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


@server.tool(description="Echo the given text back, proving the round-trip.")
async def echo(message: str) -> dict:
    return {"echoed": message, "chars": len(message)}


@server.tool(description="Capture the primary screen; returns the saved PNG path.")
async def screenshot(label: str = "") -> dict:
    from omnipilot.tools.screenshots import capture
    path = capture(label=label or "mcp_demo")
    return {"path": str(path)}


@server.tool(description="Read a text file (project-relative or absolute), truncated.")
async def read_file(path: str, max_chars: int = 4_000) -> dict:
    p = Path(path)
    if not p.exists():
        return {"error": f"file not found: {p}", "path": str(p)}
    text = p.read_text(encoding="utf-8", errors="replace")
    return {"path": str(p), "chars": len(text), "content": text[:max_chars]}


if __name__ == "__main__":
    import asyncio
    asyncio.run(server.run_stdio_async())
