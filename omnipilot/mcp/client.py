"""Sync client for stdio MCP servers (Phase 7).

Spawns a short-lived subprocess per operation (discover / call), talks
MCP over its stdio, and returns. No long-lived asyncio plumbing needed —
local servers start in milliseconds, and this keeps the executor's
synchronous world simple. All operations are best-effort: a broken
server never crashes a task, it just fails that step with a clean
message (which the Phase-6 verifier can then judge).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Optional

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from .config import MCPServerConfig

_CONNECT_TIMEOUT = 15.0  # seconds to spawn + initialize


@dataclass
class MCPTool:
    """One tool advertised by an MCP server."""
    name: str
    description: str
    input_schema: dict


@dataclass
class MCPToolCall:
    """Outcome of one MCP tool invocation."""
    ok: bool
    detail: str
    result: Optional[Any] = None


class MCPClient:
    """Client wrapper over any number of configured stdio MCP servers."""

    def __init__(self, servers: Optional[list[MCPServerConfig]] = None):
        if servers is None:
            from .config import load_mcp_servers
            servers = load_mcp_servers()
        self.servers: dict[str, MCPServerConfig] = {s.name: s for s in servers}

    # ---- discovery ------------------------------------------------------
    def available_servers(self) -> list[str]:
        return sorted(self.servers)

    def discover(self, server: str) -> tuple[bool, list[MCPTool], str]:
        """List a server's tools. Returns (ok, tools, error)."""
        cfg = self.servers.get(server)
        if cfg is None:
            return False, [], f"unknown MCP server {server!r} (check config/mcp.json)"

        async def _run() -> list[MCPTool]:
            params = StdioServerParameters(
                command=cfg.resolved_command(), args=list(cfg.args),
                env=cfg.env or None, cwd=cfg.cwd, encoding="utf-8",
                encoding_error_handler="replace")
            async with stdio_client(params) as (r, w):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    res = await session.list_tools()
                    return [MCPTool(t.name, t.description or "",
                                    t.input_schema or {})
                            for t in res.tools]

        try:
            return True, asyncio.run(_run()), ""
        except FileNotFoundError:
            return False, [], f"server {server!r}: command not found: {cfg.command}"
        except Exception as exc:
            return False, [], f"server {server!r}: discovery failed: {exc}"

    # ---- invocation -----------------------------------------------------
    def call(self, server: str, tool: str, arguments: Optional[dict] = None,
             timeout: Optional[float] = None) -> MCPToolCall:
        """Invoke one tool on one server; a failure is a clean result."""
        cfg = self.servers.get(server)
        if cfg is None:
            return MCPToolCall(False, f"unknown MCP server {server!r}")
        args = arguments or {}
        limit = timeout or cfg.timeout or 60.0

        async def _run() -> MCPToolCall:
            params = StdioServerParameters(
                command=cfg.resolved_command(), args=list(cfg.args),
                env=cfg.env or None, cwd=cfg.cwd, encoding="utf-8",
                encoding_error_handler="replace")
            async with stdio_client(params) as (r, w):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    res = await session.call_tool(tool, args)
                    parts = [c.text for c in res.content
                             if getattr(c, "type", "") == "text"]
                    text = "\n".join(parts) or (
                        str(res.structured_content) if res.structured_content
                        else "(no text content)")
                    detail = f"{server}/{tool} failed: {text}" if res.is_error \
                        else f"{server}/{tool} -> {text[:200]}"
                    value = res.structured_content
                    if value is None:
                        # v2 servers often JSON-encode dict results into text
                        import json as _json
                        try:
                            value = _json.loads(text)
                        except (ValueError, TypeError):
                            value = text
                    return MCPToolCall(not res.is_error, detail, value)

        try:
            return asyncio.run(asyncio.wait_for(_run(), timeout=limit))
        except asyncio.TimeoutError:
            return MCPToolCall(False, f"{server}/{tool} timed out after {limit}s")
        except FileNotFoundError:
            return MCPToolCall(False, f"server {server!r}: command not found: {cfg.command}")
        except Exception as exc:
            return MCPToolCall(False, f"{server}/{tool}: {exc}")
