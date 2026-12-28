"""Thin bridge reusing `serve.mcp.McpHub` without duplicating MCP transports."""

from __future__ import annotations

import json
from pathlib import Path
import threading


class McpBridge:
    """Owns an optional `serve.mcp.McpHub` instance configured via JSON files."""

    def __init__(self, hub=None):
        self.hub = hub

    @classmethod
    def from_paths(
        cls,
        *,
        run_config: Path | None = None,
        mcp_config: Path | None = None,
        start: bool = True,
        wait_timeout_s: float = 15.0,
    ) -> "McpBridge":
        if run_config is None and mcp_config is None:
            return cls(None)
        from serve import mcp as serve_mcp

        cfg: dict = {}
        if run_config is not None:
            try:
                cfg = json.loads(Path(run_config).read_text(encoding="utf-8-sig"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"could not read run config {run_config}: {exc}") from None
        hub = serve_mcp.hub_from_config(cfg, str(mcp_config) if mcp_config else None)
        if hub is not None and start:
            hub.start(wait=False)
            hub.wait(wait_timeout_s)
        return cls(hub)

    @property
    def active(self) -> bool:
        return self.hub is not None

    def tool_schemas(self, exclude: set[str] | None = None) -> list[dict]:
        if self.hub is None:
            return []
        exclude = exclude or set()
        return [
            {"type": "function", "function": t}
            for t in self.hub.template_tools(exclude=exclude)
        ]

    def has_tool(self, name: str) -> bool:
        if self.hub is None:
            return False
        return name in self.hub.routes()

    def call(self, name: str, arguments: dict, cancel: threading.Event | None = None) -> tuple[bool, str, dict]:
        if self.hub is None:
            return False, f"error: MCP is not configured (tool {name!r})", {}
        res = self.hub.call(name, arguments, cancel=cancel)
        return bool(res.get("ok")), str(res.get("text") or ""), res

    def status(self) -> dict:
        if self.hub is None:
            return {"servers": [], "tools": 0}
        return self.hub.status()

    def close(self) -> None:
        if self.hub is not None:
            self.hub.close()
