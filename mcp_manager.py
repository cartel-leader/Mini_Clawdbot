import asyncio
import json
import os
import sys
import threading
from contextlib import AsyncExitStack
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# TODO 2A (AI Engineering - Code-Level Guardrail):
# Add the exact MCP tool names you allow the model to use.
# Start with your 3 notes tools, and add ONLY safe GitHub issue tools for Part C
# (e.g. "add_note", "get_note", "list_notes", "create_issue", "list_issues", "get_issue").
ALLOWED_MCP_TOOLS = {
    "add_note",
    "get_note",
    "list_notes",
    "issue_write",
    "issue_read",
    "list_issues",
}


class MCPManager:
    def __init__(self, config_path: str = "mcp_servers.json"):
        self.config_path = Path(config_path)
        self.loop = asyncio.new_event_loop()
        self.stack = AsyncExitStack()
        self.sessions: dict[str, ClientSession] = {}
        self.routes: dict[str, tuple[str, str]] = {}  # prefixed_name -> (server_name, original_tool_name)
        self.discovered_schemas: list[dict] = []

    def _resolve_env(self, raw_env: dict) -> dict:
        """Plumbing: merges parent env with config env and expands ${VAR} placeholders."""
        merged = dict(os.environ)
        for k, v in raw_env.items():
            if isinstance(v, str) and v.startswith("${") and v.endswith("}"):
                merged[k] = os.environ.get(v[2:-1], "")
            else:
                merged[k] = v
        return merged

    async def _connect_all(self):
        if not self.config_path.exists():
            print("[MCP] No mcp_servers.json found; skipping MCP servers.")
            return

        config = json.loads(self.config_path.read_text(encoding="utf-8"))
        for srv in config.get("servers", []):
            name = srv["name"]
            cmd = sys.executable if srv["command"] == "python" else srv["command"]
            params = StdioServerParameters(
                command=cmd,
                args=srv.get("args", []),
                env=self._resolve_env(srv.get("env", {})),
            )
            try:
                read, write = await self.stack.enter_async_context(stdio_client(params))
                session = await self.stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                self.sessions[name] = session

                tools_res = await session.list_tools()
                print(f"[MCP] Server '{name}' raw tools: {[t.name for t in tools_res.tools]}")

                for tool in tools_res.tools:
                    if tool.name not in ALLOWED_MCP_TOOLS:
                        continue

                    prefixed_name = f"mcp__{name}__{tool.name}"
                    schema = (
                        getattr(tool, "input_schema", None)
                        or getattr(tool, "inputSchema", None)
                        or {"type": "object", "properties": {}}
                    )
                    self.routes[prefixed_name] = (name, tool.name)
                    self.discovered_schemas.append({
                        "type": "function",
                        "function": {
                            "name": prefixed_name,
                            "description": f"[{name} MCP] {tool.description or ''}",
                            "parameters": schema,
                        },
                    })

                    
                

                print(f"[MCP] Connected server '{name}' -> loaded tools: {[k for k, v in self.routes.items() if v[0] == name]}")
            except Exception as e:
                # Crash isolation: a failing server logs an error but does NOT kill the bot
                print(f"[MCP ERROR] Failed to start server '{name}': {e}")

    def start(self):
        """Plumbing: starts background asyncio thread and initializes all configured MCP servers."""
        t = threading.Thread(target=self.loop.run_forever, daemon=True)
        t.start()
        fut = asyncio.run_coroutine_threadsafe(self._connect_all(), self.loop)
        fut.result(timeout=30)

    def call_tool(self, prefixed_name: str, args: dict) -> str:
        """Plumbing: bridges synchronous execute_tool() calls to the async MCP session."""
        if prefixed_name not in self.routes:
            return json.dumps({"ok": False, "error": f"Blocked or unknown MCP tool: {prefixed_name}"})

        server_name, orig_tool = self.routes[prefixed_name]
        if orig_tool not in ALLOWED_MCP_TOOLS:
            return json.dumps({"ok": False, "error": f"Blocked by ALLOWED_MCP_TOOLS: {orig_tool}"})

        session = self.sessions.get(server_name)
        if not session:
            return json.dumps({"ok": False, "error": f"MCP server '{server_name}' is offline."})

        print(f"[MCP Route] Server '{server_name}' handling tool '{orig_tool}'")

        async def _invoke():
            res = await session.call_tool(orig_tool, arguments=args)
            text_parts = [c.text for c in res.content if getattr(c, "text", None)]
            return "\n".join(text_parts) if text_parts else json.dumps({"ok": True})

        try:
            fut = asyncio.run_coroutine_threadsafe(_invoke(), self.loop)
            return fut.result(timeout=30)
        except Exception as e:
            return json.dumps({"ok": False, "error": f"MCP execution failed on '{server_name}': {e}"})


mcp_manager = MCPManager()