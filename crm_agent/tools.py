"""Bridge between the agent and the MCP server.

The client keeps one stdio session open, lists the server's tools once, and converts
their JSON schemas to the OpenAI tool format so the model can call them directly.
"""
import asyncio
import json
import os
import shlex
import threading

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from . import tool_schemas
from .config import settings

READ_ONLY = {
    "get_customer", "search_customers", "verify_identity", "get_account", "get_order",
    "list_orders", "get_case", "list_cases", "search_kb", "get_policy",
}


class MCPTools:
    def __init__(self, cmd: str = settings.mcp_server_cmd):
        parts = shlex.split(cmd)
        self._params = StdioServerParameters(command=parts[0], args=parts[1:])
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._session: ClientSession | None = None
        self._specs: list[dict] = []
        self._run(self._connect())

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    async def _connect(self):
        self._stdio = stdio_client(self._params)
        read, write = await self._stdio.__aenter__()
        self._session = ClientSession(read, write)
        await self._session.__aenter__()
        await self._session.initialize()
        listed = await self._session.list_tools()
        specs = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description or "",
                    "parameters": t.inputSchema,
                },
            }
            for t in listed.tools
        ]
        self._specs = tool_schemas.apply(specs, os.getenv("TOOL_SCHEMA_VARIANT", settings.tool_schema_variant))

    def specs(self, names: set[str] | None = None) -> list[dict]:
        if names is None:
            return self._specs
        return [s for s in self._specs if s["function"]["name"] in names]

    def schema(self, name: str) -> dict:
        for s in self._specs:
            if s["function"]["name"] == name:
                return s["function"].get("parameters", {})
        return {}

    def call(self, name: str, args: dict) -> dict:
        result = self._run(self._session.call_tool(name, args))
        text = "".join(getattr(c, "text", "") for c in result.content)
        if result.isError:
            return {"error": text}
        try:
            return {"result": json.loads(text)}
        except json.JSONDecodeError:
            return {"result": text}
