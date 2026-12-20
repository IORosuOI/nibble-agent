"""MCP client for the pipeline: every tool call goes to mcp_server/server.py over the MCP protocol (stdio).

    from agent.tools import call
    profile = call("get_profile", {"profile_id": "demo"})

The server is started as a subprocess on the first call and kept open for the life of the process, so its models and
the Qdrant client load once. Calls are synchronous for the pipeline; the MCP session runs on a background event loop.
"""
import asyncio
import json
import os
import sys
import threading
from pathlib import Path

from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parent.parent
# The MCP client gives the server only a short list of environment variables, so these are passed on explicitly.
PASSED_ENV = ("NIBBLE_EVAL_MODE",)


def server_parameters():
    env = {k: os.environ[k] for k in PASSED_ENV if k in os.environ}
    return StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"], cwd=str(ROOT), env=env)


TIMEOUT = 120   # seconds; the first call also starts the server and loads the embedding model


class ToolError(Exception):
    """The tool ran and refused, e.g. an unknown profile or an allergen the index can't filter."""


class _Connection:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="mcp-client").start()
        self.client = None
        self.ready = threading.Event()
        self.error = None
        asyncio.run_coroutine_threadsafe(self._hold(), self.loop)

    async def _hold(self):
        """Opens the session and keeps it open; the MCP SDK needs one task to own the connection."""
        try:
            async with Client(server_parameters()) as client:
                self.client = client
                self.ready.set()
                await asyncio.Event().wait()
        except BaseException as e:   # the server failed to start or died
            self.error, self.client = e, None
            self.ready.set()

    def call(self, name, arguments):
        if not self.ready.wait(TIMEOUT) or self.client is None:
            raise RuntimeError(f"MCP server did not start: {self.error!r}")
        result = asyncio.run_coroutine_threadsafe(self.client.call_tool(name, arguments), self.loop).result(TIMEOUT)
        text = "".join(getattr(c, "text", "") for c in result.content)
        if result.is_error:
            raise ToolError(text)
        return json.loads(text) if text else None


_connection = None
_lock = threading.Lock()


def call(name, arguments):
    """Call an MCP tool and return its JSON result. Raises ToolError when the tool refuses."""
    global _connection
    with _lock:
        if _connection is None or _connection.error is not None:
            _connection = _Connection()
    return _connection.call(name, arguments)
