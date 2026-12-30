"""Shared helpers for the websocket integration tests."""

from typing import Callable
from unittest.mock import AsyncMock

import json
import re
import time
import multiprocessing
import requests

from _pytest.monkeypatch import MonkeyPatch
from langchain_core.language_models import FakeMessagesListChatModel
from langchain_core.language_models.base import LanguageModelInput
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import BaseTool
from mcp.server.mcpserver import MCPServer

from app.main import app
from app.services.agent.child import CHILD_TOOL_USE_INSTRUCTIONS as _CHILD_TOOL_USE_INSTRUCTIONS
from app.services.agent.loader import AgentConfig
from app.services.agent.system_prompts import SEQUENTIAL_TOOL_CALLS
from app.services.memory import StorageType

# Child agents build their system prompt as: system_prompt + CHILD_TOOL_USE_INSTRUCTIONS + SEQUENTIAL_TOOL_CALLS
CHILD_TOOL_USE_INSTRUCTIONS = _CHILD_TOOL_USE_INSTRUCTIONS + SEQUENTIAL_TOOL_CALLS

# Maximum time (seconds) to wait for each mock MCP server to start accepting connections.
MOCK_MCP_STARTUP_TIMEOUT = 30


_CHAT_EVENT = re.compile(r"<processing-subagent-(start|end)>(.*?)</processing-subagent-\1>")


def add(a: int, b: int) -> str:
    """Add two numbers"""
    return f"sum is {a + b}"


def multiply(a: int, b: int) -> str:
    """Multiply two numbers"""
    return f"product is {a * b}"


class RequireBearerToken:
    """ASGI middleware answering 401 to HTTP requests that carry no ``Authorization: Bearer`` header."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope["headers"])
            if not headers.get(b"authorization", b"").startswith(b"Bearer "):
                await send({"type": "http.response.start", "status": 401, "headers": []})
                await send({"type": "http.response.body", "body": b"Unauthorized"})
                return
        await self.app(scope, receive, send)


def serve_mock_mcp(name: str, port: int, tools: list[Callable], require_bearer: bool = False):
    """Runs a mock MCP server exposing ``tools`` on ``port``.

    When ``require_bearer`` is set, requests without a bearer token are rejected with 401,
    like an MCP server protected by OAuth2.

    The server is built inside the child process so the process target stays picklable
    (required by the ``forkserver``/``spawn`` multiprocessing start methods).
    """
    import uvicorn

    mcp = MCPServer(name)
    for tool in tools:
        mcp.add_tool(tool)
    asgi_app = mcp.streamable_http_app()
    if require_bearer:
        asgi_app = RequireBearerToken(asgi_app)
    uvicorn.run(asgi_app, host="0.0.0.0", port=port, log_level="error")


def start_mock_mcp_servers(
    servers: dict[int, tuple[str, list[Callable]] | tuple[str, list[Callable], bool]],
) -> list[multiprocessing.Process]:
    """Starts one mock MCP server per port and waits until all of them are available.

    Each value is ``(name, tools)`` or ``(name, tools, require_bearer)``.
    """
    processes = [
        multiprocessing.Process(target=serve_mock_mcp, args=(name, port, tools, *rest))
        for port, (name, tools, *rest) in servers.items()
    ]
    for process in processes:
        process.start()

    # Wait for the mock servers to be available before running tests.
    try:
        for (port, (name, *_)), process in zip(servers.items(), processes):
            deadline = time.monotonic() + MOCK_MCP_STARTUP_TIMEOUT
            while True:
                if not process.is_alive():
                    raise RuntimeError(
                        f"Mock MCP server '{name}' on port {port} exited during startup "
                        f"with exit code {process.exitcode} (is the port already in use?)"
                    )
                try:
                    requests.get(f"http://localhost:{port}/mcp", timeout=1)
                    break
                except requests.exceptions.RequestException:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            f"Mock MCP server '{name}' on port {port} was not available "
                            f"after {MOCK_MCP_STARTUP_TIMEOUT}s"
                        )
                    time.sleep(0.1)
    except BaseException:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
        raise

    return processes


class MockMemoryManager:
    def __init__(self):
        self.storage_type = StorageType.IN_MEMORY

    def get_checkpointer(self):
        from langgraph.checkpoint.memory import MemorySaver
        return MemorySaver()


def setup_agent_environment(monkeypatch: MonkeyPatch, agent_configs: list[AgentConfig]):
    """Patches the app so the websocket builds agents from ``agent_configs`` without external services."""
    monkeypatch.setenv("INSECURE_SKIP_TLS", "true")

    app.memory_manager = MockMemoryManager()

    monkeypatch.setattr("app.routers.websocket.get_user_id_from_token", AsyncMock(return_value="test-user-id"))
    # RBAC is covered by unit tests; disable it here so build_agent doesn't reach
    # the Rancher/K8s API (SubjectAccessReview) during these flow tests.
    monkeypatch.setattr("app.services.agent.factory.rbac_enabled", lambda: False)
    monkeypatch.setattr("app.services.agent.factory.load_agent_configs", lambda: agent_configs)


class FakeMessagesListChatModelWithTools(FakeMessagesListChatModel):
    """
    A fake chat model that extends FakeMessagesListChatModel to support tool binding
    and capture the messages sent to the LLM for inspection in tests.

    In the supervisor multi-agent setup:
    - The supervisor's model node uses ainvoke -> _astream -> _stream (async path)
    - The child agent's call_model_node uses invoke -> _generate (sync path)

    Both paths share the same response index (self.i) ensuring consistent ordering.

    Note: We capture calls in invoke (for child agent sync calls) and _stream
    (for supervisor async calls). We use a flag to prevent double-counting when
    invoke internally routes through _stream due to v2 streaming protocol.
    """
    tools: list[BaseTool] = None
    all_calls: list[LanguageModelInput] = []
    _in_invoke: bool = False

    def bind_tools(self, tools, **kwargs):
        self.tools = tools
        return self

    def invoke(self, input, config=None, *, stop=None, **kwargs):
        # Capture the input messages before invoking the parent method.
        messages_send_to_llm = remove_message_ids(input)
        self.all_calls.append(messages_send_to_llm)
        # Set flag to prevent _stream from double-capturing
        self._in_invoke = True
        try:
            return super().invoke(input, config, stop=stop, **kwargs)
        finally:
            self._in_invoke = False

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        """Override _stream to yield chunks from the response.

        This is called by the supervisor's model node (via ainvoke -> _astream -> _stream).
        When called from within invoke (v2 streaming protocol), we skip capturing
        since invoke already captured the messages.
        """
        if not self._in_invoke:
            messages_send_to_llm = remove_message_ids(messages)
            self.all_calls.append(messages_send_to_llm)

        if self.i < len(self.responses):
            response = self.responses[self.i]
            self.i += 1

            chunk = AIMessageChunk(
                content=response.content if hasattr(response, 'content') else "",
                tool_calls=response.tool_calls if hasattr(response, 'tool_calls') else [],
                id=response.id if hasattr(response, 'id') else None
            )
            yield ChatGenerationChunk(message=chunk)


def remove_message_ids(messages: list[BaseMessage]) -> list[BaseMessage]:
    """
    Creates a new list of BaseMessage objects with the 'id' field removed
    from each message.
    """
    new_messages = []

    for message in messages:
        if isinstance(message, BaseMessage):
            new_message = message.model_copy(update={
                "id": None,
                "name": None,
                "additional_kwargs": {},
                "response_metadata": {}
            })
        else:
            new_message = message

        new_messages.append(new_message)

    return new_messages


def collect_messages(websocket, num_prompts: int) -> list[str]:
    """
    Collect messages from websocket until we get the expected final message markers.

    Each prompt results in one complete message wrapped in <message>...</message>.
    """
    messages = []

    for _ in range(num_prompts):
        msg = ""
        while not msg.endswith("</message>"):
            msg += websocket.receive_text()
        messages.append(msg)

    return messages


def chat_events(text: str) -> list[tuple[str, dict]]:
    """Return the Chat Events in the text as ``("start" | "end", payload)``."""
    return [(kind, json.loads(payload)) for kind, payload in _CHAT_EVENT.findall(text)]


def without_chat_events(text: str) -> str:
    return _CHAT_EVENT.sub("", text)
