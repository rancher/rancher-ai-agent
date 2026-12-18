"""Harness running the real A2A SDK handler around a fake LangGraph agent."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from a2a.server.request_handlers import DefaultRequestHandlerV2
from a2a.server.routes import create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from langchain_core.messages import AIMessageChunk
from starlette.applications import Starlette
from starlette.testclient import TestClient

from app.services.a2a.auth import A2AAuthMiddleware
from app.services.a2a.card import A2A_PATH, build_agent_card
from app.services.a2a.executor import LizExecutor, RancherCallContextBuilder

VERSION = {"A2A-Version": "1.0", "Authorization": "Bearer good"}


def text_event(text: str) -> dict:
    return {
        "event": "on_chat_model_stream",
        "tags": [],
        "metadata": {},
        "data": {"chunk": AIMessageChunk(content=text)},
    }


def custom_event(name: str, data) -> dict:
    return {"event": "on_custom_event", "name": name, "data": data}


def interrupt_event(value) -> dict:
    return {
        "event": "on_chain_stream",
        "data": {"chunk": ("updates", {"__interrupt__": [SimpleNamespace(value=value)]})},
    }


class FakeGraph:
    """Stands in for a compiled agent graph."""

    def __init__(self, events=(), interrupts=(), error: Exception | None = None):
        self.events: list[dict] = list(events)
        self.interrupts: list[object] = list(interrupts)
        self.error = error
        self.calls: list[tuple] = []

    async def aget_state(self, config):
        return SimpleNamespace(interrupts=self.interrupts, values={})

    async def astream_events(self, input_data, config=None, **kwargs):
        self.calls.append((input_data, config))
        for event in self.events:
            yield event
        if self.error:
            raise self.error


class A2AHarness:
    def __init__(self, graph: FakeGraph, agents_metadata=None, can_access=True, get_llm=None):
        self.graph = graph
        self.build = AsyncMock(
            return_value=(graph, agents_metadata or [{"name": "rancher", "status": "active"}])
        )
        executor = LizExecutor(get_llm=get_llm or (lambda: MagicMock()), build=self.build)
        card = build_agent_card([], base_url="http://testserver")
        handler = DefaultRequestHandlerV2(
            agent_executor=executor, task_store=InMemoryTaskStore(), agent_card=card
        )

        async def resolve_user(cookies):
            return {"good": "u-1", "other": "u-2"}.get(cookies.get("R_SESS", ""))

        app = Starlette(routes=create_jsonrpc_routes(
            handler, rpc_url=A2A_PATH, context_builder=RancherCallContextBuilder()
        ))
        app.add_middleware(A2AAuthMiddleware, path_prefix=A2A_PATH, resolve_user=resolve_user)
        app.memory_manager = MagicMock()
        app.memory_manager.can_access_thread = AsyncMock(return_value=can_access)
        self.memory = app.memory_manager
        self.client = TestClient(app)

    def send(self, text: str, **message_fields) -> dict:
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "SendMessage",
            "params": {"message": {
                "messageId": "m-1", "role": "ROLE_USER", "parts": [{"text": text}],
                **message_fields,
            }},
        }
        return self.client.post(A2A_PATH, json=body, headers=VERSION).json()

    def send_streaming(self, text: str, **message_fields) -> list[dict]:
        """The decoded server-sent events of a SendStreamingMessage call."""
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "SendStreamingMessage",
            "params": {"message": {
                "messageId": "m-1", "role": "ROLE_USER", "parts": [{"text": text}],
                **message_fields,
            }},
        }
        with self.client.stream("POST", A2A_PATH, json=body, headers=VERSION) as response:
            return [
                json.loads(line.removeprefix("data:").strip())
                for line in response.iter_lines()
                if line.startswith("data:")
            ]

    def get_task(self, task_id: str, token: str = "good") -> dict:
        return self._call("GetTask", {"id": task_id}, token)

    def list_tasks(self, token: str = "good") -> dict:
        return self._call("ListTasks", {}, token)

    def _call(self, method: str, params: dict, token: str) -> dict:
        body = {"jsonrpc": "2.0", "id": 3, "method": method, "params": params}
        headers = {**VERSION, "Authorization": f"Bearer {token}"}
        return self.client.post(A2A_PATH, json=body, headers=headers).json()

    def cancel(self, task_id: str) -> dict:
        body = {"jsonrpc": "2.0", "id": 2, "method": "CancelTask", "params": {"id": task_id}}
        return self.client.post(A2A_PATH, json=body, headers=VERSION).json()


@pytest.fixture
def harness():
    def make(graph: FakeGraph | None = None, **kwargs) -> A2AHarness:
        return A2AHarness(graph or FakeGraph(), **kwargs)
    return make
