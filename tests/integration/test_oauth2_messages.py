"""Order of <message> and </message> around an OAuth2 sign-in, frame by frame (rancher/rancher-ai-agent#634)."""
import json
import threading
from unittest.mock import AsyncMock, MagicMock

import anyio
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from starlette.websockets import WebSocket

from app.main import app
from app.services.agent.loader import AgentConfig, AuthenticationType
from app.services.llm import LLMManager
from app.services.oauth2.cookies import get_oauth_cookie_names
from app.services.oauth2.store import oauth_store
from tests.integration.common import (
    FakeMessagesListChatModelWithTools, add, multiply, setup_agent_environment, start_mock_mcp_servers,
)

MATH, CALC = "math-agent", "calculator-agent"
client = TestClient(app)
AUTH = '<authentication>{"type": "oauth2", "url": "https://idp.example/authorize", "agent": "math-agent"}</authentication>'
AUTH_CALC = AUTH.replace(MATH, CALC)
REFRESH = '<token-refresh>{"agent": "math-agent"}</token-refresh>'
FAILED = '<auth-error>{"message": "OAuth2 authentication failed"}</auth-error>'
START = '<processing-subagent-start>{"name": "math-agent", "query": "add 2 and 3"}</processing-subagent-start>'
END = '<processing-subagent-end>{"name": "math-agent", "query": "add 2 and 3"}</processing-subagent-end>'
SUPERVISOR = json.dumps({"prompt": "add 2 and 3", "context": {}})
SELECTED = json.dumps({"prompt": "add 2 and 3", "agent": MATH, "context": {}})
HELLO = json.dumps({"prompt": "hello", "context": {}})
OPEN, CLOSE = "<message>", "</message>"
REFRESH_COOKIE = {get_oauth_cookie_names(MATH)["refresh_token"]: "r"}
MODES = pytest.mark.parametrize("request_text", [SUPERVISOR, SELECTED], ids=["supervisor", "selected"])


@pytest.fixture(scope="module", autouse=True)
def servers():
    processes = start_mock_mcp_servers({8009: ("oauth-1", [add], True), 8010: ("oauth-2", [multiply], True)})
    yield
    for p in processes:
        p.terminate()
    for p in processes:
        p.join(timeout=5)


@pytest.fixture
def env(monkeypatch):
    """Two OAuth2 agents. Returns a function taking the LLM answers; a wrong calc_port leaves one active agent,
    None configures only one."""
    monkeypatch.delenv("RANCHER_API_TOKEN", raising=False)
    monkeypatch.setenv("PLAN_ENABLED", "false")
    monkeypatch.setenv("PLAN_APPROVAL_ENABLED", "false")

    oauth_client = MagicMock(create_authorization_url=AsyncMock(
        return_value={"state": "s", "url": "https://idp.example/authorize", "code_verifier": "v"}))
    manager = MagicMock()
    manager.get_client.return_value = oauth_client
    monkeypatch.setattr("app.services.oauth2.handler.OAuthClientManager",
                        MagicMock(get_instance=MagicMock(return_value=manager)))

    def setup(responses, calc_port=8010, token=True):
        cfgs = [AgentConfig(name=n, displayName=n, description=n, system_prompt=n,
                            mcp_url=f"http://localhost:{p}/mcp", authentication=AuthenticationType.OAUTH2)
                for n, p in ((MATH, 8009), (CALC, calc_port)) if p]
        setup_agent_environment(monkeypatch, cfgs)
        monkeypatch.setattr("app.routers.websocket.load_agent_configs", lambda: cfgs)
        for n in (MATH, CALC):
            key = get_oauth_cookie_names(n)["access_token"]
            oauth_store.pop_token(key, "")
            if token:
                oauth_store.set_token(key, f"token-{n}", "")
        llm = FakeMessagesListChatModelWithTools(responses=responses)
        llm.all_calls = []
        LLMManager._instance = llm
        return manager, llm

    yield setup
    LLMManager._instance = None


def recv(ws, timeout=10):
    """The next frame; unlike receive_text it does not block forever."""
    async def _receive():
        with anyio.fail_after(timeout):
            return await ws._send_rx.receive()
    return ws.portal.call(_receive)["text"]


def play(ws, *steps):
    """``U(text)`` sends a frame, anything else is the exact next frame expected."""
    for i, step in enumerate(steps):
        if isinstance(step, tuple):
            ws.send_text(step[1])
            continue
        try:
            got = recv(ws)
        except TimeoutError:
            pytest.fail(f"step {i}: expected {step!r}, but the agent sends nothing")
        assert got == step, f"step {i}"


def silent(ws):
    """The agent sends nothing."""
    with pytest.raises(TimeoutError):
        recv(ws, 0.5)


def U(text):
    return ("U", text)


def call_math():
    return AIMessage(content="", tool_calls=[{"id": "c1", "name": MATH, "args": {"query": "add 2 and 3"}}])


def connect(cookies=None, chat_id=""):
    header = {"cookie": "; ".join(f"{k}={v}" for k, v in (cookies or {}).items())}
    ws = client.websocket_connect(f"/v1/ws/messages/{chat_id}".rstrip("/"), headers=header)
    serve, ws.served = ws.app, threading.Event()

    async def serve_and_signal(*args):
        try:
            await serve(*args)
        finally:
            ws.served.set()
    ws.app = serve_and_signal
    return ws


def disconnect(ws):
    """Disconnects and waits for the agent to finish; leaving the ``with`` block cancels it at once."""
    ws.close()
    assert ws.served.wait(10), "the agent does not end after the disconnect"


def run_script(mode):
    """LLM answers and frames of the run after the sign-in."""
    if mode == SUPERVISOR:
        return [call_math(), AIMessage(content="5"), AIMessage(content="The sum is 5.")], [START, END, "The sum is 5."]
    return [AIMessage(content="The sum is 5.")], ["The sum is 5."]


@MODES
def test_signed_in(env, request_text):
    responses, frames = run_script(request_text)
    env(responses)
    with connect() as ws:
        recv(ws)
        play(ws, U(request_text), OPEN, AUTH, CLOSE, U("authentication_confirmed"), OPEN, *frames, CLOSE)
        silent(ws)


@MODES
@pytest.mark.parametrize("answer,after", [("authentication_canceled", []), (HELLO, [OPEN, FAILED, CLOSE])],
                         ids=["canceled", "other"])
def test_not_confirmed(env, request_text, answer, after):
    responses = [call_math()] if request_text == SUPERVISOR else []
    _, llm = env(responses + [AIMessage(content="Hi, how can I help?")])
    with connect() as ws:
        recv(ws)
        play(ws, U(request_text), OPEN, AUTH, CLOSE, U(answer), *after)
        silent(ws)
        play(ws, U(HELLO), OPEN, "Hi, how can I help?", CLOSE)
        silent(ws)
    if request_text == SUPERVISOR:
        assert any(isinstance(m, ToolMessage) for m in llm.all_calls[-1]), "the tool call has no result"


@MODES
def test_failure_before_request(env, request_text):
    manager, _ = env([call_math()])
    manager.get_client.return_value = None
    with connect() as ws:
        recv(ws)
        play(ws, U(request_text), OPEN)
        assert recv(ws).startswith("<auth-error>{\"message\": \"Agent 'math-agent' requires OAuth2 but no OAuth client")
        play(ws, CLOSE)
        silent(ws)


@MODES
def test_failure_after_sign_in(env, monkeypatch, request_text):
    env([call_math()])
    monkeypatch.setattr("app.routers.websocket.reload_agent_tools", AsyncMock(side_effect=Exception("no tools")))
    with connect() as ws:
        recv(ws)
        play(ws, U(request_text), OPEN, AUTH, CLOSE, U("authentication_confirmed"),
             OPEN, '<error>{"message": "no tools"}</error>', CLOSE)
        silent(ws)


def test_request_after_failed_tool_reload(env, monkeypatch):
    """The interrupted tool call has a result, so the user can ask again in the same chat."""
    _, llm = env([call_math(), AIMessage(content="Hi, how can I help?")])
    monkeypatch.setattr("app.routers.websocket.reload_agent_tools", AsyncMock(side_effect=Exception("no tools")))
    with connect() as ws:
        recv(ws)
        play(ws, U(SUPERVISOR), OPEN, AUTH, CLOSE, U("authentication_confirmed"),
             OPEN, '<error>{"message": "no tools"}</error>', CLOSE)
        play(ws, U(HELLO), OPEN, "Hi, how can I help?", CLOSE)
    assert any(isinstance(m, ToolMessage) for m in llm.all_calls[-1]), "the tool call has no result"


@MODES
def test_silent_refresh(env, request_text):
    responses, frames = run_script(request_text)
    env(responses)
    with connect(REFRESH_COOKIE) as ws:
        recv(ws)
        play(ws, U(request_text), OPEN, REFRESH, U("token_refresh_confirmed"), *frames, CLOSE)
        silent(ws)


@MODES
def test_silent_refresh_falls_back(env, request_text):
    responses, frames = run_script(request_text)
    env(responses)
    with connect(REFRESH_COOKIE) as ws:
        recv(ws)
        play(ws, U(request_text), OPEN, REFRESH, U("no"), AUTH, CLOSE, U("authentication_confirmed"),
             OPEN, *frames, CLOSE)
        silent(ws)


@pytest.mark.parametrize("mode", [SUPERVISOR, SELECTED, "single"], ids=["supervisor", "selected", "single"])
@pytest.mark.parametrize("during", ["sign-in", "refresh"])
def test_disconnect_during_the_wait(env, monkeypatch, mode, during):
    env([call_math()], calc_port=8011 if mode == "single" else 8010)
    sent = []
    send_text = WebSocket.send_text

    async def spy(self, data):
        sent.append(data)
        await send_text(self, data)
    monkeypatch.setattr(WebSocket, "send_text", spy)

    expected = [OPEN, REFRESH] if during == "refresh" else [OPEN, AUTH, CLOSE]
    with connect(REFRESH_COOKIE if during == "refresh" else None) as ws:
        recv(ws)
        if mode != "single":
            ws.send_text(mode)
        play(ws, *expected)
        disconnect(ws)
    assert sent[1:] == expected


def test_request_after_disconnect(env):
    """The interrupted tool call has a result, so the user can ask again in the same chat."""
    _, llm = env([call_math(), AIMessage(content="Hi, how can I help?")])
    # Both connections use the same stored chat.
    app.memory_manager.get_checkpointer = MagicMock(return_value=MemorySaver())
    app.memory_manager.can_access_thread = AsyncMock(return_value=True)
    with connect() as ws:
        metadata = recv(ws).removeprefix("<chat-metadata>").removesuffix("</chat-metadata>")
        play(ws, U(SUPERVISOR), OPEN, AUTH, CLOSE)
        disconnect(ws)
    with connect(chat_id=json.loads(metadata)["chatId"]) as ws:
        recv(ws)
        play(ws, U(HELLO), OPEN, "Hi, how can I help?", CLOSE)
    assert any(isinstance(m, ToolMessage) for m in llm.all_calls[-1]), "the tool call has no result"


@pytest.mark.parametrize("answer,after", [
    ("authentication_confirmed", [OPEN, CLOSE]),
    ("authentication_canceled", []),
    ("hello", [OPEN, FAILED, CLOSE]),
], ids=["confirmed", "canceled", "other"])
@pytest.mark.parametrize("calc_port", [8011, None], ids=["one-connected", "one-configured"])
def test_single_agent_at_chat_open(env, calc_port, answer, after):
    env([AIMessage(content="Hi")], calc_port=calc_port)
    with connect() as ws:
        assert recv(ws).startswith("<chat-metadata>")
        play(ws, OPEN, AUTH, CLOSE, U(answer), *after)
        silent(ws)
        play(ws, U(HELLO), OPEN, "Hi", CLOSE)


def test_single_agent_failure_after_sign_in(env, monkeypatch):
    env([], calc_port=8011)
    monkeypatch.setattr("app.routers.websocket.reload_agent_tools", AsyncMock(side_effect=Exception("no tools")))
    with connect() as ws:
        recv(ws)
        play(ws, OPEN, AUTH, CLOSE, U("authentication_confirmed"),
             OPEN, '<auth-error>{"message": "no tools"}</auth-error>', CLOSE)
        silent(ws)


def test_single_agent_silent_refresh(env):
    env([], calc_port=8011)
    with connect(REFRESH_COOKIE) as ws:
        recv(ws)
        play(ws, OPEN, REFRESH, U("token_refresh_confirmed"), CLOSE)
        silent(ws)


def plan(first, second, status="in_progress"):
    return "<plan>" + json.dumps({"tasks": [
        {"task": "add 2 and 3", "additionalInfo": "", "status": first, "agent": MATH},
        {"task": "multiply 5 by 4", "additionalInfo": "", "status": second, "agent": CALC},
    ], "approval": False, "status": status, "awaitingInput": False}) + "</plan>"


UNTIL_SECOND_SIGN_IN = [
    U("add 2 and 3, then multiply by 4"), OPEN, AUTH, CLOSE, U("authentication_confirmed"), OPEN,
    plan("in_progress", "pending"), "sum is 5", plan("completed", "pending"), CLOSE,
    OPEN, AUTH_CALC, CLOSE,
]


@pytest.mark.parametrize("answer,after", [
    ("authentication_confirmed", [
        OPEN, plan("completed", "in_progress"), "product is 20", plan("completed", "completed", "completed"), CLOSE,
        OPEN, "The final result is 20.", CLOSE]),
    ("authentication_canceled", []),
    ("hello", [OPEN, FAILED, CLOSE]),
], ids=["confirmed", "canceled", "other"])
def test_plan_with_two_sign_ins(env, monkeypatch, answer, after):
    env([AIMessage(content="", tool_calls=[{"id": "p", "name": "Plan", "args": {"subtasks": [
        {"task": "add 2 and 3", "agent": MATH}, {"task": "multiply 5 by 4", "agent": CALC}]}}]),
        *(AIMessage(content=c) for c in ("sum is 5", "yes", "product is 20", "yes", "The final result is 20."))])
    monkeypatch.setenv("PLAN_ENABLED", "true")
    with connect() as ws:
        recv(ws)
        play(ws, *UNTIL_SECOND_SIGN_IN, U(answer), *after)
        silent(ws)
