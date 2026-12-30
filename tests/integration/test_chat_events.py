"""Integration tests for the Chat Events: the exact frames of whole conversations, in every mode."""

import asyncio
import json
import re
import time
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from app.main import app
from app.services.agent.loader import AgentConfig, AuthenticationType
from app.services.llm import LLMManager
from app.services.memory import MemoryManager
from app.services.oauth2.cookies import get_oauth_cookie_names
from app.services.oauth2.store import oauth_store
from app.services.ui_tools.models import UITool, UIToolSchema, UIToolsConfig, UIToolsConfigData
from tests.integration.common import chat_events, setup_agent_environment, start_mock_mcp_servers
from tests.integration.test_token_usage import FakeUsageChatModel, _usage

RANCHER_PORT = 8009
FLEET_PORT = 8010
UNREACHABLE_PORT = 8011
OAUTH2_PORT = 8012

CHAT_ID = "chat"

# The three setups in which one agent answers without supervisor, then the other two modes.
DIRECT_MODES = ["only-agent", "only-reachable-agent", "picked-agent"]
MODES = [*DIRECT_MODES, "supervisor", "planner"]

MCP_RESPONSE = '<mcp-response>[{"kind": "Pod", "name": "nginx"}]</mcp-response>'
CONFIRMATION = '<confirmation-response>{"type": "external", "name": "scale", "args": {"replicas": 2}}</confirmation-response>'
UI_TOOLS = '<ui-tools>[{"toolName": "show-yaml", "input": {}}]</ui-tools>'
NO_UI_TOOLS = "<ui-tools>[]</ui-tools>"
AUTHENTICATION = '<authentication>{"type": "oauth2", "url": "https://idp.example/authorize", "agent": "fleet"}</authentication>'
LLM_FAILS = "raise an error"
LLM_HANGS = "There is"

client = TestClient(app)


def listPods() -> str:
    """List the pods"""
    return json.dumps({"llm": "one pod", "uiContext": [{"kind": "Pod", "name": "nginx"}]})


def slow() -> str:
    """Takes longer than the test"""
    time.sleep(3)
    return "done"


def broken() -> str:
    """Always fails"""
    raise ValueError("broken")


def scale(replicas: int) -> str:
    """Scale a deployment"""
    return "scaled"


def label() -> str:
    """Label a resource"""
    return "labelled"


def labelPlan() -> str:
    """Plan of label"""
    return json.dumps({"type": "no_changes", "message": "already labelled"})


@pytest.fixture(scope="module", autouse=True)
def mock_mcp_servers():
    processes = start_mock_mcp_servers({
        RANCHER_PORT: ("mock-events-1", [listPods, slow, broken, scale, label, labelPlan]),
        FLEET_PORT: ("mock-events-2", [listPods]),
        OAUTH2_PORT: ("mock-events-3", [listPods], True),
    })
    yield
    for process in processes:
        process.terminate()


class FakeModel(FakeUsageChatModel):
    """Fake model that sends the parts of an answer between "|" as chunks.

    It raises instead of answering ``LLM_FAILS``, and hangs after an answer whose last chunk is ``LLM_HANGS``.
    """

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        if self.responses[self.i].content == LLM_FAILS:
            self.i += 1
            raise RuntimeError("boom")
        *parts, last = self.responses[self.i].content.split("|")
        for part in parts:
            yield ChatGenerationChunk(message=AIMessageChunk(content=part))
        for chunk in super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs):
            chunk.message.content = last
            yield chunk
        if last == LLM_HANGS:
            time.sleep(3)


def _answer(content: str = "", *calls: tuple[str, dict], tokens: int | None = 110) -> AIMessage:
    return AIMessage(
        content=content,
        tool_calls=[{"id": f"{name}-{i}", "name": name, "args": args} for i, (name, args) in enumerate(calls)],
        usage_metadata=_usage(tokens - 10, 10) if tokens else None,
    )


def _plan(*subtasks: tuple[str, str]) -> AIMessage:
    return _answer("", ("Plan", {"subtasks": [
        {"task": task, "agent": agent, "additional_info": "details"} for task, agent in subtasks
    ]}))


def _delegated(mode: str, child_answers: list[AIMessage]) -> list[AIMessage]:
    """The LLM answers of a request "Q" that the agent rancher answers with ``child_answers``."""
    if mode == "supervisor":
        return [_answer("", ("rancher", {"query": "Q"})), *child_answers, _answer("Final answer.")]
    if mode == "planner":
        return [_plan(("Q", "rancher")), *child_answers, _answer("yes")]
    return child_answers


def _run(
    monkeypatch, mode: str, answers: list[AIMessage], prompts: list[str],
    ui_tools=False, messages=1, stop_at=None, new_request=None, sign_in=None,
):
    """Runs a chat and returns its frames in a short form (see ``_short``).

    ``messages`` is the number of <message> each prompt is answered with. The user stops
    the request when the start of a call of the tool ``stop_at``, or the text ``stop_at``, arrives,
    or sends the prompt ``new_request`` in place of the stop.
    With ``sign_in`` the agent fleet needs OAuth2, and ``sign_in`` is the user's answer.
    """
    def config(name: str, port: int) -> AgentConfig:
        return AgentConfig(
            name=name, displayName=name.title(), description=name, system_prompt=name,
            mcp_url=f"http://localhost:{port}/mcp", authentication=AuthenticationType.NONE,
            human_validation_tools=["scale", "label"],
        )

    configs = [config("rancher", RANCHER_PORT)]
    if mode != "only-agent":
        configs.append(config("fleet", UNREACHABLE_PORT if mode == "only-reachable-agent" else FLEET_PORT))
    if sign_in:
        configs[1].mcp_url = f"http://localhost:{OAUTH2_PORT}/mcp"
        configs[1].authentication = AuthenticationType.OAUTH2
        _fake_oauth2(monkeypatch, confirmed=sign_in == "authentication_confirmed")
    setup_agent_environment(monkeypatch, configs)
    # The real one, with one checkpointer for the whole chat: _history reads it.
    app.memory_manager = MemoryManager()
    asyncio.run(app.memory_manager.initialize())
    monkeypatch.setenv("PLAN_ENABLED", "true" if mode == "planner" else "false")
    monkeypatch.setenv("PLAN_APPROVAL_ENABLED", "false")
    show_yaml = UITool(
        name="show-yaml", description="", prompt="", category="viewer", metadata={}, enabled=True,
        schema=UIToolSchema(type="object", properties={}, required=[]),
    )
    monkeypatch.setattr(
        "app.services.ui_tools.selector.load_ui_tools_from_configmap",
        lambda *args, **kwargs: UIToolsConfigData(
            tools=[show_yaml], config=UIToolsConfig(enabled=True, max_tools=5, system_prompt="")
        ),
    )
    monkeypatch.setattr(LLMManager, "_instance", FakeModel(responses=answers))

    def request(prompt: str) -> str:
        body = {"prompt": prompt}
        if mode == "picked-agent" and prompt not in ("yes", "no"):
            body["agent"] = "rancher"
        if ui_tools:
            body["tools"] = {"name": "default", "tools": ["show-yaml"]}
        return json.dumps(body)

    frames = []
    with client.websocket_connect(f"/v1/ws/messages/{CHAT_ID}") as websocket:
        websocket.receive_text()
        for prompt in prompts:
            websocket.send_text(request(prompt))
            closed = 0
            while closed < messages:
                frame = websocket.receive_text()
                frames.append(frame)
                closed += frame == "</message>"
                if sign_in and frame.startswith("<authentication>"):
                    websocket.send_text(sign_in)
                if stop_at and (frame == stop_at or (
                    frame.startswith("<processing-subagent-start>") and f'"tool": "{stop_at}"' in frame
                )):
                    websocket.send_text(
                        request(new_request) if new_request else json.dumps({"prompt": "", "tags": ["stop"]})
                    )
    return _short(frames)


def _fake_oauth2(monkeypatch, confirmed: bool):
    """The sign-in of the agent fleet: its token is there only when the user confirms."""
    monkeypatch.delenv("RANCHER_API_TOKEN", raising=False)
    manager = MagicMock()
    manager.get_client.return_value.create_authorization_url = AsyncMock(
        return_value={"state": "state", "url": "https://idp.example/authorize", "code_verifier": "verifier"}
    )
    monkeypatch.setattr(
        "app.services.oauth2.handler.OAuthClientManager", MagicMock(get_instance=MagicMock(return_value=manager))
    )
    if confirmed:
        oauth_store.set_token(get_oauth_cookie_names("fleet")["access_token"], "token", "")


def _history() -> list[tuple]:
    """Checks that the chat has no Event stored and returns its rows as ``(role, message, stopped)``."""
    async def read():
        config = {"configurable": {"thread_id": CHAT_ID}}
        checkpoint = (await app.memory_manager.get_checkpointer().aget_tuple(config)).checkpoint
        rows = await app.memory_manager.fetch_messages(CHAT_ID, "test-user-id")
        return checkpoint["channel_values"]["messages_history"], rows

    stored, rows = asyncio.run(read())
    assert "processing-subagent" not in repr(stored)
    assert "processing-subagent" not in repr(rows)
    return [(row["role"], row["message"], row.get("stopped")) for row in rows]


def _short(frames: list[str]) -> list[str]:
    """Checks the fields of the Events and writes them as ``start e1 agent rancher Q`` and ``end e1 220``.

    ``e1``, ``e2``... are the ids in the order of their start. The other frames are unchanged.
    """
    started = {}
    short = []
    for frame in frames:
        events = chat_events(frame)
        if not events:
            short.append(frame)
            continue
        [(kind, event)] = events
        assert frame.startswith("<processing-subagent-") and frame.endswith(f"</processing-subagent-{kind}>")
        event_id = event["id"]
        if kind == "start":
            assert event_id not in started
            assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", event["startedAt"])
            started[event_id] = event
            extra = {"agent": "query", "tool": "tool"}.get(event["type"])
            optional = {"query"} if event["type"] == "agent" else set()
            required = {"id", "type", "name", "startedAt"} | ({"tool"} if event["type"] == "tool" else set())
            assert required <= set(event) <= required | optional
            words = ["start", f"e{len(started)}", event["type"], event["name"], event.get(extra)]
        else:
            duration, tokens = event.pop("durationMs"), event.pop("tokens", None)
            assert type(duration) is int and duration >= 0
            assert event == started[event_id]
            words = ["end", f"e{list(started).index(event_id) + 1}", tokens and str(tokens)]
        short.append(" ".join(word for word in words if word))
    return short


def _start(mode: str, event_id: str) -> str:
    return f"start {event_id} agent rancher" + ("" if mode in DIRECT_MODES else " Q")


def _message(mode: str, event_id: str, steps: list[str], text: str, tokens: str = "", ui: list[str] = ()) -> list[str]:
    """The frames of a request answered by rancher, at the places each mode has them (contract 3.1 - 3.3)."""
    start, end = _start(mode, event_id), f"end {event_id}{tokens}"
    if mode == "supervisor":
        return ["<message>", start, *steps, end, "Final answer.", *ui, "</message>"]
    if mode == "planner":
        return ["<message>", start, *steps, text, end, *ui, "</message>"]
    return ["<message>", start, *steps, text, *ui, end, "</message>"]


@pytest.mark.parametrize("mode", MODES)
def test_agent_tool_and_ui_tools(monkeypatch, mode):
    """Two requests in one chat: the tokens of the second do not include the first."""
    request = lambda: _delegated(mode, [_answer("", ("listPods", {})), _answer("There is one pod.")])
    frames = _run(
        monkeypatch, mode,
        [*request(), _answer("", ("show-yaml", {}), tokens=320), *request(), _answer("none", tokens=330)],
        ["Q", "Q"], ui_tools=True,
    )

    assert frames == [
        *_message(
            mode, "e1", ["start e2 tool rancher listPods", "end e2", MCP_RESPONSE], "There is one pod.", " 220",
            ui=["start e3 ui-tools", "<processing-ui-tools/>", UI_TOOLS, "end e3 320"],
        ),
        *_message(
            mode, "e4", ["start e5 tool rancher listPods", "end e5", MCP_RESPONSE], "There is one pod.", " 220",
            ui=["start e6 ui-tools", "<processing-ui-tools/>", NO_UI_TOOLS, "end e6 330"],
        ),
    ]


@pytest.mark.parametrize("mode", MODES)
def test_no_tokens_without_usage(monkeypatch, mode):
    answers = _delegated(mode, [_answer("Hello.", tokens=None)])
    frames = _run(monkeypatch, mode, [*answers, _answer("none", tokens=None)], ["Q"], ui_tools=True)

    assert frames == _message(
        mode, "e1", [], "Hello.", ui=["start e2 ui-tools", "<processing-ui-tools/>", NO_UI_TOOLS, "end e2"]
    )


@pytest.mark.parametrize("mode", MODES)
def test_ui_tools_choice_fails(monkeypatch, mode):
    answers = _delegated(mode, [_answer("Hello.")])
    frames = _run(monkeypatch, mode, [*answers, _answer(LLM_FAILS)], ["Q"], ui_tools=True)

    assert frames == _message(
        mode, "e1", [], "Hello.", " 110", ui=["start e2 ui-tools", "<processing-ui-tools/>", NO_UI_TOOLS, "end e2"]
    )


@pytest.mark.parametrize("mode", MODES)
def test_only_real_tool_calls_have_an_event(monkeypatch, mode):
    """A failing tool has an Event; a call with nothing to change, its plan and an unknown tool have none."""
    child = [_answer("", ("broken", {})), _answer("", ("label", {})), _answer("", ("ghost", {})), _answer("Done.")]
    frames = _run(monkeypatch, mode, _delegated(mode, child), ["Q"])

    assert frames == _message(mode, "e1", ["start e2 tool rancher broken", "end e2"], "Done.", " 440")


@pytest.mark.parametrize("answer", ["yes", "no"])
@pytest.mark.parametrize("mode", MODES)
def test_confirmation(monkeypatch, mode, answer):
    child = [_answer("", ("scale", {"replicas": 2}))] + ([_answer("Scaled.")] if answer == "yes" else [])
    frames = _run(monkeypatch, mode, _delegated(mode, child), ["Q", answer])

    pause = [CONFIRMATION, "end e1 110"] if mode in DIRECT_MODES else ["end e1 110", CONFIRMATION]
    resumed = ["end e2"]
    if answer == "yes":
        resumed = ["start e3 tool rancher scale", "end e3", "Scaled.", "end e2 110"]
        if mode == "supervisor":
            resumed.append("Final answer.")
    assert frames == [
        "<message>", _start(mode, "e1"), *pause, "</message>",
        "<message>", _start(mode, "e2"), *resumed, "</message>",
    ]


@pytest.mark.parametrize("mode", MODES)
def test_agent_fails(monkeypatch, mode):
    frames = _run(monkeypatch, mode, _delegated(mode, [_answer(LLM_FAILS)]), ["Q"])

    after_start = {
        "supervisor": ["end e1", "Final answer."],
        "planner": ["end e1", '<error>{"message": "boom"}</error>'],
    }.get(mode, ['<error>{"message": "boom"}</error>'])
    assert frames == ["<message>", _start(mode, "e1"), *after_start, "</message>"]


@pytest.mark.parametrize("mode", MODES)
def test_stop(monkeypatch, mode):
    frames = _run(monkeypatch, mode, _delegated(mode, [_answer("", ("slow", {}))]), ["Q"], stop_at="slow")

    assert frames[:3] == ["<message>", _start(mode, "e1"), "start e2 tool rancher slow"]
    reason = "planning-manual-stop" if mode == "planner" else "message-manual-stop"
    assert frames[-2:] == [f'<stop-message>{{"reason": "{reason}"}}</stop-message>', "</message>"]
    assert not [frame for frame in frames if frame.startswith("end")]


def test_plan_with_two_subtasks(monkeypatch):
    frames = _run(
        monkeypatch, "planner",
        [_plan(("T1", "rancher"), ("T2", "fleet")), _answer("Result 1."), _answer("yes"),
         _answer("Result 2."), _answer("yes"), _answer("Final answer.")],
        ["Q"], messages=3,
    )

    assert ["<plan>" if frame.startswith("<plan>") else frame for frame in frames] == [
        "<message>", "<plan>", "start e1 agent rancher T1", "Result 1.", "end e1 110", "<plan>", "</message>",
        "<message>", "<plan>", "start e2 agent fleet T2", "Result 2.", "end e2 110", "<plan>", "</message>",
        "<message>", "Final answer.", "</message>",
    ]


def test_agents_in_parallel(monkeypatch):
    frames = _run(
        monkeypatch, "supervisor",
        [_answer("", ("rancher", {"query": "Q1"}), ("fleet", {"query": "Q2"})),
         _answer("Result."), _answer("Result."), _answer("Final answer.")],
        ["Q"],
    )

    assert frames[:3] == ["<message>", "start e1 agent rancher Q1", "start e2 agent fleet Q2"]
    assert sorted(frames[3:5]) == ["end e1 110", "end e2 110"]
    assert frames[5:] == ["Final answer.", "</message>"]


@pytest.mark.parametrize("mode", MODES)
def test_events_are_not_in_the_history(monkeypatch, mode):
    answers = _delegated(mode, [_answer("", ("listPods", {})), _answer("There is one pod.")])
    frames = _run(monkeypatch, mode, [*answers, _answer("", ("show-yaml", {}))], ["Q"], ui_tools=True)

    assert [frame.split()[2] for frame in frames if frame.startswith("start")] == ["agent", "tool", "ui-tools"]
    # A plan with one task stores no MCP response.
    answer = {"supervisor": f"{MCP_RESPONSE}Final answer.", "planner": "There is one pod."}.get(
        mode, f"{MCP_RESPONSE}There is one pod."
    )
    assert _history() == [("user", "Q", None), ("agent", answer, None)]


def test_events_of_a_plan_are_not_in_the_history(monkeypatch):
    frames = _run(
        monkeypatch, "planner",
        [_plan(("T1", "rancher"), ("T2", "fleet")), _answer("", ("listPods", {})), _answer("Result 1."), _answer("yes"),
         _answer("Result 2."), _answer("yes"), _answer("Final answer."), _answer("", ("show-yaml", {}))],
        ["Q"], ui_tools=True, messages=3,
    )

    assert [frame.split()[2] for frame in frames if frame.startswith("start")] == ["agent", "tool", "agent", "ui-tools"]
    assert _history() == [("user", "Q", None), ("agent", "Final answer.", None)]


@pytest.mark.parametrize("mode", MODES)
def test_events_of_a_confirmation_are_not_in_the_history(monkeypatch, mode):
    child = [_answer("", ("scale", {"replicas": 2})), _answer("Scaled.")]
    frames = _run(monkeypatch, mode, _delegated(mode, child), ["Q", "yes"])

    assert "start e3 tool rancher scale" in frames
    # A plan with one task stores no confirmation.
    confirmation = [] if mode == "planner" else [("agent", CONFIRMATION, None)]
    answer = "Final answer." if mode == "supervisor" else "Scaled."
    assert _history() == [("user", "Q", None), *confirmation, ("agent", answer, None)]


@pytest.mark.parametrize("mode", MODES)
def test_events_of_a_stopped_request_are_not_in_the_history(monkeypatch, mode):
    child = [_answer("", ("listPods", {})), _answer("Result." if mode == "supervisor" else LLM_HANGS)]
    answers = _delegated(mode, child)
    if mode == "supervisor":
        answers[-1] = _answer(LLM_HANGS)
    frames = _run(monkeypatch, mode, answers, ["Q"], stop_at=LLM_HANGS)

    assert "end e2" in frames and LLM_HANGS in frames
    reason = "planning-manual-stop" if mode == "planner" else "message-manual-stop"
    assert _history() == [("user", "Q", None), ("agent", LLM_HANGS, None), ("agent", "", reason)]


@pytest.mark.parametrize("answer", ["authentication_confirmed", "authentication_canceled"])
def test_sign_in_during_a_supervisor_run(monkeypatch, answer):
    """The sign-in for the second agent keeps the message open."""
    frames = _run(
        monkeypatch, "supervisor",
        [_answer("", ("rancher", {"query": "Q1"})), _answer("", ("listPods", {})), _answer("Result 1."),
         _answer("", ("fleet", {"query": "Q2"})), _answer("Result 2."), _answer("Final answer.")],
        ["Q"], sign_in=answer,
    )

    after = ["start e3 agent fleet Q2", "end e3 110", "Final answer."] if answer == "authentication_confirmed" else []
    assert frames == [
        "<message>", "start e1 agent rancher Q1", "start e2 tool rancher listPods", "end e2", MCP_RESPONSE,
        "end e1 220", AUTHENTICATION, *after, "</message>",
    ]


@pytest.mark.parametrize("answer", [
    "<think>|Let me look.|</think>|One pod.",
    "<think>\nLet me| look.\n</think>\n\nOne| pod.",
    "<th|ink>Let me look.</thi|nk>One pod.",
    "<think>Let me look.</think>One pod.",
])
def test_thinking_is_streamed_as_the_model_sends_it(monkeypatch, answer):
    frames = _run(monkeypatch, "only-agent", [_answer(answer)], ["Q"])

    *steps, text = answer.split("|")
    assert frames == _message("only-agent", "e1", steps, text, " 110")
    assert _history() == [("user", "Q", None), ("agent", "One pod.", None)]


@pytest.mark.parametrize("mode", MODES)
def test_thinking_is_streamed_but_not_in_the_history(monkeypatch, mode):
    child = [
        _answer("<think>|The user wants the pods.| I will list them.|</think>", ("listPods", {})),
        _answer("<think>|There is only nginx.|</think>|There is| one pod."),
    ]
    answers = _delegated(mode, child)
    if mode == "supervisor":
        answers[0].content = "<think>|The rancher agent can do this.|</think>"
        answers[-1].content = "<think>|Now I can answer.|</think>|Final answer."
    frames = _run(monkeypatch, mode, [*answers, _answer("", ("show-yaml", {}), tokens=320)], ["Q"], ui_tools=True)

    tool = ["start e2 tool rancher listPods", "end e2", MCP_RESPONSE]
    ui = ["start e3 ui-tools", "<processing-ui-tools/>", UI_TOOLS, "end e3 320"]
    if mode == "supervisor":
        assert frames == [
            "<message>", "<think>", "The rancher agent can do this.", "</think>", _start(mode, "e1"), *tool, "end e1 220",
            "<think>", "Now I can answer.", "</think>", "Final answer.", *ui, "</message>",
        ]
    else:
        assert frames == _message(
            mode, "e1",
            ["<think>", "The user wants the pods.", " I will list them.", "</think>", *tool,
             "<think>", "There is only nginx.", "</think>", "There is"],
            " one pod.", " 220", ui=ui,
        )
    # A plan with one task stores no MCP response.
    answer = {"supervisor": f"{MCP_RESPONSE}Final answer.", "planner": "There is one pod."}.get(
        mode, f"{MCP_RESPONSE}There is one pod."
    )
    assert _history() == [("user", "Q", None), ("agent", answer, None)]


@pytest.mark.parametrize("mode", MODES)
def test_thinking_around_a_confirmation_is_not_in_the_history(monkeypatch, mode):
    child = [
        _answer("<think>|Scale it.|</think>", ("scale", {"replicas": 2})),
        _answer("<think>|It worked.|</think>|Scaled."),
    ]
    answers = _delegated(mode, child)
    if mode == "supervisor":
        answers[-1].content = "<think>|Now I can answer.|</think>|Final answer."
    frames = _run(monkeypatch, mode, answers, ["Q", "yes"])

    # An agent called by the supervisor is streamed only when it goes on after the confirmation.
    assert ("Scale it." in frames[:frames.index(CONFIRMATION)]) == (mode != "supervisor")
    assert "It worked." in frames[frames.index("start e3 tool rancher scale"):]
    # A plan with one task stores no confirmation.
    confirmation = [] if mode == "planner" else [("agent", CONFIRMATION, None)]
    answer = "Final answer." if mode == "supervisor" else "Scaled."
    assert _history() == [("user", "Q", None), *confirmation, ("agent", answer, None)]


@pytest.mark.parametrize("new_request", [None, "Q2"])
@pytest.mark.parametrize("mode", MODES)
def test_stop_while_thinking(monkeypatch, mode, new_request):
    thinking = _answer(f"<think>|{LLM_HANGS}")
    answers = [_plan(("Q", "rancher")), thinking] if mode == "planner" else [thinking]
    if new_request:
        answers += _delegated(mode, [_answer("Two.")])
    frames = _run(
        monkeypatch, mode, answers, ["Q"], stop_at=LLM_HANGS, new_request=new_request, messages=2 if new_request else 1
    )

    reason = "planning-manual-stop" if mode == "planner" else "message-manual-stop"
    if new_request:
        reason = "new-request"
    thoughts = frames.index("<think>")
    assert frames[thoughts:thoughts + 4] == [
        "<think>", LLM_HANGS, f'<stop-message>{{"reason": "{reason}"}}</stop-message>', "</message>"
    ]
    next_rows = [("user", "Q2", None), ("agent", "Final answer." if mode == "supervisor" else "Two.", None)]
    assert _history() == [("user", "Q", None), ("agent", "", reason), *(next_rows if new_request else [])]


def test_thinking_of_a_plan_is_not_in_the_history(monkeypatch):
    frames = _run(
        monkeypatch, "planner",
        [_plan(("T1", "rancher"), ("T2", "fleet")), _answer("<think>|One.|</think>|Result 1."), _answer("yes"),
         _answer("<think>|Two.|</think>|Result 2."), _answer("yes"), _answer("<think>|Combine.|</think>|Final answer.")],
        ["Q"], messages=3,
    )

    assert frames[-6:] == ["<message>", "<think>", "Combine.", "</think>", "Final answer.", "</message>"]
    assert _history() == [("user", "Q", None), ("agent", "Final answer.", None)]


def test_thinking_of_a_failed_plan_is_not_in_the_history(monkeypatch):
    _run(
        monkeypatch, "planner",
        [_plan(("T1", "rancher"), ("T2", "fleet")), _answer("<think>|No access.|</think>|I cannot."), _answer("no")],
        ["Q"],
    )

    failed = "Plan failed: The agent did not complete the task. Agent response: I cannot."
    assert _history() == [("user", "Q", None), ("agent", failed, None)]
