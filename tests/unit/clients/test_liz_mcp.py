import json

import pytest

from clients.mcp import liz_mcp


CONFIRMATION = json.dumps([{
    "type": "update",
    "payload": {"original": {}, "patch": [{"op": "replace", "path": "/spec/replicas", "value": 3}], "patched": {}},
    "resource": {"name": "web", "kind": "Deployment", "cluster": "local", "namespace": "demo"},
}])

PLAN_APPROVAL = json.dumps({
    "tasks": [
        {"task": "Create the 'test2' namespace in the local cluster.", "additionalInfo": "", "agent": "rancher", "status": "pending"},
        {"task": "Deploy nginx in the 'test2' namespace.", "additionalInfo": "2 replicas", "agent": "rancher", "status": "pending"},
    ],
    "approval": True,
    "status": "pending",
    "awaitingInput": False,
})


class FakeConn:
    """Stands in for a websockets sync connection: replays frames, then times out."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.sent = []
        self.closed = False

    def recv(self, timeout=None):
        if not self.frames:
            raise TimeoutError()
        return self.frames.pop(0)

    def send(self, data):
        self.sent.append(json.loads(data))

    def close(self):
        self.closed = True


def fake_connect(frames, meta=None):
    conns = []

    def _connect(chat_id=None):
        conn = FakeConn(frames)
        conns.append((chat_id, conn))
        return conn, meta if meta is not None else {"chatId": chat_id or "chat-1", "agents": []}

    return _connect, conns


def test_ws_url():
    assert liz_mcp.ws_url("https://rancher.example.com/") == "wss://rancher.example.com" + liz_mcp.PROXY_PATH
    assert liz_mcp.ws_url("http://r:8080", "abc").endswith("/proxy/v1/ws/messages/abc")
    assert liz_mcp.ws_url("http://r:8080").startswith("ws://r:8080/api/v1/")


def test_parse_turn_strips_tags_and_lists_agents():
    buf = ('<message><processing-subagent-start>{"name": "rancher"}</processing-subagent-start>'
           'Here are your clusters.<mcp-response>{"raw": "x"}</mcp-response>'
           '<processing-subagent-end>{"name": "rancher"}</processing-subagent-end></message>')
    turn = liz_mcp.parse_turn(buf)
    assert turn["text"] == "Here are your clusters."
    assert turn["agents"] == ["rancher"]
    assert turn["pending"] is None
    assert turn["errors"] == []


def test_parse_turn_confirmation():
    turn = liz_mcp.parse_turn(f"<message>I'll scale it.<confirmation-response>{CONFIRMATION}</confirmation-response></message>")
    assert turn["text"] == "I'll scale it."
    assert turn["pending"]["kind"] == "confirmation"
    assert "update: Deployment demo/web on cluster local" in turn["pending"]["summary"]
    assert "replace /spec/replicas = 3" in turn["pending"]["summary"]


def test_parse_turn_plan_approval():
    turn = liz_mcp.parse_turn(f"<message>Here is the plan.<plan>{PLAN_APPROVAL}</plan></message>")
    assert turn["pending"]["kind"] == "plan"
    assert "1. [rancher] Create the 'test2' namespace" in turn["pending"]["summary"]
    assert "(2 replicas)" in turn["pending"]["summary"]


def test_parse_turn_finished_plan_is_not_pending():
    done = json.loads(PLAN_APPROVAL)
    done.update(approval=False, status="completed")
    for t in done["tasks"]:
        t["status"] = "completed"
    turn = liz_mcp.parse_turn(f"<message>Done.<plan>{json.dumps(done)}</plan></message>")
    assert turn["pending"] is None
    assert "- completed" in turn["plan"]


def test_parse_turn_question():
    paused = json.loads(PLAN_APPROVAL)
    paused.update(approval=False, status="in_progress", awaitingInput=True)
    turn = liz_mcp.parse_turn(f"<message>Which image?<plan>{json.dumps(paused)}</plan></message>")
    assert turn["pending"]["kind"] == "question"
    assert "ask_liz" in liz_mcp.format_result("c", turn)


def test_parse_turn_errors():
    turn = liz_mcp.parse_turn('<message></message><error>{"message": "boom"}</error>')
    assert turn["errors"] == ["boom"]


def test_read_turn_continues_across_planner_messages():
    conn = FakeConn(["<message>", "step one", "</message>", "<message>", "step two", "</message>"])
    assert liz_mcp.read_turn(conn) == "<message>step one</message><message>step two</message>"


def test_read_turn_stops_on_chat_error():
    conn = FakeConn(['<chat-error>{"message": "no agent"}</chat-error>', "never read"])
    assert liz_mcp.read_turn(conn).endswith("</chat-error>")
    assert conn.frames == ["never read"]


def test_read_turn_times_out_without_answer(monkeypatch):
    monkeypatch.setattr(liz_mcp, "RECV_TIMEOUT_SECONDS", 1)
    with pytest.raises(liz_mcp.LizError):
        liz_mcp.read_turn(FakeConn(["<message>", "partial"]))


def test_ask_sends_prompt_and_agent():
    connect, conns = fake_connect(["<message>", "hello", "</message>"])
    text, is_error = liz_mcp.tool_ask({"prompt": "hi", "agent": "fleet"}, connect)
    assert not is_error
    assert text.startswith("chat_id: chat-1")
    assert conns[0][1].sent == [{"prompt": "hi", "agent": "fleet"}]
    assert conns[0][1].closed


@pytest.mark.parametrize("args,expected", [
    ({"chat_id": "c1", "approve": True}, "yes"),
    ({"chat_id": "c1", "approve": False}, "no"),
    ({"chat_id": "c1", "approve": False, "feedback": "use 3 replicas"}, "use 3 replicas"),
])
def test_confirm_answers(args, expected):
    connect, conns = fake_connect(["<message>", "ok", "</message>"])
    liz_mcp.tool_confirm(args, connect)
    assert conns[0][0] == "c1"
    assert conns[0][1].sent == [{"prompt": expected}]


def test_list_agents_marks_oauth():
    meta = {"chatId": "x", "agents": [
        {"name": "rancher", "status": "active"},
        {"name": "github", "status": "active", "description": "needs_oauth2"},
    ]}
    connect, _ = fake_connect([], meta)
    text, is_error = liz_mcp.tool_list_agents({}, connect)
    assert "- rancher (active)" in text
    assert "github (active) - needs an OAuth2 login" in text
    assert not is_error


def test_handle_initialize_and_tools_list():
    init = liz_mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                           "params": {"protocolVersion": "2025-06-18"}})
    assert init["result"]["protocolVersion"] == "2025-06-18"
    unknown = liz_mcp.handle({"jsonrpc": "2.0", "id": 2, "method": "initialize",
                              "params": {"protocolVersion": "1999-01-01"}})
    assert unknown["result"]["protocolVersion"] == liz_mcp.PROTOCOL_VERSIONS[0]
    tools = liz_mcp.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert [t["name"] for t in tools["result"]["tools"]] == ["list_liz_agents", "ask_liz", "confirm_liz"]
    assert liz_mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_handle_tool_errors_are_reported():
    def failing_connect(chat_id=None):
        raise liz_mcp.LizError("Rancher refused the connection: HTTP 401")

    resp = liz_mcp.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                           "params": {"name": "ask_liz", "arguments": {"prompt": "hi"}}}, failing_connect)
    assert resp["result"]["isError"] is True
    assert "HTTP 401" in resp["result"]["content"][0]["text"]
    bad = liz_mcp.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "nope"}})
    assert bad["error"]["code"] == -32602
