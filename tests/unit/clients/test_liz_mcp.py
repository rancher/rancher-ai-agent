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

    def __init__(self, frames, idle=None):
        self.frames = list(frames)
        self.sent = []
        self.closed = False
        self.idle = idle  # optional callback run when there are no frames left (to move a fake clock)

    def recv(self, timeout=None):
        if not self.frames:
            if self.idle:
                self.idle(timeout)
            raise TimeoutError()
        return self.frames.pop(0)

    def send(self, data):
        self.sent.append(json.loads(data))

    def close(self):
        self.closed = True


def fake_connect(frames, meta=None, idle=None):
    conns = []

    def _connect(chat_id=None):
        conn = FakeConn(frames, idle)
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


@pytest.fixture(autouse=True)
def no_grace_wait(monkeypatch):
    # end-of-turn grace period is real time; tests do not need to wait for it
    monkeypatch.setattr(liz_mcp, "END_GRACE_SECONDS", 0)


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds or 0.1


@pytest.fixture
def clock(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(liz_mcp.time, "monotonic", c.monotonic)
    return c


def test_read_turn_continues_across_planner_messages(clock):
    conn = FakeConn(["<message>", "step one", "</message>", "<message>", "step two", "</message>"], clock.advance)
    assert liz_mcp.read_turn(conn) == ("<message>step one</message><message>step two</message>", True)


def test_read_turn_stops_on_chat_error(clock):
    conn = FakeConn(['<chat-error>{"message": "no agent"}</chat-error>', "never read"], clock.advance)
    stream, finished = liz_mcp.read_turn(conn)
    assert stream.endswith("</chat-error>") and finished
    assert conn.frames == ["never read"]


def test_read_turn_returns_partial_answer_at_deadline(clock, monkeypatch):
    monkeypatch.setenv("LIZ_MCP_TIMEOUT", "60")
    notes = []
    stream, finished = liz_mcp.read_turn(FakeConn(["<message>", "partial"], clock.advance), notes.append)
    assert (stream, finished) == ("<message>partial", False)
    assert any("still working" in n for n in notes)


def test_read_turn_reports_progress(clock):
    frames = ['<message><processing-subagent-start>{"name": "provisioning"}</processing-subagent-start>',
              '<mcp-response>[{"kind": "Cluster", "name": "altra-runai"}]</mcp-response>', "done", "</message>"]
    notes = []
    liz_mcp.read_turn(FakeConn(frames, clock.advance), notes.append)
    assert notes[:2] == ["Liz: asking its provisioning agent", "Liz: read Cluster altra-runai"]


def test_partial_result_is_an_error_with_explanation(clock, monkeypatch):
    monkeypatch.setenv("LIZ_MCP_TIMEOUT", "30")
    connect, _ = fake_connect(["<message>", "half an answer"], idle=clock.advance)
    text, is_error = liz_mcp.tool_ask({"prompt": "slow"}, connect)
    assert is_error
    assert "half an answer" in text and "did not finish within 30 s" in text


def test_progress_notifications_need_a_token():
    sent = []

    def connect(chat_id=None):
        conn = FakeConn(['<message><processing-subagent-start>{"name": "rancher"}</processing-subagent-start>ok</message>'])
        return conn, {"chatId": "c"}

    call = {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": "ask_liz", "arguments": {"prompt": "hi"}, "_meta": {"progressToken": "t1"}}}
    resp = liz_mcp.handle(call, connect, sent.append)
    assert resp["result"]["isError"] is False
    assert sent[0]["method"] == "notifications/progress"
    assert sent[0]["params"]["progressToken"] == "t1"
    assert sent[0]["params"]["message"] == "Liz: asking its rancher agent"
    del call["params"]["_meta"]
    sent.clear()
    liz_mcp.handle(call, connect, sent.append)
    assert sent == []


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


def test_progress_file(tmp_path, monkeypatch):
    log = tmp_path / "progress.log"
    monkeypatch.setenv("LIZ_MCP_PROGRESS_FILE", str(log))

    def connect(chat_id=None):
        return FakeConn(['<message><processing-subagent-start>{"name": "fleet"}</processing-subagent-start>ok</message>']), {}

    liz_mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "ask_liz", "arguments": {"prompt": "hi"}}}, connect, lambda m: None)
    assert "Liz: asking its fleet agent" in log.read_text()
