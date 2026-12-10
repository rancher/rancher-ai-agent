"""Unit tests for the AITask (propose, don't apply) path of the human_validation middleware."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain.messages import ToolMessage

from app.services.agent import aitask_proposals
from app.services.agent._constants import INTERRUPT_CANCEL_MESSAGE
from app.services.agent.middleware.human_validation import human_validation_middleware

TASK_ID = "aitask-uid-1"

_UPDATE = {
    "type": "update",
    "resource": {"kind": "Deployment", "namespace": "default", "name": "web"},
    "payload": {"original": {"replicas": 1}, "patched": {"replicas": 2}},
}

_FAILURE_WORDS = ("failed", "error", "blocked", "not executed")


@pytest.fixture(autouse=True)
def _reset():
    aitask_proposals.pop(TASK_ID)
    yield
    aitask_proposals.pop(TASK_ID)


def _config(aitask=True):
    configurable = {"thread_id": f"{TASK_ID}::child::rancher", "request_metadata": {}}
    if aitask:
        configurable.update(aitask=True, aitask_id=TASK_ID)
    return {"configurable": configurable}


def _request(args=None, call_id="call-1"):
    request = MagicMock()
    request.state = {"selected_agent": {}}
    request.tool_call = {"name": "patchResource", "args": args or {"name": "web", "namespace": "default"}, "id": call_id}
    return request


def _message(data=_UPDATE):
    return f"<confirmation-response>{json.dumps(data)}</confirmation-response>"


def _agent_config():
    cfg = MagicMock(human_validation_tools=["patchResource"])
    cfg.name = "rancher"
    return cfg


async def _call(request, config=None, message=None, handler=None):
    handler = handler or AsyncMock(return_value=ToolMessage(content="applied", tool_call_id="call-1"))
    with patch("app.services.agent.middleware.human_validation.get_config", return_value=config or _config()), \
         patch("app.services.agent.middleware.human_validation._should_interrupt",
               new_callable=AsyncMock, return_value=message or _message()), \
         patch("app.services.agent.middleware.human_validation.langgraph.types.interrupt") as interrupt, \
         patch("app.services.agent.middleware.human_validation._dispatch_ui_tools"):
        result = await human_validation_middleware({}, _agent_config()).awrap_tool_call(request, handler)
    return result, handler, interrupt


@pytest.mark.asyncio
async def test_aitask_records_proposal_without_running_the_tool():
    result, handler, interrupt = await _call(_request())

    handler.assert_not_called()
    interrupt.assert_not_called()
    assert isinstance(result, ToolMessage)
    assert result.status == "success"
    assert result.content.startswith("PROPOSAL RECORDED (success)")
    assert '"replicas": 2' in result.content
    assert result.content != INTERRUPT_CANCEL_MESSAGE
    assert result.additional_kwargs["aitask_proposal"] is True

    proposals = aitask_proposals.pop(TASK_ID)
    assert len(proposals) == 1
    assert proposals[0]["tool"] == "patchResource"
    assert proposals[0]["agent"] == "rancher"
    assert proposals[0]["preview"] == _UPDATE
    assert proposals[0]["args"] == {"name": "web", "namespace": "default"}
    assert proposals[0]["proposedAt"]


@pytest.mark.asyncio
async def test_outside_aitask_it_still_interrupts():
    _, handler, interrupt = await _call(_request(), config=_config(aitask=False))

    interrupt.assert_called_once()
    assert aitask_proposals.pop(TASK_ID) == []


@pytest.mark.asyncio
async def test_same_target_replaces_the_proposal():
    await _call(_request())
    patched = {**_UPDATE, "payload": {"original": {"replicas": 1}, "patched": {"replicas": 3}}}
    result, _, _ = await _call(_request(call_id="call-2"), message=_message(patched))

    assert result.content.startswith("PROPOSAL ALREADY RECORDED (success)")
    assert "write the report" in result.content
    proposals = aitask_proposals.pop(TASK_ID)
    assert len(proposals) == 1
    assert proposals[0]["preview"]["payload"]["patched"] == {"replicas": 3}


@pytest.mark.asyncio
async def test_external_payload_target_comes_from_args():
    external = {"type": "external", "name": "patchResource", "args": {"name": "web"}}
    await _call(_request({"name": "web"}), message=_message(external))
    await _call(_request({"name": "api"}), message=_message({**external, "args": {"name": "api"}}))

    assert [p["args"]["name"] for p in aitask_proposals.pop(TASK_ID)] == ["web", "api"]


@pytest.mark.asyncio
async def test_limit_stops_recording(monkeypatch):
    monkeypatch.setenv("AITASK_MAX_PROPOSALS", "2")
    for name in ("a", "b"):
        target = {**_UPDATE, "resource": {**_UPDATE["resource"], "name": name}}
        await _call(_request({"name": name}), message=_message(target))
    target = {**_UPDATE, "resource": {**_UPDATE["resource"], "name": "c"}}
    result, handler, _ = await _call(_request({"name": "c"}), message=_message(target))

    handler.assert_not_called()
    assert result.content.startswith("PROPOSAL LIMIT REACHED")
    assert "write the final report now" in result.content
    assert result.additional_kwargs["aitask_proposal"] is False
    assert [p["args"]["name"] for p in aitask_proposals.pop(TASK_ID)] == ["a", "b"]


@pytest.mark.asyncio
async def test_proposal_texts_never_read_as_failures(monkeypatch):
    monkeypatch.setenv("AITASK_MAX_PROPOSALS", "2")
    contents = [
        (await _call(_request()))[0].content,                       # recorded
        (await _call(_request(call_id="call-2")))[0].content,       # already recorded
    ]
    other = {**_UPDATE, "resource": {**_UPDATE["resource"], "name": "api"}}
    contents.append((await _call(_request({"name": "api"}), message=_message(other)))[0].content)  # limit

    for content in contents:
        instructions = content.split("Proposed change:")[0].lower()
        assert not any(word in instructions for word in _FAILURE_WORDS), content


def test_proposals_are_kept_per_task():
    aitask_proposals.record(TASK_ID, {"tool": "t", "args": {"name": "a"}})
    aitask_proposals.record("aitask-other", {"tool": "t", "args": {"name": "a"}})

    assert len(aitask_proposals.pop(TASK_ID)) == 1
    assert len(aitask_proposals.pop("aitask-other")) == 1
    assert aitask_proposals.pop(TASK_ID) == []
