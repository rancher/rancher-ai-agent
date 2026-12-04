"""Unit tests for the CIBA approval of AITask write steps (app/services/aitask_approval.py)."""

import asyncio
import json
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from langgraph.store.memory import InMemoryStore

from app.services import aitask_approval, aitask_runner, ciba

NS = "cattle-ai-agent-system"
SPEC = {"taskDefinitionRef": "daily", "prompt": "p", "ciba": {"approver": "u-abc", "scopes": ["read", "write"]}}
PLAN = '<confirmation-response>{"type": "patch", "resource": {"kind": "Deployment", "namespace": "default", "name": "web"}}</confirmation-response>'


def _record(validation_id: str) -> dict:
    record = aitask_runner.new_record("daily-1", SPEC)
    record["pendingValidation"] = {"id": validation_id, "message": PLAN, "requestedAt": "t0"}
    return record


@pytest.fixture
def start_request():
    with patch.object(aitask_approval.ciba, "start_request", AsyncMock(
        return_value=ciba.CibaRequest(auth_req_id="ciba-7.secret", expires_in=600, interval=5),
    )) as m:
        yield m


@pytest.fixture
def wait_for_token():
    """The poller's wait: blocks until the test resolves the future."""
    future_holder = {}

    async def wait(auth_req_id, interval, deadline, wake=None):
        loop = asyncio.get_running_loop()
        future_holder["future"] = future_holder.get("future") or loop.create_future()
        return await future_holder["future"]

    with patch.object(aitask_approval.ciba, "wait_for_token", side_effect=wait) as m:
        m.holder = future_holder
        yield m


@pytest.fixture
def continue_task():
    async def resume(store, llm, namespace, name, uid, spec, record, answer, stream=None, token=None):
        record = dict(record, pendingValidation=None, phase="Succeeded")
        return record
    with patch.object(aitask_approval, "continue_task", AsyncMock(side_effect=resume)) as m:
        yield m


@pytest.fixture
def status_patches():
    with patch.object(aitask_approval, "patch_task_status", AsyncMock()) as m:
        yield m


async def _settle(wait_for_token, value=None, exc=None):
    while "future" not in wait_for_token.holder:
        await asyncio.sleep(0)
    future = wait_for_token.holder["future"]
    if exc:
        future.set_exception(exc)
    else:
        future.set_result(value)
    for _ in range(20):
        await asyncio.sleep(0)


async def _paused(store, start_request):
    validation_id = str(uuid4())
    record = await aitask_approval.request_step_approval(store, "llm", NS, "daily-1", "uid-1", SPEC, _record(validation_id))
    await store.aput(("aitasks",), "uid-1", record)
    return record


def test_step_binding_message():
    message = aitask_approval.step_binding_message("daily-1", PLAN)
    assert message == "patch Deployment default/web (AITask daily-1)"
    external = '<confirmation-response>' + json.dumps({"type": "external", "name": "scale", "args": {"namespace": "ns", "name": "web"}}) + '</confirmation-response>'
    assert aitask_approval.step_binding_message("t", external) == "scale ns/web (AITask t)"
    assert aitask_approval.step_binding_message("t", "garbage") == "run a write action (AITask t)"


@pytest.mark.asyncio
async def test_request_step_approval(start_request, wait_for_token, continue_task):
    store = InMemoryStore()
    record = await _paused(store, start_request)

    login_hint, scopes, message = start_request.call_args.args
    assert (login_hint, scopes) == ("u-abc", ["read", "write"])
    assert "Deployment default/web" in message
    assert record["pendingValidation"]["ciba"]["requestId"] == "ciba-7"
    assert record["pendingValidation"]["ciba"]["approver"] == "u-abc"
    # The secret part of auth_req_id is never stored.
    assert "secret" not in json.dumps(record)
    assert aitask_runner.status_patch(record)["approval"]["requestID"] == "ciba-7"
    aitask_approval.cancel_all()


@pytest.mark.asyncio
async def test_request_failure_fails_task(start_request):
    start_request.side_effect = ciba.CibaError("too many pending requests")
    record = await aitask_approval.request_step_approval(InMemoryStore(), "llm", NS, "daily-1", "uid-1", SPEC, _record("v"))
    assert record["phase"] == "Failed"
    assert "too many pending requests" in record["error"]


@pytest.mark.asyncio
async def test_approved_resumes_with_agent_token(start_request, wait_for_token, continue_task):
    store = InMemoryStore()
    record = await _paused(store, start_request)

    await _settle(wait_for_token, ciba.TokenResponse(access_token="agent-tok", expires_in=900))

    continue_task.assert_awaited_once()
    args, kwargs = continue_task.call_args.args, continue_task.call_args.kwargs
    answer = args[7]
    assert answer["response"] == "yes"
    assert answer["userId"] == "u-abc"
    assert answer["via"] == "ciba"
    assert answer["validationId"] == record["pendingValidation"]["id"]
    assert kwargs["token"] == "agent-tok"


@pytest.mark.asyncio
async def test_denied_resumes_with_no(start_request, wait_for_token, continue_task):
    store = InMemoryStore()
    await _paused(store, start_request)

    await _settle(wait_for_token, exc=ciba.CibaDenied("no"))

    assert continue_task.call_args.args[7]["response"] == "no"
    assert continue_task.call_args.kwargs["token"] is None


@pytest.mark.asyncio
async def test_expired_fails_task(start_request, wait_for_token, continue_task, status_patches):
    store = InMemoryStore()
    await _paused(store, start_request)

    await _settle(wait_for_token, exc=ciba.CibaExpired("expired"))

    continue_task.assert_not_called()
    stored = (await store.aget(("aitasks",), "uid-1")).value
    assert stored["phase"] == "Failed"
    assert "u-abc" in stored["error"]
    assert status_patches.call_args.args[2]["phase"] == "Failed"


@pytest.mark.asyncio
async def test_chat_decision_resumes_in_chat(start_request, wait_for_token, continue_task):
    store = InMemoryStore()
    record = await _paused(store, start_request)
    stream = AsyncMock()

    async def decided(token, request_id, approve):
        assert (token, request_id, approve) == ("user-tok", "ciba-7", True)
        asyncio.get_running_loop().call_soon(
            wait_for_token.holder["future"].set_result, ciba.TokenResponse(access_token="agent-tok", expires_in=900),
        )

    while "future" not in wait_for_token.holder:
        await asyncio.sleep(0)
    with patch.object(aitask_approval.ciba, "decide", AsyncMock(side_effect=decided)):
        result = await aitask_approval.answer_from_chat("user-tok", record["pendingValidation"], True, store, "chat-llm", stream)

    assert result["phase"] == "Succeeded"
    continue_task.assert_awaited_once()
    args, kwargs = continue_task.call_args.args, continue_task.call_args.kwargs
    assert args[1] == "chat-llm"
    assert args[8] is stream
    assert kwargs["token"] == "agent-tok"


@pytest.mark.asyncio
async def test_chat_decision_not_approver(start_request, wait_for_token, continue_task):
    store = InMemoryStore()
    record = await _paused(store, start_request)

    with patch.object(aitask_approval.ciba, "decide", AsyncMock(side_effect=ciba.CibaNotFound("not yours"))):
        with pytest.raises(ciba.CibaNotFound):
            await aitask_approval.answer_from_chat("other-tok", record["pendingValidation"], True, store, "llm", AsyncMock())

    # The poller still owns the approval: the approver can decide later.
    await _settle(wait_for_token, ciba.TokenResponse(access_token="agent-tok", expires_in=900))
    continue_task.assert_awaited_once()
    assert continue_task.call_args.args[8] is None


@pytest.mark.asyncio
async def test_chat_decision_after_poller_finished(start_request, wait_for_token, continue_task):
    store = InMemoryStore()
    record = await _paused(store, start_request)
    await _settle(wait_for_token, ciba.TokenResponse(access_token="agent-tok", expires_in=900))

    with pytest.raises(aitask_approval.ApprovalNotPending):
        await aitask_approval.answer_from_chat("user-tok", record["pendingValidation"], True, store, "llm", AsyncMock())
    continue_task.assert_awaited_once()


@pytest.mark.asyncio
async def test_decide_requires_ciba_request():
    with pytest.raises(ciba.CibaError):
        await aitask_approval.decide("tok", {"id": "v"}, True)
