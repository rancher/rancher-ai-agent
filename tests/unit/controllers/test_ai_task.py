"""Unit tests for the AITask kopf controller."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore

from app.controllers import ai_task
from app.services import aitask_approval, aitask_grant, aitask_runner
from app.services.agent.loader import AuthenticationType


def _cfg(name="rancher", auth=AuthenticationType.RANCHER):
    return SimpleNamespace(name=name, authentication=auth)


def _patch():
    p = MagicMock()
    p.status = {}
    return p


CIBA = {"approver": "u-abc", "scopes": ["read"]}
SPEC = {"taskDefinitionRef": "daily", "prompt": "check clusters", "agents": [], "ciba": CIBA}


@pytest.fixture(autouse=True)
def run_token():
    """Task runs get an agent token of their definition's CIBA grant."""
    with patch.object(aitask_grant, "run_token", AsyncMock(return_value="agent-token")) as m, \
         patch.object(aitask_runner, "rbac_enabled", return_value=False):
        yield m


@pytest.fixture(autouse=True)
def step_approval():
    """Pauses ask the approver with CIBA (the request itself is tested in test_aitask_approval)."""
    async def requested(store_, llm, namespace, name, uid, spec, record):
        return record
    with patch.object(aitask_approval, "request_step_approval", AsyncMock(side_effect=requested)) as m:
        yield m


@pytest.fixture
def store():
    s = InMemoryStore()
    with patch.object(ai_task, "_store", s):
        yield s


@pytest.fixture
def status_patches():
    """Status patches made with the agent service account (resume path)."""
    calls = []

    async def record(namespace, name, status):
        calls.append(status)

    with patch.object(aitask_runner, "patch_task_status", side_effect=record):
        yield calls


def _interrupt(message="<confirmation-response>{}</confirmation-response>", id="int-1"):
    return SimpleNamespace(value={"message": message}, id=id)


def _graph(output="All good\nRESULT: Healthy", interrupts=()):
    graph = MagicMock()
    graph.ainvoke = AsyncMock(return_value={"messages": [AIMessage(content=output)]})
    graph.aget_state = AsyncMock(return_value=SimpleNamespace(interrupts=list(interrupts)))
    return graph


async def _run(graph, configs, store, spec=None, status=None):
    patch_obj = _patch()
    spec = spec or dict(SPEC)
    with patch.object(aitask_runner, "load_agent_configs", return_value=configs), \
         patch.object(aitask_runner, "build_agent_from_configs", AsyncMock(return_value=(graph, [{"name": c.name} for c in configs]))) as build, \
         patch.object(ai_task.LLMManager, "get_instance", return_value=MagicMock()):
        await ai_task.run_ai_task(spec=spec, status=status, name="t1", namespace="ns", uid="uid-1",
                                  logger=MagicMock(), patch=patch_obj)
    item = await store.aget(ai_task.AITASK_STORE_NAMESPACE, "uid-1")
    return patch_obj.status, (item.value if item else None), build


@pytest.mark.asyncio
async def test_success_stores_output_and_result(store):
    graph = _graph()
    status, stored, build = await _run(graph, [_cfg("a"), _cfg("b")], store)

    assert status["phase"] == "Succeeded"
    assert status["result"] == "Healthy"
    assert stored["output"] == "All good\nRESULT: Healthy"
    assert stored["phase"] == "Succeeded"
    assert stored["error"] is None
    assert build.call_args.kwargs["allow_planner"] is False
    configurable = graph.ainvoke.call_args.args[1]["configurable"]
    assert configurable["aitask"] is True
    assert "agent" not in configurable  # supervisor run


@pytest.mark.asyncio
async def test_single_agent_sets_agent_in_config(store):
    graph = _graph()
    await _run(graph, [_cfg("rancher")], store)
    assert graph.ainvoke.call_args.args[1]["configurable"]["agent"] == "rancher"


@pytest.mark.asyncio
async def test_interrupt_pauses_task_for_validation(store):
    status, stored, _ = await _run(_graph(interrupts=[_interrupt()]), [_cfg()], store)

    assert status["phase"] == "Running"
    assert status["pendingValidation"] is True
    assert "completionTime" not in status
    assert "result" not in status
    assert stored["phase"] == "Running"
    assert stored["error"] is None
    assert stored["output"] is None
    pending = stored["pendingValidation"]
    assert pending["message"] == "<confirmation-response>{}</confirmation-response>"
    assert pending["interruptId"] == "int-1"
    assert pending["id"]


@pytest.mark.asyncio
async def test_pending_task_fails_on_restart(store):
    graph = _graph()
    pending = {"id": "v1", "message": "m", "requestedAt": "t"}
    await store.aput(ai_task.AITASK_STORE_NAMESPACE, "uid-1", {
        **aitask_runner.new_record("t1", {"prompt": "check clusters"}), "pendingValidation": pending,
    })

    status, stored, _ = await _run(graph, [_cfg()], store, status={"phase": "Running", "pendingValidation": True})

    graph.ainvoke.assert_not_called()
    assert status["phase"] == "Failed"
    assert status["pendingValidation"] is False
    assert stored["error"] == aitask_runner.LOST_RUN_ERROR
    assert stored["pendingValidation"] is None


@pytest.mark.asyncio
async def test_no_usable_agents_fails_task(store):
    status, stored, _ = await _run(_graph(), [_cfg(auth=AuthenticationType.OAUTH2)], store)

    assert status["phase"] == "Failed"
    assert "No usable agents" in stored["error"]
    assert stored["completionTime"]


@pytest.mark.asyncio
async def test_finished_task_is_not_rerun(store):
    graph = _graph()
    status, stored, _ = await _run(graph, [_cfg()], store, status={"phase": "Succeeded"})

    graph.ainvoke.assert_not_called()
    assert status == {}
    assert stored is None


@pytest.mark.parametrize("output,expected", [
    ("report\nRESULT: Warning", "Warning"),
    ("report\n**RESULT:** Critical\n\n", "Critical"),
    ("report\nresult: healthy", "Healthy"),
    ("RESULT: Healthy\nmore text after", None),
    ("no verdict", None),
    ("", None),
])
def test_parse_result(output, expected):
    assert ai_task.parse_result(output) == expected


@pytest.mark.asyncio
async def test_startup_uses_sqlite_store_and_cleanup_closes_it(tmp_path, monkeypatch):
    from langgraph.store.sqlite.aio import AsyncSqliteStore

    monkeypatch.setenv("DB_ENABLED", "false")
    monkeypatch.setenv("SQLITE_ENABLED", "true")
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "store.db"))

    await ai_task.on_startup(logger=MagicMock())
    try:
        assert isinstance(ai_task._store, AsyncSqliteStore)
        assert ai_task._sqlite_conn is not None
    finally:
        await ai_task.on_cleanup()
    assert ai_task._store is None
    assert ai_task._sqlite_conn is None


# --- resuming a paused run (after the approver decided) ---

async def _pending_store(store, validation_id="v1"):
    record = aitask_runner.new_record("t1", {"taskDefinitionRef": "daily", "prompt": "check clusters"})
    record["pendingValidation"] = {"id": validation_id, "interruptId": "int-1", "message": "<confirmation-response>{}</confirmation-response>", "requestedAt": "t0"}
    await store.aput(ai_task.AITASK_STORE_NAMESPACE, "uid-1", record)
    return record


def _resumable_graph(output="Scaled\nRESULT: Healthy", interrupts_after=()):
    """A graph waiting on an interrupt, and whose state after the resume has *interrupts_after*."""
    graph = MagicMock()
    graph.ainvoke = AsyncMock(return_value={"messages": [AIMessage(content=output)]})
    graph.aget_state = AsyncMock(side_effect=[
        SimpleNamespace(interrupts=[_interrupt()], values={}),
        SimpleNamespace(interrupts=list(interrupts_after), values={}),
    ])
    return graph


async def _continue(graph, store, record, token=None):
    answer = aitask_runner.build_validation_answer(record["pendingValidation"]["id"], "yes", "u-abc")
    with patch.object(aitask_runner, "load_agent_configs", return_value=[_cfg()]), \
         patch.object(aitask_runner, "build_agent_from_configs", AsyncMock(return_value=(graph, [{"name": "rancher"}]))) as build:
        await aitask_runner.continue_task(store, MagicMock(), "ns", "t1", "uid-1", dict(SPEC), record, answer, token=token)
    item = await store.aget(ai_task.AITASK_STORE_NAMESPACE, "uid-1")
    return item.value, build


@pytest.mark.asyncio
async def test_resume_with_approval_token(store, status_patches, run_token):
    record = await _pending_store(store)
    graph = _resumable_graph()

    stored, build = await _continue(graph, store, record, token="approval-token")

    assert graph.ainvoke.call_args.args[0].resume == "yes"
    assert graph.ainvoke.call_args.args[1]["configurable"]["thread_id"] == "aitask-uid-1"
    assert build.call_args.kwargs["rancher_token"] == "approval-token"
    run_token.assert_not_called()
    assert stored["phase"] == "Succeeded"
    assert stored["result"] == "Healthy"
    assert stored["validations"][0]["via"] == "ciba"
    assert status_patches[0] == {"pendingValidation": False, "approval": None}
    assert status_patches[-1]["phase"] == "Succeeded"


@pytest.mark.asyncio
async def test_resume_without_approval_token_uses_grant(store, status_patches, run_token):
    record = await _pending_store(store)

    _, build = await _continue(_resumable_graph(), store, record)

    run_token.assert_awaited_once_with("ns", "daily", CIBA)
    assert build.call_args.kwargs["rancher_token"] == "agent-token"


@pytest.mark.asyncio
async def test_second_interrupt_keeps_task_pending(store, status_patches, step_approval):
    record = await _pending_store(store)
    graph = _resumable_graph(interrupts_after=[_interrupt(message="second")])

    stored, _ = await _continue(graph, store, record, token="approval-token")

    step_approval.assert_awaited_once()
    assert stored["phase"] == "Running"
    assert stored["pendingValidation"]["message"] == "second"
    assert stored["pendingValidation"]["id"] != "v1"
    assert len(stored["validations"]) == 1
    assert status_patches[-1] == {"phase": "Running", "pendingValidation": True, "approval": None, "startTime": stored["startTime"]}


@pytest.mark.asyncio
async def test_lost_checkpoint_fails_task(store, status_patches):
    record = await _pending_store(store)
    graph = _graph()  # not waiting on an interrupt

    stored, _ = await _continue(graph, store, record, token="approval-token")

    graph.ainvoke.assert_not_called()
    assert stored["phase"] == "Failed"
    assert stored["error"] == aitask_runner.LOST_RUN_ERROR
    assert status_patches[-1]["phase"] == "Failed"


# --- CIBA identity ---------------------------------------------------------------

@pytest.mark.asyncio
async def test_run_without_validation_uses_grant_token(store, run_token, step_approval, monkeypatch):
    monkeypatch.setenv("RANCHER_API_TOKEN", "dev-token")  # never used by task runs
    status, stored, build = await _run(_graph(), [_cfg()], store)

    run_token.assert_awaited_once_with("ns", "daily", CIBA)
    assert build.call_args.kwargs["rancher_token"] == "agent-token"
    step_approval.assert_not_called()
    assert status["phase"] == "Succeeded"
    assert stored["phase"] == "Succeeded"


@pytest.mark.asyncio
async def test_run_without_ciba_fails(store, run_token):
    spec = {k: v for k, v in SPEC.items() if k != "ciba"}
    graph = _graph()

    status, stored, build = await _run(graph, [_cfg()], store, spec=spec)

    assert status["phase"] == "Failed"
    assert "spec.ciba" in stored["error"]
    run_token.assert_not_called()
    build.assert_not_called()
    graph.ainvoke.assert_not_called()


@pytest.mark.asyncio
async def test_run_not_authorized_fails(store, run_token):
    run_token.side_effect = aitask_grant.GrantError("not authorized")
    graph = _graph()

    status, stored, build = await _run(graph, [_cfg()], store)

    assert status["phase"] == "Failed"
    assert stored["error"] == "not authorized"
    build.assert_not_called()
    graph.ainvoke.assert_not_called()


@pytest.mark.asyncio
async def test_pause_requests_step_approval(store, step_approval):
    async def requested(store_, llm, namespace, name, uid, spec, record):
        record["pendingValidation"]["ciba"] = {"requestId": "ciba-7", "expiresAt": "t9", "approver": "u-abc"}
        return record
    step_approval.side_effect = requested

    status, stored, _ = await _run(_graph(interrupts=[_interrupt()]), [_cfg()], store)

    step_approval.assert_awaited_once()
    assert status["pendingValidation"] is True
    assert status["approval"] == {"requestID": "ciba-7", "expiresAt": "t9"}
    assert stored["pendingValidation"]["ciba"]["requestId"] == "ciba-7"
