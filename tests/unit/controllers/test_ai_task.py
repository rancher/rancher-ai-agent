"""Unit tests for the AITask kopf controller."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore

from app.controllers import ai_task
from app.services import aitask_grant, aitask_runner
from app.services.agent import aitask_proposals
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


@pytest.fixture
def store():
    s = InMemoryStore()
    with patch.object(ai_task, "_store", s):
        yield s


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


def _proposal(name="web"):
    return {"tool": "patchResource", "args": {"name": name}, "preview": {"type": "update", "resource": {"kind": "Deployment", "namespace": "default", "name": name}}}


def _proposing_graph(proposals=(), output="Proposed a fix\nRESULT: Warning", error=None):
    """A graph whose run records *proposals* (as the human validation middleware does) and then returns or raises."""
    graph = _graph(output=output)

    async def run(input_data, config):
        for proposal in proposals:
            aitask_proposals.record(config["configurable"]["aitask_id"], proposal)
        if error:
            raise error
        return {"messages": [AIMessage(content=output)]}
    graph.ainvoke = AsyncMock(side_effect=run)
    return graph


@pytest.mark.asyncio
async def test_run_stores_proposals(store):
    graph = _proposing_graph([_proposal("web"), _proposal("api")])
    status, stored, _ = await _run(graph, [_cfg()], store)

    configurable = graph.ainvoke.call_args.args[1]["configurable"]
    assert configurable["aitask_id"] == "aitask-uid-1"
    assert status["phase"] == "Succeeded"
    assert status["proposedChanges"] == 2
    assert [p["args"]["name"] for p in stored["proposals"]] == ["web", "api"]
    assert aitask_proposals.pop("aitask-uid-1") == []  # collected


@pytest.mark.asyncio
async def test_run_without_proposals(store):
    status, stored, _ = await _run(_graph(), [_cfg()], store)
    assert status["proposedChanges"] == 0
    assert stored["proposals"] == []


@pytest.mark.asyncio
async def test_failed_run_keeps_its_proposals(store):
    graph = _proposing_graph([_proposal()], error=RuntimeError("boom"))
    status, stored, _ = await _run(graph, [_cfg()], store)

    assert status["phase"] == "Failed"
    assert status["proposedChanges"] == 1
    assert stored["error"] == "boom"
    assert aitask_proposals.pop("aitask-uid-1") == []


@pytest.mark.asyncio
async def test_interrupted_run_fails_instead_of_waiting(store):
    status, stored, _ = await _run(_graph(interrupts=[_interrupt()]), [_cfg()], store)

    assert status["phase"] == "Failed"
    assert "pendingValidation" not in status
    assert stored["error"] == aitask_runner.WAITING_RUN_ERROR
    assert stored["completionTime"]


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


# --- CIBA identity ---------------------------------------------------------------

@pytest.mark.asyncio
async def test_run_uses_grant_token(store, run_token, monkeypatch):
    monkeypatch.setenv("RANCHER_API_TOKEN", "dev-token")  # never used by task runs
    status, stored, build = await _run(_graph(), [_cfg()], store)

    run_token.assert_awaited_once_with("ns", "daily", CIBA)
    assert build.call_args.kwargs["rancher_token"] == "agent-token"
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
