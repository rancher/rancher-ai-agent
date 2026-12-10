"""Unit tests for the shared AITask runner."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage

from app.services import aitask_runner
from app.services.agent import aitask_proposals


def _record():
    return aitask_runner.new_record("t1", {"taskDefinitionRef": "daily", "prompt": "check"})


def _interrupt(message="<confirmation-response>{}</confirmation-response>"):
    return SimpleNamespace(value={"message": message}, id="int-1")


def _graph(*states):
    graph = MagicMock()
    graph.ainvoke = AsyncMock(return_value={"messages": [AIMessage(content="done\nRESULT: Warning")]})
    graph.aget_state = AsyncMock(side_effect=list(states))
    return graph


_CONFIG = {"configurable": {"thread_id": "aitask-uid-1", "aitask_id": "aitask-uid-1"}}


@pytest.fixture(autouse=True)
def _reset_proposals():
    aitask_proposals.pop("aitask-uid-1")
    yield
    aitask_proposals.pop("aitask-uid-1")


@pytest.mark.asyncio
async def test_finish_run_interrupt_fails():
    graph = _graph(SimpleNamespace(interrupts=[_interrupt()], values={}))

    record = await aitask_runner.finish_run(graph, _CONFIG, _record(), {"messages": []})

    assert record["phase"] == "Failed"
    assert record["error"] == aitask_runner.WAITING_RUN_ERROR
    assert record["completionTime"]


@pytest.mark.asyncio
async def test_finish_run_reads_state_without_result():
    state = SimpleNamespace(interrupts=[], values={"messages": [AIMessage(content="ok\nRESULT: Critical")]})

    record = await aitask_runner.finish_run(_graph(state), _CONFIG, _record())

    assert record["phase"] == "Succeeded"
    assert record["result"] == "Critical"
    assert record["output"] == "ok\nRESULT: Critical"
    assert record["completionTime"]
    assert record["proposals"] == []


@pytest.mark.asyncio
async def test_finish_run_collects_the_proposals_of_the_run():
    aitask_proposals.record("aitask-uid-1", {"tool": "patchResource", "args": {"name": "web"}})
    aitask_proposals.record("aitask-other", {"tool": "patchResource", "args": {"name": "other"}})
    graph = _graph(SimpleNamespace(interrupts=[], values={}))

    record = await aitask_runner.finish_run(graph, _CONFIG, _record(), {"messages": [AIMessage(content="done")]})

    assert [p["args"]["name"] for p in record["proposals"]] == ["web"]
    assert aitask_proposals.pop("aitask-uid-1") == []
    assert len(aitask_proposals.pop("aitask-other")) == 1


def test_status_patch():
    record = _record()
    assert aitask_runner.status_patch(record) == {
        "phase": "Running", "proposedChanges": 0, "startTime": record["startTime"],
    }
    record.update(phase="Succeeded", result="Healthy", completionTime="t1", proposals=[{"tool": "x"}])
    assert aitask_runner.status_patch(record)["result"] == "Healthy"
    assert aitask_runner.status_patch(record)["completionTime"] == "t1"
    assert aitask_runner.status_patch(record)["proposedChanges"] == 1


# --- credentials ---

from unittest.mock import patch

from app.services import aitask_grant
from app.services.agent.loader import AuthenticationType
from app.services.rbac import RBACError

_CIBA = {"approver": "u-abc", "scopes": ["read"]}


@pytest.mark.asyncio
async def test_task_token_uses_the_ciba_grant(monkeypatch):
    monkeypatch.setenv("RANCHER_API_TOKEN", "dev-token")  # never used by task runs
    with patch.object(aitask_grant, "run_token", AsyncMock(return_value="agent-token")) as run_token:
        token = await aitask_runner.task_token("ns", {"taskDefinitionRef": "daily", "ciba": _CIBA})

    assert token == "agent-token"
    run_token.assert_awaited_once_with("ns", "daily", _CIBA)


@pytest.mark.asyncio
@pytest.mark.parametrize("spec", [{}, {"ciba": None}, {"credentialsRef": {"name": "s"}}])
async def test_task_token_requires_ciba(spec, monkeypatch):
    monkeypatch.setenv("RANCHER_API_TOKEN", "dev-token")
    with patch.object(aitask_grant, "run_token", AsyncMock()) as run_token:
        with pytest.raises(aitask_runner.TaskCredentialsError, match="spec.ciba"):
            await aitask_runner.task_token("ns", {"taskDefinitionRef": "daily", **spec})
    run_token.assert_not_called()


@pytest.mark.asyncio
async def test_task_token_grant_errors_are_credentials_errors():
    with patch.object(aitask_grant, "run_token", AsyncMock(side_effect=aitask_grant.GrantError("not authorized"))):
        with pytest.raises(aitask_runner.TaskCredentialsError, match="not authorized"):
            await aitask_runner.task_token("ns", {"taskDefinitionRef": "daily", "ciba": _CIBA})


def _cfg(name, auth=AuthenticationType.RANCHER):
    return SimpleNamespace(name=name, authentication=auth)


@pytest.mark.asyncio
async def test_agents_scoped_to_token_user_with_rbac():
    accessible = AsyncMock(return_value=[_cfg("a"), _cfg("o", AuthenticationType.OAUTH2)])
    with patch.object(aitask_runner, "rbac_enabled", return_value=True), \
         patch.object(aitask_runner, "accessible_agent_configs", accessible), \
         patch.object(aitask_runner, "load_agent_configs") as load_all:
        configs = await aitask_runner.resolve_agent_configs(["a", "b", "o"], "task-token")

    assert [c.name for c in configs] == ["a"]
    accessible.assert_awaited_once_with("task-token")
    load_all.assert_not_called()


@pytest.mark.asyncio
async def test_agents_without_rbac_use_all_enabled():
    with patch.object(aitask_runner, "rbac_enabled", return_value=False), \
         patch.object(aitask_runner, "accessible_agent_configs", AsyncMock()) as accessible, \
         patch.object(aitask_runner, "load_agent_configs", return_value=[_cfg("a"), _cfg("b")]):
        configs = await aitask_runner.resolve_agent_configs([], "task-token")

    assert [c.name for c in configs] == ["a", "b"]
    accessible.assert_not_called()


@pytest.mark.asyncio
async def test_agents_rbac_error_fails():
    with patch.object(aitask_runner, "rbac_enabled", return_value=True), \
         patch.object(aitask_runner, "accessible_agent_configs", AsyncMock(side_effect=RBACError("down"))):
        with pytest.raises(RuntimeError, match="Unable to verify"):
            await aitask_runner.resolve_agent_configs([], "task-token")


@pytest.mark.asyncio
async def test_build_task_graph_passes_token():
    build = AsyncMock(return_value=(MagicMock(), [{"name": "a"}]))
    with patch.object(aitask_runner, "rbac_enabled", return_value=False), \
         patch.object(aitask_runner, "load_agent_configs", return_value=[_cfg("a")]), \
         patch.object(aitask_runner, "build_agent_from_configs", build):
        _, config, _ = await aitask_runner.build_task_graph(MagicMock(), [], "uid-1", "task-token")

    assert build.call_args.kwargs["rancher_token"] == "task-token"
    assert build.call_args.kwargs["allow_planner"] is False
    assert config["configurable"] == {
        "thread_id": "aitask-uid-1", "user_id": "aitask", "aitask": True, "aitask_id": "aitask-uid-1", "agent": "a",
    }
