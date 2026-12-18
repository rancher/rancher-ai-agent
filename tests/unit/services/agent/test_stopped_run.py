from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.runnables import RunnableConfig

from app.services.agent.stopped_run import has_waiting_plan, manual_stop_reason, record_stopped_in_history
from app.services.agent.supervisor import SupervisorGraph

CONFIG: RunnableConfig = {"configurable": {"thread_id": "t-1"}}


@pytest.mark.asyncio
async def test_a_stop_during_a_plan_is_a_planning_stop():
    agent = _supervisor(subtasks=[{"status": "in_progress"}])

    assert await manual_stop_reason(agent, CONFIG) == "planning-manual-stop"


@pytest.mark.asyncio
async def test_a_stop_without_a_plan_is_a_message_stop():
    assert await manual_stop_reason(_supervisor(subtasks=[]), CONFIG) == "message-manual-stop"


@pytest.mark.asyncio
async def test_a_stop_of_a_single_agent_is_a_message_stop():
    assert await manual_stop_reason(MagicMock(), CONFIG) == "message-manual-stop"


@pytest.mark.asyncio
async def test_recording_a_stop_without_thread_state_writes_nothing():
    agent = MagicMock()
    agent.aget_state = AsyncMock(return_value=None)
    agent.aupdate_state = AsyncMock()

    await record_stopped_in_history(agent, CONFIG, "partial", "message-manual-stop")

    agent.aupdate_state.assert_not_called()


@pytest.mark.asyncio
async def test_a_plan_waiting_on_an_interrupt_is_waiting():
    agent = _supervisor(subtasks=[{"status": "pending"}], interrupts=[object()])

    assert await has_waiting_plan(agent, CONFIG)


@pytest.mark.asyncio
async def test_a_plan_waiting_for_an_answer_is_waiting():
    agent = _supervisor(subtasks=[{"status": "pending"}], awaiting_input=True)

    assert await has_waiting_plan(agent, CONFIG)


@pytest.mark.asyncio
async def test_a_plan_that_is_not_waiting_is_not_waiting():
    assert not await has_waiting_plan(_supervisor(subtasks=[{"status": "pending"}]), CONFIG)


@pytest.mark.asyncio
async def test_an_interrupt_without_a_plan_is_not_a_waiting_plan():
    assert not await has_waiting_plan(_supervisor(subtasks=[], interrupts=[object()]), CONFIG)


@pytest.mark.asyncio
async def test_a_single_agent_never_has_a_waiting_plan():
    assert not await has_waiting_plan(MagicMock(), CONFIG)


def _supervisor(subtasks, interrupts=(), awaiting_input=False) -> SupervisorGraph:
    graph = MagicMock()
    graph.aget_state = AsyncMock(return_value=SimpleNamespace(
        values={"subtasks": subtasks, "awaiting_input": awaiting_input},
        interrupts=list(interrupts),
    ))
    return SupervisorGraph(graph=graph, child_agents={})
