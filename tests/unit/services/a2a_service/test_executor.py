import asyncio
from typing import cast
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.services.agent.loader import AgentConfig
from app.services.llm import LLMNotConfiguredError
from app.services.a2a.card import A2A_PATH
from tests.unit.services.a2a_service.conftest import (
    VERSION,
    A2AHarness,
    FakeGraph,
    custom_event,
    interrupt_event,
    text_event,
)


def test_streams_the_agent_reply_as_an_artifact_and_completes(harness):
    h = harness(FakeGraph(events=[text_event("Hel"), text_event("lo")]))

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_COMPLETED"
    assert _artifact_text(task) == "Hello"


def test_another_user_cannot_get_a_task(harness):
    h = harness(FakeGraph(events=[text_event("secret")]))
    task_id = _task(h.send("hi"))["id"]

    assert "error" in h.get_task(task_id, token="other")
    assert "result" in h.get_task(task_id)


def test_another_user_cannot_list_a_task(harness):
    h = harness(FakeGraph(events=[text_event("secret")]))
    _task(h.send("hi"))

    assert h.list_tasks(token="other")["result"].get("tasks", []) == []
    assert len(h.list_tasks()["result"]["tasks"]) == 1


def test_an_interrupt_leaves_the_task_waiting_for_input(harness):
    h = harness(FakeGraph(events=[interrupt_event("Delete cluster foo?")]))

    task = _task(h.send("delete foo"))

    assert _state(task) == "TASK_STATE_INPUT_REQUIRED"
    assert _status_text(task) == "Delete cluster foo?"


def test_a_reply_to_a_waiting_task_resumes_the_graph(harness):
    from langgraph.types import Command
    graph = FakeGraph(events=[interrupt_event("Delete cluster foo?")])
    h = harness(graph)
    waiting = _task(h.send("delete foo", contextId="ctx-1"))
    graph.events = [text_event("Deleted")]
    graph.interrupts = [object()]  # the checkpoint now holds the interrupt

    task = _task(h.send("yes", contextId="ctx-1", taskId=waiting["id"]))

    input_data, _ = graph.calls[-1]
    assert isinstance(input_data, Command)
    assert input_data.resume == "yes"
    assert _state(task) == "TASK_STATE_COMPLETED"


def test_a_new_message_is_sent_to_the_graph_in_the_context_thread(harness):
    graph = FakeGraph()
    h = harness(graph)

    _task(h.send("list clusters", contextId="ctx-1"))

    [(input_data, config)] = graph.calls
    assert input_data["messages"][0].content == "list clusters"
    assert config["configurable"]["thread_id"] == "ctx-1"
    assert config["configurable"]["user_id"] == "u-1"


def test_a_single_agent_is_targeted_directly(harness):
    graph = FakeGraph()
    h = harness(graph, agents_metadata=[{"name": "rancher", "status": "active"}])

    _task(h.send("hi"))

    assert graph.calls[0][1]["configurable"]["agent"] == "rancher"


def test_fails_when_the_user_cannot_access_the_thread(harness):
    h = harness(FakeGraph(), can_access=False)

    task = _task(h.send("hi", contextId="someone-elses"))

    assert _state(task) == "TASK_STATE_FAILED"
    h.build.assert_not_awaited()
    h.memory.can_access_thread.assert_awaited_once_with("someone-elses", "u-1")


def test_fails_with_the_reason_when_no_agent_is_available(harness):
    from app.services.agent._constants import NoAgentAvailableError
    h = harness(FakeGraph())
    h.build.side_effect = NoAgentAvailableError("No AI agents are available for your role.")

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"
    assert _status_text(task) == "No AI agents are available for your role."


def test_requires_auth_when_the_only_agent_needs_oauth2(harness):
    h = harness(
        FakeGraph(),
        agents_metadata=[{"name": "github", "status": "active", "description": "needs_oauth2"}],
    )

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_AUTH_REQUIRED"
    assert "github" in _status_text(task)


def test_the_detail_of_an_agent_failure_is_not_shown_to_the_caller(harness):
    from app.services.agent._constants import NoAgentAvailableError
    h = harness(FakeGraph())
    h.build.side_effect = NoAgentAvailableError(
        "Failed: GET http://10.0.0.5/mcp?token=s3cret", public_message="Failed to load tools. See the Liz logs."
    )

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"
    assert _status_text(task) == "Failed to load tools. See the Liz logs."


def test_requires_auth_when_building_the_agent_needs_oauth2(harness):
    from types import SimpleNamespace
    from app.services.agent._constants import NeedsOauth2
    h = harness(FakeGraph())
    h.build.side_effect = NeedsOauth2(cast(AgentConfig, SimpleNamespace(name="github")))

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_AUTH_REQUIRED"
    assert "github" in _status_text(task)


def test_requires_auth_when_a_tool_call_needs_oauth2(harness):
    from types import SimpleNamespace
    from app.services.agent._constants import NeedsOauth2
    h = harness(FakeGraph(error=NeedsOauth2(cast(AgentConfig, SimpleNamespace(name="github")))))

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_AUTH_REQUIRED"
    assert "github" in _status_text(task)


def test_a_waiting_task_can_be_cancelled(harness):
    _, h = _waiting_harness(harness)
    waiting = _task(h.send("delete foo", contextId="ctx-1"))

    cancelled = h.cancel(waiting["id"])["result"]

    assert cancelled["status"]["state"] == "TASK_STATE_CANCELED"


def test_a_new_task_does_not_answer_the_interrupt_of_a_cancelled_one(harness):
    from unittest.mock import AsyncMock, patch
    graph, h = _waiting_harness(harness)
    waiting = _task(h.send("delete foo", contextId="ctx-1"))
    h.cancel(waiting["id"])
    graph.events = [text_event("Here are your clusters")]
    graph.interrupts = [object()]  # the cancelled task's interrupt is still in the checkpoint

    with patch("app.services.a2a.executor.close_stopped_run", new_callable=AsyncMock) as close:
        task = _task(h.send("list clusters", contextId="ctx-1"))

    input_data, _ = graph.calls[-1]
    assert input_data["messages"][0].content == "list clusters"  # not Command(resume=...)
    close.assert_awaited_once()
    assert close.await_args is not None
    assert close.await_args.args[0] is graph
    assert close.await_args.args[1]["configurable"]["thread_id"] == "ctx-1"
    assert close.await_args.kwargs == {"force": True}
    assert _state(task) == "TASK_STATE_COMPLETED"


@pytest.mark.asyncio
async def test_cancel_task_stops_the_running_graph_and_closes_its_run():
    """Through the SDK's CancelTask, not just the executor: the SDK must cancel execute()."""
    graph = _BlockingGraph()
    h = A2AHarness(graph)

    async with _async_client(h) as client:
        task_id = await _start_task_without_waiting(client)
        await asyncio.wait_for(graph.started.wait(), timeout=5)

        with patch("app.services.a2a.executor.close_stopped_run", AsyncMock()) as close, \
             patch("app.services.a2a.executor.record_stopped_in_history", AsyncMock()):
            cancelled = await _rpc(client, "CancelTask", {"id": task_id})
            await asyncio.wait_for(graph.cancelled.wait(), timeout=5)

    assert cancelled["result"]["status"]["state"] == "TASK_STATE_CANCELED"
    close.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelling_a_running_task_closes_the_stopped_run():
    graph, close, _ = await _cancel_running_task()

    close.assert_awaited_once()
    assert close.await_args is not None
    assert close.await_args.args[0] is graph
    assert close.await_args.args[1]["configurable"]["thread_id"] == "ctx-1"
    assert close.await_args.kwargs == {}


@pytest.mark.asyncio
async def test_a_failure_to_close_the_run_does_not_hide_the_cancellation():
    # _cancel_running_task asserts CancelledError still propagates
    _, close, _ = await _cancel_running_task(close_side_effect=RuntimeError("checkpointer down"))

    close.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelling_a_running_task_records_the_partial_answer_in_the_history():
    graph, _, record = await _cancel_running_task(events=[text_event("Restarting "), text_event("now")])

    record.assert_awaited_once()
    assert record.await_args is not None
    assert record.await_args.args[0] is graph
    assert record.await_args.args[1]["configurable"]["thread_id"] == "ctx-1"
    assert record.await_args.args[2:] == ("Restarting now", "message-manual-stop")


@pytest.mark.asyncio
async def test_a_failure_to_record_the_stopped_run_does_not_hide_the_cancellation():
    # _cancel_running_task asserts CancelledError still propagates
    with patch("app.services.a2a.executor.record_stopped_in_history", AsyncMock(side_effect=RuntimeError("db down"))):
        await _cancel_running_task()


def test_closing_a_waiting_plan_for_a_new_task_records_it_in_the_history(harness):
    graph, h = _waiting_harness(harness)
    graph.interrupts = [object()]

    with patch("app.services.a2a.executor.close_stopped_run", new_callable=AsyncMock), \
         patch("app.services.a2a.executor.has_waiting_plan", AsyncMock(return_value=True)), \
         patch("app.services.a2a.executor.record_stopped_in_history", new_callable=AsyncMock) as record:
        _task(h.send("something else", contextId="ctx-1"))

    record.assert_awaited_once()
    assert record.await_args is not None
    assert record.await_args.args[2:] == ("", "planning-manual-stop")


def test_closing_an_interrupt_that_is_not_a_plan_records_nothing(harness):
    graph, h = _waiting_harness(harness)
    graph.interrupts = [object()]

    with patch("app.services.a2a.executor.close_stopped_run", new_callable=AsyncMock), \
         patch("app.services.a2a.executor.has_waiting_plan", AsyncMock(return_value=False)), \
         patch("app.services.a2a.executor.record_stopped_in_history", new_callable=AsyncMock) as record:
        _task(h.send("something else", contextId="ctx-1"))

    record.assert_not_awaited()


def test_runs_are_traced_when_langfuse_is_configured(harness):
    graph = FakeGraph()
    h = harness(graph)

    with patch("app.services.a2a.executor.tracing_callbacks", return_value=["tracer"]):
        _task(h.send("hi"))

    _, config = graph.calls[-1]
    assert config["callbacks"] == ["tracer"]


def test_runs_have_no_callbacks_when_tracing_is_off(harness):
    graph = FakeGraph()
    h = harness(graph)

    with patch("app.services.a2a.executor.tracing_callbacks", return_value=[]):
        _task(h.send("hi"))

    _, config = graph.calls[-1]
    assert "callbacks" not in config


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["TASK_STATE_COMPLETED", "TASK_STATE_FAILED", "TASK_STATE_CANCELED"])
async def test_a_message_queued_on_a_finished_task_does_not_run_the_graph(state, caplog):
    executor, build, queue = _executor_with_build()

    with caplog.at_level("WARNING"):
        await executor.execute(_queued_context(state), queue)

    build.assert_not_awaited()
    queue.enqueue_event.assert_not_awaited()
    assert "t-1" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["TASK_STATE_INPUT_REQUIRED", "TASK_STATE_AUTH_REQUIRED", "TASK_STATE_WORKING"])
async def test_a_message_on_a_task_that_can_continue_still_runs(state):
    executor, build, queue = _executor_with_build()

    await executor.execute(_queued_context(state), queue)

    build.assert_awaited_once()


def test_the_reply_is_labelled_as_markdown(harness):
    h = harness(FakeGraph(events=[text_event("| a |\n|---|\n| 1 |")]))

    task = _task(h.send("hi"))

    parts = [part for artifact in task["artifacts"] for part in artifact["parts"]]
    assert {part["mediaType"] for part in parts} == {"text/markdown"}


def test_text_from_a_custom_event_is_labelled_as_markdown(harness):
    h = harness(FakeGraph(events=[custom_event("planner-direct-reply", "**Hello**")]))

    task = _task(h.send("hi"))

    assert task["artifacts"][0]["parts"][0]["mediaType"] == "text/markdown"


def test_a_prompt_for_confirmation_is_labelled_as_markdown(harness):
    _, h = _waiting_harness(harness)

    task = _task(h.send("delete it"))

    assert task["status"]["message"]["parts"][0]["mediaType"] == "text/markdown"


def test_an_error_with_a_status_code_fails_the_task_with_that_code(harness):
    class ModelError(Exception):
        status_code = 404

    h = harness(FakeGraph(error=ModelError("https://secret-endpoint/chat/completions: no deployment")))

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"
    assert _status_text(task) == "The request failed (HTTP 404). See the Liz logs for details."


def test_an_unexpected_error_fails_the_task_without_leaking_details(harness):
    h = harness(FakeGraph(error=RuntimeError("password=hunter2")))

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"
    assert "hunter2" not in _status_text(task)
    assert "logs" in _status_text(task)


def test_text_already_streamed_does_not_stop_the_task_failing(harness):
    h = harness(FakeGraph(events=[text_event("Partial")], error=RuntimeError("boom")))

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"


def test_an_error_building_the_agent_fails_the_task(harness):
    h = harness(FakeGraph())
    h.build.side_effect = RuntimeError("kubernetes unreachable at 10.0.0.1")

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"
    assert "10.0.0.1" not in _status_text(task)


def test_an_unconfigured_model_is_reported_as_such(harness):
    def unconfigured():
        raise LLMNotConfiguredError("LLM Model not configured.")

    h = harness(FakeGraph(), get_llm=unconfigured)

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"
    assert _status_text(task) == "The language model is not configured: LLM Model not configured."


def test_a_value_error_building_the_model_does_not_leak_its_details(harness):
    def invalid():
        raise ValueError("1 validation error: api_key input_value='sk-secret'")

    h = harness(FakeGraph(), get_llm=invalid)

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"
    assert "sk-secret" not in _status_text(task)


def test_a_planner_direct_reply_becomes_the_answer(harness):
    h = harness(FakeGraph(events=[custom_event("planner-direct-reply", "Hello! How can I help?")]))

    task = _task(h.send("hi"))

    assert _artifact_text(task) == "Hello! How can I help?"
    assert _state(task) == "TASK_STATE_COMPLETED"


def test_custom_text_follows_streamed_text_as_a_new_paragraph(harness):
    h = harness(FakeGraph(events=[text_event("Done."), custom_event("planner-plan-changes", "Added a step")]))

    task = _task(h.send("hi"))

    assert _artifact_text(task) == "Done.\n\nAdded a step"


def test_custom_events_that_only_drive_the_ui_add_no_text(harness):
    h = harness(FakeGraph(events=[custom_event("planner-plan-created", "<plan>{}</plan>"), text_event("Hi")]))

    task = _task(h.send("hi"))

    assert _artifact_text(task) == "Hi"


def test_a_failure_after_streamed_text_closes_the_artifact(harness):
    h = harness(FakeGraph(events=[text_event("Partial")], error=RuntimeError("boom")))

    events = h.send_streaming("hi")

    updates = [e["result"]["artifactUpdate"] for e in events if "artifactUpdate" in e.get("result", {})]
    assert updates[-1].get("lastChunk") is True


def test_a_failed_run_is_closed_so_the_thread_stays_usable(harness):
    h = harness(FakeGraph(error=RuntimeError("tool exploded")))

    with patch("app.services.a2a.executor.close_stopped_run", new_callable=AsyncMock) as close:
        task = _task(h.send("hi", contextId="ctx-1"))

    close.assert_awaited_once()
    assert close.await_args is not None
    assert close.await_args.args[1]["configurable"]["thread_id"] == "ctx-1"
    assert _state(task) == "TASK_STATE_FAILED"


def test_a_failure_to_close_a_failed_run_still_fails_the_task(harness):
    h = harness(FakeGraph(error=RuntimeError("tool exploded")))

    with patch("app.services.a2a.executor.close_stopped_run", AsyncMock(side_effect=RuntimeError("db down"))):
        task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"
    assert "db down" not in _status_text(task)


def test_a_failure_to_build_the_agent_does_not_try_to_close_a_run(harness):
    h = harness(FakeGraph())
    h.build.side_effect = RuntimeError("kubernetes unreachable")

    with patch("app.services.a2a.executor.close_stopped_run", new_callable=AsyncMock) as close:
        _task(h.send("hi"))

    close.assert_not_awaited()


def test_a_failure_in_a_streamed_request_ends_the_stream_with_a_failed_task(harness):
    class ModelError(Exception):
        status_code = 404

    h = harness(FakeGraph(error=ModelError("no deployment")))

    events = h.send_streaming("hi")

    assert not [e for e in events if "error" in e], events
    states = [
        e["result"]["statusUpdate"]["status"]["state"]
        for e in events
        if "statusUpdate" in e.get("result", {})
    ]
    assert states[-1] == "TASK_STATE_FAILED"


def _task(response: dict) -> dict:
    assert "error" not in response, response
    return response["result"]["task"]


def _state(task: dict) -> str:
    return task["status"]["state"]


def _artifact_text(task: dict) -> str:
    return "".join(
        part.get("text", "")
        for artifact in task.get("artifacts", [])
        for part in artifact["parts"]
    )


def _status_text(task: dict) -> str:
    message = task["status"].get("message", {})
    return "".join(part.get("text", "") for part in message.get("parts", []))


def _waiting_harness(harness):
    graph = FakeGraph(events=[interrupt_event("Delete cluster foo?")])
    return graph, harness(graph)


async def _cancel_running_task(close_side_effect=None, events=()):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock, patch

    from a2a.server.agent_execution import RequestContext
    from a2a.server.context import ServerCallContext
    from a2a.types import Message, Part, Role, SendMessageRequest
    from app.services.a2a.executor import LizExecutor
    started = asyncio.Event()

    class BlockingGraph(FakeGraph):
        async def astream_events(self, input_data, config=None, **kwargs):
            for event in events:
                yield event
            started.set()
            await asyncio.Event().wait()  # an in-flight LLM or tool call
            yield  # pragma: no cover

    graph = BlockingGraph()
    connection = MagicMock()
    connection.app.memory_manager.can_access_thread = AsyncMock(return_value=True)
    context = RequestContext(
        call_context=ServerCallContext(state={"connection": connection, "user_id": "u-1"}),
        request=SendMessageRequest(message=Message(
            message_id="m-1", role=Role.ROLE_USER, parts=[Part(text="restart everything")],
        )),
        task_id="t-1",
        context_id="ctx-1",
    )
    executor = LizExecutor(
        get_llm=lambda: MagicMock(),
        build=AsyncMock(return_value=(graph, [{"name": "rancher", "status": "active"}])),
    )

    with patch("app.services.a2a.executor.close_stopped_run", AsyncMock(side_effect=close_side_effect)) as close, \
         patch("app.services.a2a.executor.record_stopped_in_history", new_callable=AsyncMock) as record:
        run = asyncio.create_task(executor.execute(context, MagicMock(enqueue_event=AsyncMock())))
        await started.wait()
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run

    return graph, close, record


def _executor_with_build():
    from unittest.mock import MagicMock

    from app.services.a2a.executor import LizExecutor

    build = AsyncMock(return_value=(FakeGraph(), [{"name": "rancher", "status": "active"}]))
    return LizExecutor(get_llm=lambda: MagicMock(), build=build), build, MagicMock(enqueue_event=AsyncMock())


def _queued_context(state: str):
    """A request for task t-1, which is in ``state`` by the time the executor gets to it."""
    from unittest.mock import MagicMock

    from a2a.server.agent_execution import RequestContext
    from a2a.server.context import ServerCallContext
    from a2a.types import Message, Part, Role, SendMessageRequest, Task, TaskState, TaskStatus

    connection = MagicMock()
    connection.app.memory_manager.can_access_thread = AsyncMock(return_value=True)
    task = Task(id="t-1", context_id="ctx-1", status=TaskStatus(state=TaskState.Value(state)))
    return RequestContext(
        call_context=ServerCallContext(state={"connection": connection, "user_id": "u-1"}),
        request=SendMessageRequest(message=Message(
            message_id="m-2", role=Role.ROLE_USER, parts=[Part(text="list the users")],
            task_id="t-1", context_id="ctx-1",
        )),
        task_id="t-1",
        context_id="ctx-1",
        task=task,
    )


class _BlockingGraph(FakeGraph):
    """A graph that runs until it is cancelled."""

    def __init__(self):
        super().__init__()
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def astream_events(self, input_data, config=None, **kwargs):
        self.started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        yield {}


def _async_client(harness: A2AHarness) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=harness.client.app), base_url="http://testserver")


async def _rpc(client: httpx.AsyncClient, method: str, params: dict) -> dict:
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    return (await client.post(A2A_PATH, json=body, headers=VERSION)).json()


async def _start_task_without_waiting(client: httpx.AsyncClient) -> str:
    """Send a message and return its task id while the agent is still running."""
    message = {"messageId": "m-1", "role": "ROLE_USER", "parts": [{"text": "hi"}]}
    response = await _rpc(client, "SendMessage", {"message": message, "configuration": {"returnImmediately": True}})
    return response["result"]["task"]["id"]
