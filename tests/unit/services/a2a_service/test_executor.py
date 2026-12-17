import pytest

from app.services.llm import LLMNotConfiguredError


def test_streams_the_agent_reply_as_an_artifact_and_completes(harness):
    from tests.unit.services.a2a_service.conftest import FakeGraph, text_event

    h = harness(FakeGraph(events=[text_event("Hel"), text_event("lo")]))

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_COMPLETED"
    assert _artifact_text(task) == "Hello"


def test_an_interrupt_leaves_the_task_waiting_for_input(harness):
    from tests.unit.services.a2a_service.conftest import FakeGraph, interrupt_event

    h = harness(FakeGraph(events=[interrupt_event("Delete cluster foo?")]))

    task = _task(h.send("delete foo"))

    assert _state(task) == "TASK_STATE_INPUT_REQUIRED"
    assert _status_text(task) == "Delete cluster foo?"


def test_a_reply_to_a_waiting_task_resumes_the_graph(harness):
    from langgraph.types import Command
    from tests.unit.services.a2a_service.conftest import FakeGraph, interrupt_event, text_event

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
    from tests.unit.services.a2a_service.conftest import FakeGraph

    graph = FakeGraph()
    h = harness(graph)

    _task(h.send("list clusters", contextId="ctx-1"))

    [(input_data, config)] = graph.calls
    assert input_data["messages"][0].content == "list clusters"
    assert config["configurable"]["thread_id"] == "ctx-1"
    assert config["configurable"]["user_id"] == "u-1"


def test_a_single_agent_is_targeted_directly(harness):
    from tests.unit.services.a2a_service.conftest import FakeGraph

    graph = FakeGraph()
    h = harness(graph, agents_metadata=[{"name": "rancher", "status": "active"}])

    _task(h.send("hi"))

    assert graph.calls[0][1]["configurable"]["agent"] == "rancher"


def test_fails_when_the_user_cannot_access_the_thread(harness):
    from tests.unit.services.a2a_service.conftest import FakeGraph

    h = harness(FakeGraph(), can_access=False)

    task = _task(h.send("hi", contextId="someone-elses"))

    assert _state(task) == "TASK_STATE_FAILED"
    h.build.assert_not_awaited()
    h.memory.can_access_thread.assert_awaited_once_with("someone-elses", "u-1")


def test_fails_with_the_reason_when_no_agent_is_available(harness):
    from app.services.agent._constants import NoAgentAvailableError
    from tests.unit.services.a2a_service.conftest import FakeGraph

    h = harness(FakeGraph())
    h.build.side_effect = NoAgentAvailableError("No AI agents are available for your role.")

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"
    assert _status_text(task) == "No AI agents are available for your role."


def test_requires_auth_when_the_only_agent_needs_oauth2(harness):
    from tests.unit.services.a2a_service.conftest import FakeGraph

    h = harness(
        FakeGraph(),
        agents_metadata=[{"name": "github", "status": "active", "description": "needs_oauth2"}],
    )

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_AUTH_REQUIRED"
    assert "github" in _status_text(task)


def test_requires_auth_when_a_tool_call_needs_oauth2(harness):
    from types import SimpleNamespace
    from app.services.agent._constants import NeedsOauth2
    from tests.unit.services.a2a_service.conftest import FakeGraph

    h = harness(FakeGraph(error=NeedsOauth2(SimpleNamespace(name="github"))))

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
    from tests.unit.services.a2a_service.conftest import text_event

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
    assert close.await_args.args[0] is graph
    assert close.await_args.args[1]["configurable"]["thread_id"] == "ctx-1"
    assert close.await_args.kwargs == {"force": True}
    assert _state(task) == "TASK_STATE_COMPLETED"


@pytest.mark.asyncio
async def test_cancelling_a_running_task_closes_the_stopped_run():
    graph, close = await _cancel_running_task()

    close.assert_awaited_once()
    assert close.await_args.args[0] is graph
    assert close.await_args.args[1]["configurable"]["thread_id"] == "ctx-1"
    assert close.await_args.kwargs == {}


@pytest.mark.asyncio
async def test_a_failure_to_close_the_run_does_not_hide_the_cancellation():
    # _cancel_running_task asserts CancelledError still propagates
    _, close = await _cancel_running_task(close_side_effect=RuntimeError("checkpointer down"))

    close.assert_awaited_once()


def test_an_error_with_a_status_code_fails_the_task_with_that_code(harness):
    from tests.unit.services.a2a_service.conftest import FakeGraph

    class ModelError(Exception):
        status_code = 404

    h = harness(FakeGraph(error=ModelError("https://secret-endpoint/chat/completions: no deployment")))

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"
    assert _status_text(task) == "The request failed (HTTP 404). See the Liz logs for details."


def test_an_unexpected_error_fails_the_task_without_leaking_details(harness):
    from tests.unit.services.a2a_service.conftest import FakeGraph

    h = harness(FakeGraph(error=RuntimeError("password=hunter2")))

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"
    assert "hunter2" not in _status_text(task)
    assert "logs" in _status_text(task)


def test_text_already_streamed_does_not_stop_the_task_failing(harness):
    from tests.unit.services.a2a_service.conftest import FakeGraph, text_event

    h = harness(FakeGraph(events=[text_event("Partial")], error=RuntimeError("boom")))

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"


def test_an_error_building_the_agent_fails_the_task(harness):
    from tests.unit.services.a2a_service.conftest import FakeGraph

    h = harness(FakeGraph())
    h.build.side_effect = RuntimeError("kubernetes unreachable at 10.0.0.1")

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"
    assert "10.0.0.1" not in _status_text(task)


def test_an_unconfigured_model_is_reported_as_such(harness):
    from tests.unit.services.a2a_service.conftest import FakeGraph

    def unconfigured():
        raise LLMNotConfiguredError("LLM Model not configured.")

    h = harness(FakeGraph(), get_llm=unconfigured)

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"
    assert _status_text(task) == "The language model is not configured: LLM Model not configured."


def test_a_value_error_building_the_model_does_not_leak_its_details(harness):
    from tests.unit.services.a2a_service.conftest import FakeGraph

    def invalid():
        raise ValueError("1 validation error: api_key input_value='sk-secret'")

    h = harness(FakeGraph(), get_llm=invalid)

    task = _task(h.send("hi"))

    assert _state(task) == "TASK_STATE_FAILED"
    assert "sk-secret" not in _status_text(task)


def test_a_failure_in_a_streamed_request_ends_the_stream_with_a_failed_task(harness):
    from tests.unit.services.a2a_service.conftest import FakeGraph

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
    from tests.unit.services.a2a_service.conftest import FakeGraph, interrupt_event

    graph = FakeGraph(events=[interrupt_event("Delete cluster foo?")])
    return graph, harness(graph)


async def _cancel_running_task(close_side_effect=None):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock, patch

    from a2a.server.agent_execution import RequestContext
    from a2a.server.context import ServerCallContext
    from a2a.types import Message, Part, Role, SendMessageRequest
    from app.services.a2a.executor import LizExecutor
    from tests.unit.services.a2a_service.conftest import FakeGraph

    started = asyncio.Event()

    class BlockingGraph(FakeGraph):
        async def astream_events(self, input_data, config=None, **kwargs):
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

    with patch("app.services.a2a.executor.close_stopped_run", AsyncMock(side_effect=close_side_effect)) as close:
        run = asyncio.create_task(executor.execute(context, MagicMock(enqueue_event=AsyncMock())))
        await started.wait()
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run

    return graph, close
