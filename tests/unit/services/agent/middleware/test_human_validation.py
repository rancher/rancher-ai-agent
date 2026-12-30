"""Unit tests for human_validation middleware."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain.messages import ToolMessage
from langgraph.errors import GraphInterrupt

from app.services.agent.middleware.human_validation import (
    NoChangesPlan,
    _build_interrupt_ui_tools,
    _process_tool_result,
    _should_interrupt,
    human_validation_middleware,
)


# ---------------------------------------------------------------------------
# _should_interrupt
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_should_interrupt_returns_empty_when_tool_not_in_list():
    result = await _should_interrupt(
        human_validation_tools=["applyResource"],
        tool_call={"name": "listPods", "args": {}},
        planning_tools_by_name={},
    )
    assert result == ""


@pytest.mark.asyncio
async def test_should_interrupt_returns_empty_for_empty_validation_list():
    result = await _should_interrupt(
        human_validation_tools=[],
        tool_call={"name": "applyResource", "args": {}},
        planning_tools_by_name={},
    )
    assert result == ""


@pytest.mark.asyncio
async def test_should_interrupt_returns_external_payload_when_plan_tool_missing():
    result = await _should_interrupt(
        human_validation_tools=["applyResource"],
        tool_call={"name": "applyResource", "args": {"manifest": "..."}},
        planning_tools_by_name={},
    )

    assert result.startswith("<confirmation-response>")
    assert result.endswith("</confirmation-response>")
    inner = result.removeprefix("<confirmation-response>").removesuffix("</confirmation-response>")
    assert json.loads(inner) == {
        "type": "external",
        "name": "applyResource",
        "args": {"manifest": "..."},
    }


@pytest.mark.asyncio
async def test_should_interrupt_returns_confirmation_response():
    plan_tool = AsyncMock()
    plan_tool.ainvoke.return_value = '{"type": "update", "resource": {"kind": "Pod"}}'

    result = await _should_interrupt(
        human_validation_tools=["applyResource"],
        tool_call={"name": "applyResource", "args": {"manifest": "..."}},
        planning_tools_by_name={"applyResourcePlan": plan_tool},
    )

    assert result.startswith("<confirmation-response>")
    assert result.endswith("</confirmation-response>")
    inner = result.removeprefix("<confirmation-response>").removesuffix("</confirmation-response>")
    parsed = json.loads(inner)
    assert parsed["type"] == "update"
    plan_tool.ainvoke.assert_awaited_once_with({"manifest": "..."})


@pytest.mark.asyncio
async def test_should_interrupt_handles_list_text_response():
    plan_tool = AsyncMock()
    plan_tool.ainvoke.return_value = [{"text": '{"type": "create"}'}]

    result = await _should_interrupt(
        human_validation_tools=["applyResource"],
        tool_call={"name": "applyResource", "args": {}},
        planning_tools_by_name={"applyResourcePlan": plan_tool},
    )

    inner = result.removeprefix("<confirmation-response>").removesuffix("</confirmation-response>")
    assert json.loads(inner)["type"] == "create"


@pytest.mark.asyncio
async def test_should_interrupt_handles_non_json_response():
    plan_tool = AsyncMock()
    plan_tool.ainvoke.return_value = "plain text plan"

    with pytest.raises(Exception, match="Invalid plan response for tool 'applyResource'"):
        await _should_interrupt(
            human_validation_tools=["applyResource"],
            tool_call={"name": "applyResource", "args": {}},
            planning_tools_by_name={"applyResourcePlan": plan_tool},
        )


@pytest.mark.asyncio
async def test_should_interrupt_returns_no_changes_plan():
    plan_tool = AsyncMock()
    plan_tool.ainvoke.return_value = [
        {"text": '{"type": "no_changes", "message": "role already granted, no changes needed"}'}
    ]

    result = await _should_interrupt(
        human_validation_tools=["applyResource"],
        tool_call={"name": "applyResource", "args": {}},
        planning_tools_by_name={"applyResourcePlan": plan_tool},
    )

    assert result == NoChangesPlan(message="role already granted, no changes needed")


@pytest.mark.asyncio
async def test_should_interrupt_no_changes_plan_without_message_uses_default():
    plan_tool = AsyncMock()
    plan_tool.ainvoke.return_value = '{"type": "no_changes"}'

    result = await _should_interrupt(
        human_validation_tools=["applyResource"],
        tool_call={"name": "applyResource", "args": {}},
        planning_tools_by_name={"applyResourcePlan": plan_tool},
    )

    assert isinstance(result, NoChangesPlan)
    assert result.message == "No changes needed."


@pytest.mark.asyncio
async def test_should_interrupt_empty_plan_list_is_not_no_changes():
    plan_tool = AsyncMock()
    plan_tool.ainvoke.return_value = "[]"

    result = await _should_interrupt(
        human_validation_tools=["applyResource"],
        tool_call={"name": "applyResource", "args": {}},
        planning_tools_by_name={"applyResourcePlan": plan_tool},
    )

    assert result == "<confirmation-response>[]</confirmation-response>"


# ---------------------------------------------------------------------------
# _build_interrupt_ui_tools
# ---------------------------------------------------------------------------


def _make_config(ui_tools_name="show-yaml"):
    return {
        "configurable": {
            "request_metadata": {
                "ui_tools": {"name": ui_tools_name},
            },
        },
    }


def _make_interrupt_message(data):
    return f"<confirmation-response>{json.dumps(data)}</confirmation-response>"


@patch("app.services.agent.middleware.human_validation._dispatch_ui_tools")
def test_build_ui_tools_returns_empty_when_no_ui_tools_config(mock_dispatch):
    result = _build_interrupt_ui_tools(
        interrupt_message="<confirmation-response>{}</confirmation-response>",
        state={},
        config={"configurable": {}},
    )
    assert result == []
    mock_dispatch.assert_not_called()


@patch("app.services.agent.middleware.human_validation._dispatch_ui_tools")
def test_build_ui_tools_returns_empty_when_name_is_empty(mock_dispatch):
    config = {"configurable": {"request_metadata": {"ui_tools": {"name": ""}}}}
    result = _build_interrupt_ui_tools(
        interrupt_message="<confirmation-response>{}</confirmation-response>",
        state={},
        config=config,
    )
    assert result == []
    mock_dispatch.assert_not_called()


@patch("app.services.agent.middleware.human_validation._dispatch_ui_tools")
def test_build_ui_tools_returns_empty_for_external_type(mock_dispatch):
    data = {"type": "external", "name": "applyResource", "args": {"manifest": "..."}}
    result = _build_interrupt_ui_tools(
        interrupt_message=_make_interrupt_message(data),
        state={},
        config=_make_config(),
    )
    assert result == []
    mock_dispatch.assert_not_called()


@patch("app.services.agent.middleware.human_validation._dispatch_ui_tools")
def test_build_ui_tools_creates_show_yaml_for_create_type(mock_dispatch):
    data = {
        "type": "create",
        "resource": {"kind": "Deployment", "name": "nginx", "namespace": "default"},
        "payload": {"apiVersion": "apps/v1", "kind": "Deployment"},
    }
    result = _build_interrupt_ui_tools(
        interrupt_message=_make_interrupt_message(data),
        state={},
        config=_make_config(),
    )

    assert len(result) == 1
    assert result[0]["toolName"] == "show-yaml"
    assert result[0]["input"]["resourceKind"] == "Deployment"
    assert result[0]["input"]["resourceName"] == "nginx"
    assert result[0]["input"]["resourceNamespace"] == "default"
    assert result[0]["input"]["yaml"] == {"apiVersion": "apps/v1", "kind": "Deployment"}
    mock_dispatch.assert_not_called()


@patch("app.services.agent.middleware.human_validation._dispatch_ui_tools")
def test_build_ui_tools_creates_show_yaml_diff_for_update_type(mock_dispatch):
    data = {
        "type": "update",
        "resource": {"kind": "Service", "name": "my-svc"},
        "payload": {
            "original": {"spec": {"replicas": 1}},
            "patched": {"spec": {"replicas": 3}},
        },
    }
    result = _build_interrupt_ui_tools(
        interrupt_message=_make_interrupt_message(data),
        state={},
        config=_make_config(),
    )

    assert len(result) == 1
    assert result[0]["toolName"] == "show-yaml-diff"
    assert result[0]["input"]["original"] == {"spec": {"replicas": 1}}
    assert result[0]["input"]["patched"] == {"spec": {"replicas": 3}}
    mock_dispatch.assert_not_called()


@patch("app.services.agent.middleware.human_validation._dispatch_ui_tools")
def test_build_ui_tools_handles_list_data(mock_dispatch):
    data = [
        {
            "type": "create",
            "resource": {"kind": "Pod", "name": "test-pod"},
            "payload": {"kind": "Pod"},
        }
    ]
    result = _build_interrupt_ui_tools(
        interrupt_message=_make_interrupt_message(data),
        state={},
        config=_make_config(),
    )

    assert len(result) == 1
    assert result[0]["toolName"] == "show-yaml"
    assert result[0]["input"]["resourceKind"] == "Pod"


@patch("app.services.agent.middleware.human_validation._dispatch_ui_tools")
def test_build_ui_tools_filters_none_values(mock_dispatch):
    data = {
        "type": "create",
        "resource": {"kind": "Pod"},
        "payload": {},
    }
    result = _build_interrupt_ui_tools(
        interrupt_message=_make_interrupt_message(data),
        state={},
        config=_make_config(),
    )

    assert "resourceName" not in result[0]["input"]
    assert "resourceNamespace" not in result[0]["input"]


# ---------------------------------------------------------------------------
# human_validation_middleware (interrupt UI tools dispatch)
# ---------------------------------------------------------------------------


def _make_validation_request():
    request = MagicMock()
    request.state = {"selected_agent": {}}
    request.tool_call = {"name": "applyResource", "args": {}, "id": "call-1"}
    return request


_UPDATE_DATA = {
    "type": "update",
    "resource": {"kind": "Service", "name": "my-svc"},
    "payload": {"original": {"a": 1}, "patched": {"a": 2}},
}


@pytest.mark.asyncio
@patch("app.services.agent.middleware.human_validation._dispatch_ui_tools")
@patch("app.services.agent.middleware.human_validation.langgraph.types.interrupt")
@patch("app.services.agent.middleware.human_validation._should_interrupt", new_callable=AsyncMock)
@patch("app.services.agent.middleware.human_validation.get_config")
async def test_middleware_dispatches_ui_tools_when_interrupt_raised(
    mock_get_config, mock_should_interrupt, mock_interrupt, mock_dispatch
):
    mock_get_config.return_value = _make_config()
    mock_should_interrupt.return_value = _make_interrupt_message(_UPDATE_DATA)
    mock_interrupt.side_effect = GraphInterrupt(())
    handler = AsyncMock()

    middleware = human_validation_middleware({}, MagicMock(human_validation_tools=["applyResource"]))
    with pytest.raises(GraphInterrupt):
        await middleware.awrap_tool_call(_make_validation_request(), handler)

    mock_dispatch.assert_called_once()
    assert mock_dispatch.call_args.args[0][0]["toolName"] == "show-yaml-diff"
    handler.assert_not_called()


@pytest.mark.asyncio
@patch("app.services.agent.chat_events.dispatch_custom_event", new=MagicMock())
@patch("app.services.agent.middleware.human_validation._dispatch_ui_tools")
@patch("app.services.agent.middleware.human_validation.langgraph.types.interrupt")
@patch("app.services.agent.middleware.human_validation._should_interrupt", new_callable=AsyncMock)
@patch("app.services.agent.middleware.human_validation.get_config")
async def test_middleware_does_not_dispatch_ui_tools_on_resume(
    mock_get_config, mock_should_interrupt, mock_interrupt, mock_dispatch
):
    mock_get_config.return_value = _make_config()
    mock_should_interrupt.return_value = _make_interrupt_message(_UPDATE_DATA)
    mock_interrupt.return_value = "yes"
    handler = AsyncMock(return_value=ToolMessage(content="done", tool_call_id="call-1"))

    agent_config = MagicMock(human_validation_tools=["applyResource"])
    agent_config.name = "rancher"
    middleware = human_validation_middleware({}, agent_config)
    result = await middleware.awrap_tool_call(_make_validation_request(), handler)

    mock_dispatch.assert_not_called()
    handler.assert_awaited_once()
    assert result.additional_kwargs["confirmation"] is True
    assert result.additional_kwargs["ui_tools"][0]["toolName"] == "show-yaml-diff"


@pytest.mark.asyncio
@patch("app.services.agent.middleware.human_validation._dispatch_ui_tools")
@patch("app.services.agent.middleware.human_validation.langgraph.types.interrupt")
@patch("app.services.agent.middleware.human_validation.get_config")
async def test_middleware_no_changes_plan_skips_interrupt_and_tool(
    mock_get_config, mock_interrupt, mock_dispatch
):
    mock_get_config.return_value = _make_config()
    plan_tool = AsyncMock()
    plan_tool.ainvoke.return_value = [
        {"text": json.dumps({"type": "no_changes", "message": "role 'project-member' already granted, no changes needed"})}
    ]
    handler = AsyncMock()

    middleware = human_validation_middleware(
        {"applyResourcePlan": plan_tool}, MagicMock(human_validation_tools=["applyResource"])
    )
    result = await middleware.awrap_tool_call(_make_validation_request(), handler)

    mock_interrupt.assert_not_called()
    mock_dispatch.assert_not_called()
    handler.assert_not_called()
    assert isinstance(result, ToolMessage)
    assert result.content == "role 'project-member' already granted, no changes needed"
    assert result.tool_call_id == "call-1"
    assert result.name == "applyResource"
    assert "confirmation" not in result.additional_kwargs


@pytest.mark.asyncio
@patch("app.services.agent.chat_events.dispatch_custom_event", new=MagicMock())
@patch("app.services.agent.middleware.human_validation.langgraph.types.interrupt")
@patch("app.services.agent.middleware.human_validation.get_config")
async def test_middleware_normal_plan_still_interrupts(mock_get_config, mock_interrupt):
    mock_get_config.return_value = _make_config()
    plan_tool = AsyncMock()
    plan_tool.ainvoke.return_value = json.dumps([_UPDATE_DATA])
    mock_interrupt.return_value = "yes"
    handler = AsyncMock(return_value=ToolMessage(content="done", tool_call_id="call-1"))

    agent_config = MagicMock(human_validation_tools=["applyResource"])
    agent_config.name = "rancher"
    middleware = human_validation_middleware(
        {"applyResourcePlan": plan_tool}, agent_config
    )
    result = await middleware.awrap_tool_call(_make_validation_request(), handler)

    mock_interrupt.assert_called_once()
    assert mock_interrupt.call_args.args[0]["message"] == _make_interrupt_message([_UPDATE_DATA])
    handler.assert_awaited_once()
    assert result.content == "done"
    assert result.additional_kwargs["confirmation"] is True


@pytest.mark.asyncio
@patch("app.services.agent.middleware.human_validation.langgraph.types.interrupt")
@patch("app.services.agent.middleware.human_validation.get_config")
async def test_middleware_plan_error_returns_error_message(mock_get_config, mock_interrupt):
    mock_get_config.return_value = _make_config()
    plan_tool = AsyncMock()
    plan_tool.ainvoke.return_value = "plain text, not a plan"
    handler = AsyncMock()

    middleware = human_validation_middleware(
        {"applyResourcePlan": plan_tool}, MagicMock(human_validation_tools=["applyResource"])
    )
    result = await middleware.awrap_tool_call(_make_validation_request(), handler)

    mock_interrupt.assert_not_called()
    handler.assert_not_called()
    assert result.content.startswith("Could not prepare confirmation for tool 'applyResource'")


# ---------------------------------------------------------------------------
# _process_tool_result
# ---------------------------------------------------------------------------


@patch("app.services.agent.middleware.human_validation.dispatch_custom_event")
def test_process_tool_result_plain_string(mock_dispatch):
    content, mcp_response, mcp_data = _process_tool_result("plain text", {})

    assert content == "plain text"
    assert mcp_response is None
    assert mcp_data is None
    mock_dispatch.assert_not_called()


@patch("app.services.agent.middleware.human_validation.dispatch_custom_event")
def test_process_tool_result_json_without_llm_or_ui(mock_dispatch):
    data = {"pods": ["a", "b"]}
    content, mcp_response, mcp_data = _process_tool_result(json.dumps(data), {})

    assert content == json.dumps(data)
    assert mcp_response is None
    assert mcp_data == json.dumps(data)
    mock_dispatch.assert_not_called()
