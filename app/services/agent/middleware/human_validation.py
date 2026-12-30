import json
import logging
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
import langgraph.types
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.callbacks.manager import dispatch_custom_event
from langchain_core.tools import BaseTool
from langgraph.config import get_config
from langgraph.errors import GraphInterrupt
from langgraph.types import Command

from .._constants import INTERRUPT_CANCEL_MESSAGE
from ..chat_events import chat_event
from ..loader import AgentConfig
from .ui_tools import _dispatch_ui_tools

# Value of the ``type`` field a planning tool returns to signal that the requested
# change is already in place (nothing to create, update or delete).
PLAN_NO_CHANGES_TYPE = "no_changes"
_DEFAULT_NO_CHANGES_MESSAGE = "No changes needed."


@dataclass(frozen=True)
class NoChangesPlan:
    """Returned by ``_should_interrupt`` when the planning tool reports nothing to change."""

    message: str


def human_validation_middleware(
    planning_tools_by_name: dict[str, BaseTool],
    agent_config: AgentConfig,
):
    """``@wrap_tool_call`` middleware that gates tool execution behind human confirmation.

    For each tool call the middleware:

    1. Checks whether the tool is listed in ``agent_config.human_validation_tools``.
    2. If so, invokes the corresponding planning tool (``<tool_name>Plan``) to produce
       a preview of the intended change (diff / manifest), then calls
       ``langgraph.types.interrupt()`` to pause the graph and surface the prompt to
       the client. Associated UI tools (e.g. YAML diff viewers) are dispatched via
       ``_dispatch_ui_tools`` only when the interrupt is first raised, not on resume.
    3. On resume, if the user answered anything other than ``"yes"`` the tool call is
       skipped and a ``ToolMessage`` with ``INTERRUPT_CANCEL_MESSAGE`` is returned so
       that ``cancel_human_validation_middleware`` can end the graph gracefully.
    4. On confirmation the real tool is executed.

    If the planning tool reports that no changes are needed (a JSON object with
    ``"type": "no_changes"``), no interrupt is raised, the real tool is not executed
    and a ``ToolMessage`` carrying the planning tool's message is returned instead.
    """

    @wrap_tool_call
    async def human_validation(
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        config = get_config()
        request_id = config.get("configurable", {}).get("request_id", "")
        state = request.state
        tool_call = request.tool_call

        additional_kwargs: dict = {
            "request_id": request_id,
            "selected_agent": state.get("selected_agent", {}),
        }

        human_validation_tools = getattr(agent_config, "human_validation_tools", [])
        try:
            interrupt_message = await _should_interrupt(human_validation_tools, tool_call, planning_tools_by_name)
        except Exception as e:
            # Return a ToolMessage (not raise) so the tool_use block keeps its matching
            # tool_result. Otherwise the checkpointed history has a dangling tool_use and
            # the next model call fails (e.g. Bedrock ValidationException).
            logging.exception(f"Failed to build confirmation plan for tool '{tool_call['name']}': {e}")
            return ToolMessage(
                content=f"Could not prepare confirmation for tool '{tool_call['name']}': {e}",
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
                additional_kwargs=additional_kwargs,
            )

        if isinstance(interrupt_message, NoChangesPlan):
            logging.debug(f"No changes needed for tool '{tool_call['name']}', skipping confirmation and execution")
            return ToolMessage(
                content=interrupt_message.message,
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
                additional_kwargs=additional_kwargs,
            )

        if interrupt_message:
            logging.debug(f"Confirmation interrupt triggered for tool '{tool_call['name']}'")
            ui_tools_list: list[dict] = []
            try:
                ui_tools_list = _build_interrupt_ui_tools(interrupt_message, state, config)
            except Exception as e:
                logging.debug(f"Could not build UI tools from interrupt message: {e}")
            additional_kwargs["ui_tools"] = ui_tools_list
            
            try:
                response = langgraph.types.interrupt({
                    "message": interrupt_message,
                    "ui_tools": ui_tools_list,
                })
            except GraphInterrupt:
                # First pass only: on resume the node re-runs and interrupt() returns the
                # answer instead of raising, so the UI tools are not dispatched a second time.
                if ui_tools_list:
                    _dispatch_ui_tools(ui_tools_list)
                raise
            additional_kwargs["interrupt_message"] = interrupt_message
            additional_kwargs["created_at"] = datetime.now().isoformat()

            if response != "yes":
                additional_kwargs["confirmation"] = False
                return ToolMessage(
                    content=INTERRUPT_CANCEL_MESSAGE,
                    name=tool_call["name"],
                    tool_call_id=tool_call["id"],
                    additional_kwargs=additional_kwargs,
                )

            additional_kwargs["confirmation"] = True

        try:
            logging.debug("calling tool")
            # A tool name invented by the LLM has no tool: nothing is called.
            with chat_event("tool", agent_config.name, tool=tool_call["name"]) if request.tool else nullcontext():
                result = await handler(request)
            logging.debug("tool call finished")

            if isinstance(result, ToolMessage):
                processed_content, mcp_response, mcp_data = _process_tool_result(result.content, state)
                result.content = processed_content
                if mcp_response:
                    additional_kwargs["mcp_response"] = mcp_response
                if mcp_data:
                    additional_kwargs["mcp_data"] = mcp_data
                result.additional_kwargs = {**result.additional_kwargs, **additional_kwargs}

            return result
        except ExceptionGroup as eg:
            err  = f"Unexpected error during tool call errors: {[str(err) for err in eg.exceptions]}"
            logging.error(f"Unexpected error during tool call: {err}")
            
            return ToolMessage(
                content=err,
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
                additional_kwargs=additional_kwargs,
            )
        except Exception as e:
            logging.error(f"unexpected error during tool call: {e}")
            return ToolMessage(
                content=f"unexpected error during tool call: {e}",
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
                additional_kwargs=additional_kwargs,
            )

    return human_validation


async def _should_interrupt(
    human_validation_tools: list[str],
    tool_call: dict,
    planning_tools_by_name: dict[str, BaseTool],
) -> str | NoChangesPlan:
    """Return a confirmation prompt if *tool_call* requires human validation, else ``''``.

    If no ``<tool_name>Plan`` planning tool exists, a generic ``external`` payload
    with the tool name and args is returned instead of a plan preview.

    If the planning tool returns ``{"type": "no_changes", "message": "..."}``, a
    ``NoChangesPlan`` is returned so the caller can skip both the confirmation and
    the tool execution.
    """
    for tool_name in human_validation_tools:
        if tool_name == tool_call["name"]:
            plan_tool_name = tool_call["name"] + "Plan"
            plan_tool = planning_tools_by_name.get(plan_tool_name)
            if plan_tool is None:
                safe_response = json.dumps({
                    "type": "external",
                    "name": tool_name,
                    "args": tool_call["args"],
                })
                return f"<confirmation-response>{safe_response}</confirmation-response>"
            plan_response = await plan_tool.ainvoke(tool_call["args"])

            if isinstance(plan_response, list) and plan_response:
                if isinstance(plan_response[0], dict) and "text" in plan_response[0]:
                    plan_response = plan_response[0]["text"]

            try:
                parsed_plan = json.loads(plan_response)
            except (json.JSONDecodeError, TypeError):
                raise Exception(
                    f"Invalid plan response for tool '{tool_call['name']}': {plan_response}"
                )
            if isinstance(parsed_plan, dict) and parsed_plan.get("type") == PLAN_NO_CHANGES_TYPE:
                message = parsed_plan.get("message")
                if not isinstance(message, str) or not message:
                    message = _DEFAULT_NO_CHANGES_MESSAGE
                return NoChangesPlan(message=message)
            safe_response = json.dumps(parsed_plan)
            return f"<confirmation-response>{safe_response}</confirmation-response>"
    return ""


def _build_interrupt_ui_tools(
    interrupt_message: str,
    state: dict,
    config: dict,
) -> list[dict]:
    """Build preprocessed UI tools from the interrupt payload (without dispatching them)."""
    ui_tools_list: list[dict] = []

    request_metadata = config.get("configurable", {}).get("request_metadata", {})
    ui_tools_config = request_metadata.get("ui_tools", {})
    name = ui_tools_config.get("name", "")
    if not name:
        return ui_tools_list

    data = json.loads(
        interrupt_message.strip("<confirmation-response></confirmation-response>")
    )
    if isinstance(data, list) and len(data) > 0:
        data = data[0]

    if data.get("type") == "external":
        return ui_tools_list

    resource = data.get("resource", {})
    tool_input: dict = {
        "resourceKind": resource.get("kind"),
        "resourceName": resource.get("name"),
        "resourceNamespace": resource.get("namespace"),
    }
    ui_tool_name = "show-yaml"

    if data.get("type") == "create":
        tool_input["yaml"] = data.get("payload", {})
    else:
        ui_tool_name = "show-yaml-diff"
        tool_input["original"] = data.get("payload", {}).get("original")
        tool_input["patched"] = data.get("payload", {}).get("patched")

    tool_input = {k: v for k, v in tool_input.items() if v is not None}

    return [{"toolName": ui_tool_name, "input": tool_input}]

def _process_tool_result(tool_result: str | list, state: dict) -> tuple[str, str | None, str | None]:
    """Process the raw tool result, extracting UI context and doc links if present.

    Returns:
        ``(processed_result, mcp_response, mcp_data)`` where *mcp_response* is the
        uiContext wrapper (``None`` if absent) and *mcp_data* is the full raw JSON
        returned by the MCP server (``None`` if the result is not valid JSON).
    """
    mcp_response = None
    mcp_data = None
    try:
        if isinstance(tool_result, list) and tool_result:
            if isinstance(tool_result[0], dict) and "text" in tool_result[0]:
                tool_result = tool_result[0]["text"]

        json_result = json.loads(tool_result)

        if isinstance(json_result, dict) and "llm" in json_result:
            mcp_data = convert_to_string_if_needed(json_result["llm"])
        else:
            mcp_data = tool_result if isinstance(tool_result, str) else json.dumps(json_result)

        if "uiContext" in json_result:
            mcp_response = f"<mcp-response>{json.dumps(json_result['uiContext'])}</mcp-response>"
            dispatch_custom_event("ui_context", mcp_response)
        llm_result = json_result.get("llm", json_result) if isinstance(json_result, dict) else json_result
        return convert_to_string_if_needed(llm_result), mcp_response, mcp_data
    except (json.JSONDecodeError, TypeError):
        return tool_result, mcp_response, mcp_data


def convert_to_string_if_needed(var):
    """Convert dicts and lists to JSON strings; pass through everything else."""
    if isinstance(var, (dict, list)):
        return json.dumps(var)
    return var
