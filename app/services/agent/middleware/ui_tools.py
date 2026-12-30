import json
import logging
from typing import Any

from langchain.agents.middleware import AgentState, after_agent
from langchain.messages import AIMessage, ToolMessage
from langchain_core.callbacks.manager import adispatch_custom_event, dispatch_custom_event
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables.config import RunnableConfig
from langgraph.config import get_config
from langgraph.runtime import Runtime

from ...ui_tools.selector import create_ui_tools_selector
from ..chat_events import chat_event
from .token_usage import merge_usage, usage_update_from_response


def ui_tools_middleware(llm: BaseChatModel, only_when_direct: bool = False):
    """After-agent middleware: dispatch UI tools when agent produces a final answer (no tool calls).

    Args:
        llm: The language model used for UI tools selection.
        only_when_direct: When True, the middleware only executes if the agent is
            the direct target of the request (config["configurable"]["agent"] is set).
            This is used by child agents to avoid dispatching UI tools when invoked
            by the supervisor (the supervisor has its own ui_tools middleware).
            When False (default), the middleware always executes — used by the supervisor.
    """

    @after_agent
    async def ui_tools_dispatch(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        last_message = state["messages"][-1] if state["messages"] else None
        if not isinstance(last_message, AIMessage):
            return None

        config = get_config()

        if only_when_direct and not config.get("configurable", {}).get("agent"):
            return None

        ui_tools_list, usage = await _dispatch_ui_tools_event(llm, state, config)

        result: dict[str, Any] = {}

        if ui_tools_list:
            request_id = config.get("configurable", {}).get("request_id")
            if request_id:
                last_message.additional_kwargs["ui_tools"] = ui_tools_list
                result["messages"] = [last_message]
                history = state.get("messages_history", [])
                if history:
                    msg_id = getattr(last_message, "id", None)
                    updated_history = [
                        last_message if getattr(m, "id", None) == msg_id else m
                        for m in history
                    ]
                    result["messages_history"] = updated_history

        # The selector call spends tokens even when it selects no tools.
        if usage:
            result["token_usage"] = merge_usage(state.get("token_usage"), usage)

        return result or None

    return ui_tools_dispatch


def _dispatch_ui_tools(tools: list[dict]) -> None:
    """Dispatch a ``ui_tools`` custom event with the given tools list."""
    try:
        ui_tools_json = json.dumps(tools)
        ui_tools_event = f"<ui-tools>{ui_tools_json}</ui-tools>"
        dispatch_custom_event("ui_tools", ui_tools_event)
        logging.debug(f"Dispatched {len(tools)} UI tool(s): {[t.get('toolName') for t in tools]}")
    except Exception as e:
        logging.error(f"Error dispatching UI tools: {e}", exc_info=True)


async def _dispatch_ui_tools_event(
    llm: BaseChatModel,
    state: AgentState[Any],
    config: RunnableConfig,
) -> tuple[list[dict], dict | None]:
    """Select and dispatch UI tools based on the current conversation state.

    Returns:
        A ``(ui_tools_list, token_usage_update)`` tuple. The usage update may be present
        even when the list is empty, since the selection LLM call still spent tokens.
    """
    try:
        request_metadata = config.get("configurable", {}).get("request_metadata", {})
        ui_tools_config = request_metadata.get("ui_tools", {})

        logging.debug(f"_dispatch_ui_tools_event: config={ui_tools_config}")

        selector = create_ui_tools_selector(llm, ui_tools_config)
        if not selector:
            return [], None

        with chat_event("ui-tools", "") as event:
            await adispatch_custom_event("notify_processing", "<processing-ui-tools/>")

            context = _collect_context_until_human(state)

            mcp_response = _collect_all_mcp_responses(state)
            mcp_data = _find_last_mcp_data(state)

            ui_tools_list = await selector.select_tools(
                context=context,
                mcp_response=mcp_response,
                mcp_data=mcp_data,
            )

            _dispatch_ui_tools(ui_tools_list)
            usage = usage_update_from_response(selector.last_response, "ui-tools")
            event.tokens = sum(entry["total_tokens"] for entry in (usage or {}).values())
        return ui_tools_list, usage
    except Exception as e:
        logging.error(f"Error dispatching UI tools event: {e}", exc_info=True)
        return [], None


def _collect_all_mcp_responses(state: AgentState[Any]) -> str | None:
    """Collect the last 10 unique ``mcp_response`` values from ToolMessages."""
    responses: list[str] = []
    for msg in reversed(state.get("messages", [])):
        if len(responses) >= 10:
            break
        if isinstance(msg, ToolMessage):
            mcp = getattr(msg, "additional_kwargs", {}).get("mcp_response")
            if not mcp:
                artifact = getattr(msg, "artifact", None) or {}
                mcp = artifact.get("mcp_response")
            if mcp and mcp not in responses:
                responses.append(mcp)
    responses.reverse()
    return "\n".join(responses) if responses else None


def _find_last_mcp_data(state: AgentState[Any]) -> str | None:
    """Return the last ``mcp_data`` (full MCP server response) from ToolMessages since the last HumanMessage."""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            break
        if isinstance(msg, ToolMessage):
            data = getattr(msg, "additional_kwargs", {}).get("mcp_data")
            if not data:
                artifact = getattr(msg, "artifact", None) or {}
                data = artifact.get("mcp_data")
            if data:
                return data
    return None


def _collect_context_until_human(state: AgentState[Any]) -> str:
    """Collect all messages from the end of the conversation back to (and including) the last HumanMessage."""
    parts = []
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            additional_kwargs = msg.additional_kwargs if hasattr(msg, "additional_kwargs") else {}
            if "request_metadata" in additional_kwargs:
                rm = additional_kwargs["request_metadata"]
                user_input = rm.get("user_input", "")
                context = rm.get("context", {})
                parts.append(f"[User Message]: {user_input} - ui context: {context}")
            else:
                parts.append(f"[User Message]: {getattr(msg, 'text', str(msg.content))}")
            break
        elif isinstance(msg, AIMessage):
            parts.append(f"[Assistant Message]: {getattr(msg, 'text', str(msg.content))}")
        elif isinstance(msg, ToolMessage):
            content = _extract_tool_text(msg.content)
            parts.append(f"[Tool Result ({msg.name})]: {content}")

    parts.reverse()
    return "\n".join(parts)


def _extract_tool_text(content: str | list[str | dict[str, Any]]) -> str:
    """Extract only text content from tool results, stripping reasoning and metadata."""
    if not isinstance(content, str):
        texts = [
            item["text"] if isinstance(item, dict) and item.get("type") == "text" and item.get("text") else str(item)
            for item in content
        ]
        return "\n".join(texts)
    try:
        parsed = json.loads(content)
        if isinstance(parsed, list):
            texts = []
            for item in parsed:
                if isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
                    texts.append(item["text"])
            if texts:
                return "\n".join(texts)
        elif isinstance(parsed, dict):
            if "text" in parsed:
                return parsed["text"]
            return json.dumps(parsed)
    except (json.JSONDecodeError, TypeError):
        pass
    return content
