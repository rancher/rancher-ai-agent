"""Closing a stopped agent run so the thread stays valid for the next turn.

Cancelling a run can leave a tool call with no result, or a request with no reply.
Shared by every transport adapter (WebSocket, A2A).
"""

import uuid
from datetime import datetime

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from ...constants import STOP_CANCEL_REPLY, STOP_CONTEXT_REPLY
from .supervisor import SupervisorGraph


async def patch_tool_result(agent: CompiledStateGraph, config: dict, error_message: str) -> None:
    """
    Inject a ToolMessage into the graph state so that a pending tool_use has a
    matching tool_result. This prevents validation errors from the LLM on the
    next invocation when a tool call was interrupted (e.g. by an OAuth2 failure).
    """
    state = await agent.aget_state(config=config)
    if not state or not state.values.get("messages"):
        return
    last_msg = state.values["messages"][-1]
    tool_calls = getattr(last_msg, "tool_calls", None)
    if not tool_calls:
        return
    # Add a ToolMessage for each pending tool call
    tool_messages = [
        ToolMessage(content=error_message, tool_call_id=tc["id"], status="error")
        for tc in tool_calls
    ]
    await agent.aupdate_state(config=config, values={"messages": tool_messages})


# Planner state reset when a run is stopped, so stale subtasks are not resumed or
# mistaken for a subtask waiting for the user's answer on the next turn.
STOPPED_PLANNER_STATE = {
    "subtasks": [],
    "results": [],
    "awaiting_input": False,
    "cancelled": False,
    "retry": False,
    "feedback": [],
}


async def close_stopped_thread(agent: CompiledStateGraph, config: dict, force: bool = False) -> None:
    """
    Close a stopped turn in the LLM-facing ``messages`` of a thread.

    Cancelling a run can leave a pending tool call or a request with no reply. Both
    are sent back to the LLM on the next turn, which would then resume the abandoned
    request together with the new one. This patches any pending tool call and appends
    an AIMessage stating the request was stopped. Planner keys present in the state
    are reset too. Threads whose last message is already a final reply are untouched,
    unless ``force`` is set (e.g. a plan waiting for the user's answer to a question).
    """
    await patch_tool_result(agent, config, STOP_CANCEL_REPLY)

    state = await agent.aget_state(config=config)
    if not state or not state.values.get("messages"):
        return
    last_msg = state.values["messages"][-1]
    if not force and isinstance(last_msg, AIMessage) and not last_msg.tool_calls:
        return

    values = {
        key: value for key, value in STOPPED_PLANNER_STATE.items() if key in state.values
    }
    values["messages"] = [
        AIMessage(
            content=STOP_CONTEXT_REPLY,
            id=str(uuid.uuid4()),
            additional_kwargs={"stopped": True, "created_at": datetime.now().isoformat()},
        )
    ]
    await agent.aupdate_state(config=config, values=values)


async def close_stopped_run(agent: CompiledStateGraph | SupervisorGraph, config: dict, force: bool = False) -> None:
    """
    Close a stopped run in the target thread and in the threads of its child agents.

    The in-flight tool call of a supervisor or planner run lives in the child agent's
    own thread, namespaced as ``<thread_id>::child::<agent>`` by the supervisor and
    ``<thread_id>::planner::<agent>`` by the planner, so those are closed as well.
    ``force`` is passed to ``close_stopped_thread``.
    """
    await close_stopped_thread(agent, config, force)

    if not isinstance(agent, SupervisorGraph):
        return

    thread_id = config["configurable"]["thread_id"]
    for name, child in agent.child_agents.items():
        if not child or not child.agent:
            continue
        for namespace in ("child", "planner"):
            child_config = {
                **config,
                "configurable": {**config["configurable"], "thread_id": f"{thread_id}::{namespace}::{name}"},
            }
            await close_stopped_thread(child.agent, child_config, force)
