"""Closing a stopped agent run so the thread stays valid for the next turn.

Cancelling a run can leave a tool call with no result, or a request with no reply.
Shared by every transport adapter (WebSocket, A2A).
"""

import uuid
from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from ...constants import (
    STOP_CANCEL_REPLY,
    STOP_CONTEXT_REPLY,
    STOP_REASON_MESSAGE_MANUAL,
    STOP_REASON_PLANNING_MANUAL,
)
from .supervisor import SupervisorGraph


async def patch_tool_result(agent: CompiledStateGraph | SupervisorGraph, config: RunnableConfig, error_message: str) -> None:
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


async def close_stopped_thread(agent: CompiledStateGraph | SupervisorGraph, config: RunnableConfig, force: bool = False) -> None:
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


async def close_stopped_run(agent: CompiledStateGraph | SupervisorGraph, config: RunnableConfig, force: bool = False) -> None:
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
            child_config: RunnableConfig = {
                **config,
                "configurable": {**config["configurable"], "thread_id": f"{thread_id}::{namespace}::{name}"},
            }
            await close_stopped_thread(child.agent, child_config, force)


async def manual_stop_reason(agent: CompiledStateGraph | SupervisorGraph, config: RunnableConfig) -> str:
    """
    The reason to record when the user stops a run: a planning stop if a plan with
    subtasks is in progress, else a plain message stop. Call it before the run is closed,
    which clears the plan.
    """
    if isinstance(agent, SupervisorGraph):
        state = await agent.aget_state(config=config)
        if state and state.values.get("subtasks"):
            return STOP_REASON_PLANNING_MANUAL
    return STOP_REASON_MESSAGE_MANUAL


async def has_waiting_plan(agent: CompiledStateGraph | SupervisorGraph, config: RunnableConfig) -> bool:
    """
    Whether a plan is waiting for the user: on an interrupt (plan approval or a child
    agent's confirmation), or for the answer to a question asked by a subtask.
    """
    if not isinstance(agent, SupervisorGraph):
        return False
    state = await agent.aget_state(config=config)
    if not state or not state.values.get("subtasks"):
        return False
    return bool(state.interrupts or state.values.get("awaiting_input"))


async def record_stopped_in_history(agent: CompiledStateGraph, config: RunnableConfig, partial_text: str, reason: str) -> None:
    """
    Record a stopped execution in ``messages_history`` so it shows up in the chat history.

    Cancelling a run skips the MessagesHistoryMiddleware hooks, so the user's
    message may be missing from the history and the partial answer is lost.
    This adds the request's HumanMessage (if missing) and an AIMessage with the
    partial streamed text flagged with ``stopped=<reason>``. Only ``messages_history``
    is updated, so the stopped turn is not sent back to the LLM.
    """
    state = await agent.aget_state(config=config)
    if not state:
        return

    # messages_history is a LastValue channel: the full list must be written.
    history = list(state.values.get("messages_history", []))
    history_ids = {getattr(m, "id", None) for m in history}

    request_id = config["configurable"].get("request_id")
    for msg in state.values.get("messages", []):
        if (
            isinstance(msg, HumanMessage)
            and msg.additional_kwargs.get("request_id") == request_id
            and msg.id not in history_ids
        ):
            history.append(msg)

    # A single stored message yields up to two rows in the memory endpoint (partial text, then
    # an empty "stopped" marker). See MemoryManager.fetch_messages in services/memory.py. Keep both in sync.
    history.append(
        AIMessage(
            content=partial_text,
            additional_kwargs={
                "stopped": reason,
                "created_at": datetime.now().isoformat(),
                "request_metadata": config["configurable"].get("request_metadata", {}),
            },
        )
    )
    await agent.aupdate_state(config=config, values={"messages_history": history})
