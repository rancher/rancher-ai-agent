import os
import uuid
import logging
import json
import asyncio
from datetime import datetime
from typing import Annotated, Any

from ..dependencies import get_llm
from ..services.agent._constants import NoAgentAvailableError, NeedsOauth2
from ..services.agent.factory import build_agent, reload_agent_tools
from ..services.agent.loader import load_agent_configs
from ..services.agent.supervisor import SupervisorGraph
from ..services.agent.planner import format_stopped_plan_event
from ..services.oauth2 import handle_oauth_authentication
from ..services.oauth2.models import OAuth2Canceled
from dataclasses import dataclass
from fastapi import APIRouter
from fastapi import  WebSocket, WebSocketDisconnect, Depends, Query
from starlette.websockets import WebSocketState
from langgraph.graph.state import CompiledStateGraph
from langfuse.langchain import CallbackHandler
from langchain_core.language_models.llms import BaseLanguageModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from ..services.auth import get_user_id_from_token
from ..services.aitask_chat import (
    AITaskChat,
    TaskNotFinished,
    aitask_chat_id,
    build_seed_messages,
    resolve_aitask_chat,
    session_token,
)
from ..services import aitask_approval, ciba
from ..services.aitask_runner import load_record
from ..services.rbac import AccessDenied, NotFound, RBACError
from ..constants import (
    AITASK_SEED_KWARG,
    LABEL_VALUE_PATTERN,
    agentic_tasks_enabled,
    CONTEXT_PARAMETERS_SUFFIX,
    STOP_TAG,
    STOP_CANCEL_REPLY,
    STOP_CONTEXT_REPLY,
    STOP_REASON_MESSAGE_MANUAL,
    STOP_REASON_PLANNING_MANUAL,
    STOP_REASON_NEW_REQUEST,
)

router = APIRouter()

def build_chat_metadata(thread_id: str, agents_metadata: list[dict], websocket: WebSocket) -> str:
    """
    Builds the chat metadata to be sent to the client upon WebSocket connection.
    This can include information about available agents, tools, storage type or any other relevant data
    that the client might need to know before starting the conversation.

    Returns:
        A dictionary containing the chat metadata.
    """
    storage_type = websocket.app.memory_manager.storage_type.value
    agents = json.dumps(agents_metadata)

    return f'<chat-metadata>{{"chatId": "{thread_id}", "agents": {agents}, "storageType": "{storage_type}"}}</chat-metadata>'

@dataclass
class WebSocketRequest:
    """Represents a parsed WebSocket request from the client."""
    prompt: str
    user_input: str
    context: dict
    tags: list[str] = None
    labels: dict = None
    agent: str = ""
    ui_tools: dict = None

@router.websocket("/v1/ws/messages")
@router.websocket("/v1/ws/messages/{thread_id}")
async def websocket_endpoint(
    websocket: WebSocket,
    thread_id: str = None,
    llm: BaseLanguageModel = Depends(get_llm),
    aitask: Annotated[str | None, Query(max_length=63, pattern=LABEL_VALUE_PATTERN)] = None,
):
    """
    WebSocket endpoint for the agent.
    
    Accepts a WebSocket connection, sets up the agent and
    handles the back-and-forth communication with the client.

    With ``?aitask=<name>`` the conversation is the user's follow-up on that AITask
    run: the thread id is derived from the task and the user (``thread_id`` is
    ignored), and the first turn starts from the task prompt and output. If the
    task is waiting for human validation, the confirmation prompt is sent on
    connect and the user's next message is the answer, which resumes the task run.
    """
    
    user_id = await get_user_id_from_token(websocket.cookies)
    
    if not thread_id:
        thread_id = str(uuid.uuid4())
    
    await websocket.accept()
    logging.debug("ws/messages connection opened")

    aitask_chat: AITaskChat | None = None
    if aitask:
        try:
            thread_id, aitask_chat = await _resolve_aitask_chat(websocket, aitask, user_id)
        except _AITaskChatError as e:
            logging.warning(f"Cannot open follow-up chat on AITask {aitask}: {e}")
            await websocket.send_text(f'<chat-error>{json.dumps({"message": str(e)})}</chat-error>')
            await websocket.close()
            return

    logging.debug(f"Starting websocket session with thread_id: {thread_id}, user_id: {user_id}")
    
    try:
        agent, agents_metadata =  await build_agent(llm=llm, websocket=websocket) 
    except NoAgentAvailableError as e:
        logging.error(f"Error creating agent: {e}")
        await websocket.send_text(f'<chat-error>{json.dumps({"message": str(e)})}</chat-error>')
        await websocket.close()
        return

    await websocket.send_text(build_chat_metadata(thread_id, agents_metadata, websocket))

    # In single-agent mode (no supervisor), store the agent name so that
    # the ui_tools middleware knows the child is the direct target.
    single_agent_name = ""
    active_agents = [m for m in agents_metadata if m.get("status") == "active"]
    if not isinstance(agent, SupervisorGraph) and len(active_agents) == 1:
        single_agent_name = active_agents[0].get("name", "")
        if active_agents[0].get("description") == "needs_oauth2":
            await websocket.send_text("<message>")
            agent = await _handle_single_agent_oauth(llm, single_agent_name, agent, websocket)
            await websocket.send_text("</message>")

    base_config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id,
        },
    }

    # Seed of an AITask follow-up, added to the first turn of a still empty thread.
    pending_seed: list[BaseMessage] = []
    if aitask_chat:
        pending_seed = await _initial_seed(agent, base_config, aitask_chat.seed_messages)
        if aitask_chat.pending:
            await _send_pending_validation(websocket, aitask_chat.pending)

    if os.environ.get("LANGFUSE_SECRET_KEY") and os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_HOST"):
        langfuse_handler = CallbackHandler()
        base_config["callbacks"] = [langfuse_handler]

    # While an execution runs, _call_agent reads the socket to detect a new message.
    # If one arrives, the run is cancelled and that already-read message is returned
    # here so it is processed as the next request instead of being lost.
    next_request = None

    while True:
        ws_request = None
        message_opened = True
        try:
            request = next_request if next_request is not None else await websocket.receive_text()
            next_request = None
            request_id = str(uuid.uuid4())

            ws_request = _parse_websocket_request(request)
            if aitask_chat and aitask_chat.pending:
                # The message answers the task's pending validation. The answer sends its
                # own complete <message> blocks.
                message_opened = False
                if STOP_TAG in (ws_request.tags or []):
                    continue
                aitask_chat = await _answer_aitask_validation(websocket, llm, aitask_chat, ws_request.prompt, user_id)
                if aitask_chat is None:
                    await websocket.close()
                    break
                pending_seed = await _initial_seed(agent, base_config, aitask_chat.seed_messages)
                continue
            if STOP_TAG in (ws_request.tags or []):
                # Nothing is running, but a plan waiting for the user's input must be cancelled.
                config = _build_config(base_config, request_id, ws_request)
                message_opened = await _cancel_waiting_plan(agent, config, websocket)
                continue
            if not ws_request.agent and single_agent_name:
                ws_request.agent = single_agent_name
            config = _build_config(base_config, request_id, ws_request)
            target_agent, target_config = await _resolve_target_agent(agent, config, ws_request, websocket, llm)
            if not target_agent:
                continue
            input_data = await _build_input_data(target_agent, target_config, ws_request, pending_seed)
            if not isinstance(input_data, Command):
                pending_seed = []

            # A run can need OAuth2 several times (e.g. a plan whose subtasks use
            # different agents), so authenticate and resume until it completes.
            # The <message> opened by the first call (or reopened by the planner between
            # subtasks) is still open when the run resumes, so only the first call opens one.
            open_message = True
            while True:
                try:
                    next_request = await _call_agent(
                        agent=target_agent,
                        input_data=input_data,
                        config=target_config,
                        websocket=websocket,
                        open_message=open_message)
                    break
                except NeedsOauth2 as e:
                    try:
                        await handle_oauth_authentication(e.agent_cfg.name, websocket)
                    except OAuth2Canceled as oauth_err:
                        logging.debug(f"OAuth2 authentication cancelled: {oauth_err}")
                        await _patch_tool_result(target_agent, target_config, "OAuth2 authentication was cancelled by the user.")
                        break
                    except Exception as oauth_err:
                        logging.error(f"OAuth2 authentication failed")
                        await websocket.send_text(f'<auth-error>{json.dumps({"message": str(oauth_err)})}</auth-error>')
                        await _patch_tool_result(target_agent, target_config, f"OAuth2 authentication failed: {oauth_err}")
                        break

                    child_graph = await reload_agent_tools(llm, e.agent_cfg, websocket)
                    if isinstance(agent, SupervisorGraph):
                        child_agent_obj = agent.child_agents.get(e.agent_cfg.name)
                        if child_agent_obj:
                            child_agent_obj.needs_oauth2 = False
                            child_agent_obj.agent = child_graph
                    else:
                        agent = child_graph
                    logging.debug(f"Successfully authenticated and reloaded agent '{e.agent_cfg.name}'")

                    # Resume the agent from its last checkpoint (the tool call that
                    # triggered OAuth). Passing None lets LangGraph retry from the
                    # saved state rather than starting a new turn.
                    input_data = None
                    open_message = False

        except WebSocketDisconnect:
            logging.debug(f"Client disconnected.")

            break

        except Exception as e:
            logging.error(f"An error occurred: {e}", exc_info=True)
            if websocket.client_state == WebSocketState.CONNECTED:
                await websocket.send_text(f'<error>{json.dumps({"message": str(e)})}</error>')
            else:
                break
        finally:
            if message_opened and websocket.client_state == WebSocketState.CONNECTED:
                await websocket.send_text("</message>")

class _AITaskChatError(Exception):
    """A follow-up chat on an AITask can't be opened. The message is sent to the client."""
    pass


async def _resolve_aitask_chat(websocket: WebSocket, name: str, user_id: str | None) -> tuple[str, AITaskChat]:
    """
    Resolve the user's follow-up conversation on AITask *name*.

    The task is read through Rancher as the user, so the user must be allowed to
    get it. Returns the thread id of the conversation and the task's chat state
    (seed messages, or the pending validation).

    Raises:
        _AITaskChatError: If the feature is off, the user is unknown, the task is not
            accessible or has not finished.
    """
    if not agentic_tasks_enabled():
        raise _AITaskChatError("Agentic tasks are not enabled.")
    token = session_token(websocket.cookies)
    if not token or not user_id:
        raise _AITaskChatError("Unauthorized.")
    try:
        chat = await resolve_aitask_chat(token, websocket.app.memory_manager.get_store(), name)
    except AccessDenied:
        raise _AITaskChatError(f"You are not allowed to access AITask {name}.")
    except NotFound:
        raise _AITaskChatError(f"AITask {name} not found.")
    except TaskNotFinished:
        raise _AITaskChatError(f"AITask {name} has not finished yet.")
    except RBACError:
        raise _AITaskChatError("Unable to verify permissions with Rancher.")
    except Exception as e:
        logging.error(f"Error loading AITask {name} for a follow-up chat: {e}", exc_info=True)
        raise _AITaskChatError(f"Unable to load AITask {name}.")
    return aitask_chat_id(chat.uid, user_id), chat


async def _initial_seed(agent, config: dict, seed_messages: list[BaseMessage]) -> list[BaseMessage]:
    """*seed_messages* if the conversation thread is still empty, otherwise nothing."""
    if not seed_messages:
        return []
    state = await agent.aget_state(config=config)
    if state and state.values.get("messages"):
        return []
    return seed_messages


class _TolerantSender:
    """
    Sends to a websocket and drops the messages once it is gone, so a resumed
    AITask run streamed to the client always completes even if the client leaves.
    """

    def __init__(self, websocket: WebSocket):
        self._websocket = websocket
        self.closed = False

    async def send_text(self, data: str) -> None:
        if self.closed:
            return
        try:
            await self._websocket.send_text(data)
        except Exception:
            logging.debug("Client gone while streaming a resumed AITask run")
            self.closed = True


async def _send_message(websocket, text: str) -> None:
    """Send *text* as a complete ``<message>`` (the tags are separate frames)."""
    await websocket.send_text("<message>")
    await websocket.send_text(text)
    await websocket.send_text("</message>")


async def _send_pending_validation(websocket, pending: dict) -> None:
    """Send the confirmation prompt of a pending validation (with who must approve it, for CIBA tasks)."""
    ciba_request = pending.get("ciba") or {}
    if ciba_request:
        await _send_message(
            websocket,
            f"The task waits for {ciba_request.get('approver')} to approve this step "
            f"(approval request {ciba_request.get('requestId')}, expires at {ciba_request.get('expiresAt')}).",
        )
    await _send_message(websocket, pending.get("message", ""))


async def _refresh_aitask_chat(websocket: WebSocket, chat: AITaskChat, notice: str) -> AITaskChat | None:
    """
    Reload AITask *chat* after its validation was answered by someone else.

    Sends *notice* and, if the task waits for a new validation, its prompt.
    Returns the new chat state, or None if the task is running again (the socket
    is then closed: there is nothing to follow up on yet).
    """
    await _send_message(websocket, notice)
    try:
        chat = await resolve_aitask_chat(
            session_token(websocket.cookies), websocket.app.memory_manager.get_store(), chat.name,
        )
    except TaskNotFinished:
        await _send_message(websocket, f"AITask {chat.name} is running again. Reopen it when it has finished.")
        return None
    if chat.pending:
        await _send_pending_validation(websocket, chat.pending)
    else:
        await _send_message(websocket, f"AITask {chat.name} has finished, you can now continue the conversation.")
    return chat


async def _answer_aitask_validation(
    websocket: WebSocket,
    llm: BaseLanguageModel,
    chat: AITaskChat,
    response: str,
    user_id: str | None,
) -> AITaskChat | None:
    """
    Answer the pending validation of AITask *chat* with *response* and resume the
    task run, streaming it to the client.

    The user's decision ("yes" approves, anything else denies) is relayed to Rancher
    as a CIBA decision with the user's own login token, so only the approver can
    decide. The run is then resumed here with the agent token of the approval.
    Returns the new chat state: still pending (a new validation was requested, or
    the answer was refused), or finished with its seed messages.
    Returns None if the socket must be closed.
    """
    store = websocket.app.memory_manager.get_store()
    pending = chat.pending or {}
    validation_id = pending.get("id", "")

    record = await load_record(store, chat.uid) or {}
    pending = record.get("pendingValidation") or {}
    if pending.get("id") != validation_id:
        return await _refresh_aitask_chat(websocket, chat, "This validation was already answered.")

    approver = (pending.get("ciba") or {}).get("approver") or ((chat.task.get("spec") or {}).get("ciba") or {}).get("approver")
    sender = _TolerantSender(websocket)
    try:
        record = await aitask_approval.answer_from_chat(
            session_token(websocket.cookies), pending, response.strip().lower() == "yes",
            store, llm, _streamer(sender),
        )
    except ciba.CibaNotFound:
        await websocket.send_text(f'<error>{json.dumps({"message": f"Only {approver} can approve AITask {chat.name}, or the request is no longer pending."})}</error>')
        return chat
    except aitask_approval.ApprovalNotPending as e:
        return await _refresh_aitask_chat(websocket, chat, f"{e}.")
    except ciba.CibaError as e:
        logging.error(f"Unable to relay the decision on AITask {chat.name} to Rancher: {e}")
        await websocket.send_text(f'<error>{json.dumps({"message": str(e)})}</error>')
        return chat
    return await _after_resume(chat, record, sender)


async def _after_resume(chat: AITaskChat, record: dict, sender) -> AITaskChat:
    """The chat state after the run of *chat* was resumed in the chat, with *record* as outcome."""
    if record.get("pendingValidation"):
        # The new confirmation prompt was streamed with the run.
        return AITaskChat(name=chat.name, uid=chat.uid, task=chat.task, record=record, pending=record["pendingValidation"])

    if record.get("phase") == "Failed":
        await _send_message(sender, f'The task failed: {record.get("error") or "unknown error"}')
    return AITaskChat(
        name=chat.name, uid=chat.uid, task=chat.task, record=record,
        seed_messages=build_seed_messages(chat.task, record),
    )


def _streamer(sender: "_TolerantSender"):
    async def stream(graph, input_data, config):
        await sender.send_text("<message>")
        try:
            await _stream_agent_events(graph, input_data, config, sender)
        finally:
            await sender.send_text("</message>")
    return stream


async def _handle_single_agent_oauth(
    llm: BaseLanguageModel,
    agent_name: str,
    agent: CompiledStateGraph,
    websocket: WebSocket,
) -> CompiledStateGraph:
    """
    Handles OAuth2 authentication and tool reload for a single agent that requires it.

    Loads the agent config, authenticates, and rebuilds the agent graph with fresh tools.
    Returns the original agent unchanged if authentication fails.
    """
    agent_configs = load_agent_configs()
    agent_cfg = next((cfg for cfg in agent_configs if cfg.name == agent_name), None)
    try:
        await handle_oauth_authentication(agent_name, websocket)
        return await reload_agent_tools(llm, agent_cfg, websocket)
    except OAuth2Canceled as e:
        logging.debug(f"OAuth2 authentication cancelled: {e}")
        return agent
    except Exception as e:
        logging.error(f"OAuth2 authentication failed")
        await websocket.send_text(f'<auth-error>{json.dumps({"message": str(e)})}</auth-error>')
        return agent


async def _patch_tool_result(agent: CompiledStateGraph, config: dict, error_message: str) -> None:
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
_STOPPED_PLANNER_STATE = {
    "subtasks": [],
    "results": [],
    "awaiting_input": False,
    "cancelled": False,
    "retry": False,
    "feedback": [],
}


async def _close_stopped_thread(agent: CompiledStateGraph, config: dict, force: bool = False) -> None:
    """
    Close a stopped turn in the LLM-facing ``messages`` of a thread.

    Cancelling a run can leave a pending tool call or a request with no reply. Both
    are sent back to the LLM on the next turn, which would then resume the abandoned
    request together with the new one. This patches any pending tool call and appends
    an AIMessage stating the request was stopped. Planner keys present in the state
    are reset too. Threads whose last message is already a final reply are untouched,
    unless ``force`` is set (e.g. a plan waiting for the user's answer to a question).
    """
    await _patch_tool_result(agent, config, STOP_CANCEL_REPLY)

    state = await agent.aget_state(config=config)
    if not state or not state.values.get("messages"):
        return
    last_msg = state.values["messages"][-1]
    if not force and isinstance(last_msg, AIMessage) and not last_msg.tool_calls:
        return

    values = {
        key: value for key, value in _STOPPED_PLANNER_STATE.items() if key in state.values
    }
    values["messages"] = [
        AIMessage(
            content=STOP_CONTEXT_REPLY,
            id=str(uuid.uuid4()),
            additional_kwargs={"stopped": True, "created_at": datetime.now().isoformat()},
        )
    ]
    await agent.aupdate_state(config=config, values=values)


async def _close_stopped_run(agent: CompiledStateGraph | SupervisorGraph, config: dict, force: bool = False) -> None:
    """
    Close a stopped run in the target thread and in the threads of its child agents.

    The in-flight tool call of a supervisor or planner run lives in the child agent's
    own thread, namespaced as ``<thread_id>::child::<agent>`` by the supervisor and
    ``<thread_id>::planner::<agent>`` by the planner, so those are closed as well.
    ``force`` is passed to ``_close_stopped_thread``.
    """
    await _close_stopped_thread(agent, config, force)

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
            await _close_stopped_thread(child.agent, child_config, force)


async def _send_stopped_plan_event(agent: CompiledStateGraph | SupervisorGraph, config: dict, websocket: WebSocket) -> None:
    """
    Notify the client that the plan in the agent's thread was cancelled by a stop.

    Must run before the planner state is reset by ``_close_stopped_run``. Agents that
    are not planners have no ``subtasks`` in their state, so nothing is sent.
    """
    state = await agent.aget_state(config=config)
    if not state:
        return
    if event := format_stopped_plan_event(state.values.get("subtasks")):
        await websocket.send_text(event)


async def _cancel_waiting_plan(agent: CompiledStateGraph | SupervisorGraph, config: dict, websocket: WebSocket) -> bool:
    """
    Cancel a plan that is waiting for the user when a stop arrives while nothing runs.

    A plan waits either on an interrupt (plan approval or a child agent's confirmation)
    or for the answer to a question asked by a subtask (``awaiting_input``). Without
    cancelling it, the user's next message would be taken as that answer. The client is
    sent the cancelled ``<plan>`` and a stop message inside a ``<message>`` block.

    Returns:
        True if a plan was cancelled and a ``<message>`` was opened (the caller closes it).
    """
    if not isinstance(agent, SupervisorGraph):
        return False
    state = await agent.aget_state(config=config)
    if not state or not state.values.get("subtasks"):
        return False
    if not (state.interrupts or state.values.get("awaiting_input")):
        return False

    await websocket.send_text("<message>")
    await _send_stopped_plan_event(agent, config, websocket)
    await _close_stopped_run(agent, config, force=True)
    await _record_stopped_in_history(agent, config, "", STOP_REASON_PLANNING_MANUAL)
    await websocket.send_text(_build_stop_reply(STOP_REASON_PLANNING_MANUAL))

    return True


async def _record_stopped_in_history(agent: CompiledStateGraph, config: dict, partial_text: str, reason: str) -> None:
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
        if msg.id in history_ids:
            continue
        # The seed of an AITask follow-up is part of the first turn's input.
        if msg.additional_kwargs.get(AITASK_SEED_KWARG) or (
            isinstance(msg, HumanMessage) and msg.additional_kwargs.get("request_id") == request_id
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


async def _call_agent(
    agent: CompiledStateGraph,
    input_data: Any,
    config: dict,
    websocket: WebSocket,
    open_message: bool = True,
) -> str | None:
    """
    Streams the agent's response to a WebSocket connection, handling interruptions.

    The streaming runs as a cancellable task that is raced against an incoming
    WebSocket message. If any message arrives while the agent is running, the
    streaming task is cancelled (which aborts the in-flight LLM/tool call) and the
    stopped turn is closed in the agent's (and its child agents') threads so the next
    turn stays valid and does not resume the abandoned request.
    The stopped run is recorded in ``messages_history`` and the client is notified
    with a stop message carrying the reason. If the message carries the ``STOP_TAG``
    tag it is just a stop request (``message-manual-stop``); otherwise it is a new request
    that preempts the current run (``new-request``).

    Args:
        agent: The compiled LangGraph agent.
        input_data: The input data for the agent's run.
        config: The run configuration.
        websocket: The WebSocket connection.
        open_message: Whether to open a new ``<message>``. False when resuming a run
            after OAuth2, since the run's current message is still open.

    Returns:
        The raw message that preempted the run so the caller can process it next,
        or None if the run completed or was stopped.
    """

    if open_message:
        await websocket.send_text("<message>")

    partial_text: list[str] = []
    stream_task = asyncio.create_task(
        _stream_agent_events(agent, input_data, config, websocket, partial_text)
    )
    receiver_task = asyncio.create_task(websocket.receive_text())

    try:
        done, _ = await asyncio.wait(
            {stream_task, receiver_task},
            return_when=asyncio.FIRST_COMPLETED,
        )

        if stream_task in done:
            # Streaming finished (or raised); stop listening for new messages.
            await _cancel_task(receiver_task)
            # Re-raise any exception from the stream (e.g. NeedsOauth2) so the
            # endpoint's error/OAuth handling still fires.
            stream_task.result()
            return None

        # receiver_task completed: retrieve the message (may raise
        # WebSocketDisconnect, which propagates to the endpoint's handler).
        message = receiver_task.result()
        await _cancel_task(stream_task)
        await _send_stopped_plan_event(agent, config, websocket)
        
        # Check for plan in progress BEFORE clearing state
        is_user_stop = STOP_TAG in (_parse_websocket_request(message).tags or [])
        reason = STOP_REASON_MESSAGE_MANUAL
        if is_user_stop:
            # Only use planning-stop if there's an actual plan with subtasks in progress
            if isinstance(agent, SupervisorGraph):
                state = await agent.aget_state(config=config)
                if state and state.values.get("subtasks"):
                    reason = STOP_REASON_PLANNING_MANUAL
        else:
            reason = STOP_REASON_NEW_REQUEST
        
        await _close_stopped_run(agent, config)
        await _record_stopped_in_history(agent, config, "".join(partial_text), reason)
        await websocket.send_text(_build_stop_reply(reason))

        if is_user_stop:
            logging.debug("Received stop message; cancelled agent execution.")
            return None

        logging.debug("Received new message mid-run; cancelled agent execution to process it.")
        return message
    finally:
        await _cancel_task(stream_task)
        await _cancel_task(receiver_task)


async def _cancel_task(task: asyncio.Task) -> None:
    """
    Cancel a task and await it, suppressing the resulting ``CancelledError``.

    Awaiting the cancelled task ensures the cancellation fully unwinds (aborting
    any in-flight LLM/tool call or WebSocket receive) and that any pending
    exception is retrieved so asyncio does not emit a "never retrieved" warning.
    """
    if task.done():
        # Retrieve any exception to avoid an "exception never retrieved" warning.
        # A cancelled task raises CancelledError from .exception(), so guard for it.
        if not task.cancelled():
            task.exception()
        return
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):
        pass


async def _stream_agent_events(
    agent: CompiledStateGraph,
    input_data: Any,
    config: dict,
    websocket: WebSocket,
    partial_text: list[str] | None = None,
) -> None:
    """
    Streams the agent's events to a WebSocket connection.

    Args:
        agent: The compiled LangGraph agent.
        input_data: The input data for the agent's run.
        config: The run configuration.
        websocket: The WebSocket connection.
        partial_text: Optional buffer collecting the text streamed by the LLM call
            in progress. It is cleared when the call ends, since the middleware
            has then stored the response, so it only holds text that would be
            lost if the run were cancelled.
    """

    async for stream in agent.astream_events(
        input_data,
        config=config,
        stream_mode=["updates", "messages", "custom", "events"],
    ):
        if stream["event"] == "on_chat_model_stream":
            if not _should_stream_text(stream):
                continue
            if text := _extract_streaming_text(stream):
                await websocket.send_text(text)
                if partial_text is not None:
                    partial_text.append(text)

        if stream["event"] == "on_chat_model_end":
            if partial_text is not None and _should_stream_text(stream):
                partial_text.clear()

        if stream["event"] == "on_custom_event":
            event_data = stream.get("data", "")
            # Send custom events as-is (they should already be formatted)
            if isinstance(event_data, str):
                await websocket.send_text(event_data)
            else:
                await websocket.send_text(json.dumps(event_data))
    
        if stream["event"] == "on_chain_stream":
            if interrupt_value := _extract_interrupt_value(stream):
                await websocket.send_text(interrupt_value)


def _should_stream_text(stream: dict) -> bool:
    """
    Determines whether a chat model stream event should be forwarded to the WebSocket.

    Returns False when:
    - The event is tagged ``no-stream``: used by internal LLM calls (e.g. UI-tools
      selection) that should never surface as visible text to the user.
    - The event metadata marks it as coming from the summarization middleware
      (``lc_source == "summarization"``): the SummarizationMiddleware compresses old
      messages in the background and its LLM output is not part of the conversation.
    """
    # Internal calls tagged explicitly as non-streamable
    if "no-stream" in stream.get("tags", []):
        return False

    # Background summarization calls from SummarizationMiddleware
    if stream.get("metadata", {}).get("lc_source") == "summarization":
        return False

    return True


def _extract_streaming_text(stream: dict) -> str | None:
    """
    Extracts text content from a chat model stream event.
        
    Args:
        stream: The stream event dictionary from astream_events.
        
    Returns:
        The extracted text content, or None if not applicable.
    """

    
    chunk = stream.get("data", {}).get("chunk")
    if not chunk or not chunk.content:
        return None
    
    return _extract_text_from_chunk_content(chunk.content)

def _extract_interrupt_value(stream: dict) -> str | None:
    """
    Extracts the interrupt value from a chain stream event.
    
    LangGraph sends interrupt signals through on_chain_stream events with a specific
    structure: data.chunk is a tuple like ("updates", {"__interrupt__": [Interrupt(...)]})
    
    Args:
        stream: The stream event dictionary from astream_events.
        
    Returns:
        The interrupt value string if present, None otherwise.
    """
    data = stream.get("data")
    if not isinstance(data, dict):
        return None
    
    chunk = data.get("chunk")
    if not isinstance(chunk, (list, tuple)) or len(chunk) < 2:
        return None
    
    if chunk[0] != "updates":
        return None
    
    updates = chunk[1]
    if not isinstance(updates, dict):
        return None
    
    interrupts = updates.get("__interrupt__", [])
    if not interrupts:
        return None
    
    value = interrupts[0].value
    if value is None:
        return None
    if isinstance(value, dict):
        return value.get("message") or json.dumps(value)
    if isinstance(value, str):
        return value or None
    return json.dumps(value)
    
def _extract_text_from_chunk_content(chunk_content: Any) -> str:
    """
    Extracts the text content from a chunk received from the LLM.

    This function handles different formats that LLMs might return:
    1. A list of dictionaries, where each dictionary contains a 'text' key.
       This is common for models like Gemini that might structure their output.
    2. A single dictionary with a 'text' key.
    3. A simple string or other direct content.

    Args:
        chunk_content: The content field from an LLM chunk.

    Returns:
        str: The extracted text content, or an empty string if no text is found.
    """
    if isinstance(chunk_content, list):
        return "".join([item.get("text", "") for item in chunk_content if isinstance(item, dict)])
    elif isinstance(chunk_content, dict) and "text" in chunk_content:
        return chunk_content["text"]
    
    return str(chunk_content) if chunk_content is not None else ""

def _parse_websocket_request(request: str) -> WebSocketRequest:
    """
    Parses the incoming websocket request and enriches the prompt with context.

    The request can be a JSON string with 'prompt', 'context', 'agent', and 'uiTools' keys,
    or a plain text string. If context is provided, it will be appended to the
    prompt to guide tool call parameter population.

    Args:
        request: The raw request string from the websocket.

    Returns:
        A WebSocketRequest object containing the parsed data with enriched prompt.
    """
    try:
        json_request = json.loads(request)
        user_input = json_request.get("prompt", "")
        context = json_request.get("context", {})
        
        # Enrich prompt with context if present
        prompt = user_input
        if context:
            context_parts = [f"{key}:{value}" for key, value in context.items()]
            context_suffix = (
                CONTEXT_PARAMETERS_SUFFIX
                + "Only include parameters relevant to the user's request "
                "(e.g., omit namespace for cluster-wide operations). \n"
                f"Parameters (separated by ;): \n {';'.join(context_parts)};"
            )
            prompt += context_suffix
        
        return WebSocketRequest(
            prompt=prompt,
            user_input=user_input,
            context=context,
            tags=json_request.get("tags", []),
            labels=json_request.get("labels", {}),
            agent=json_request.get("agent", ""),
            ui_tools=json_request.get("tools", {})
        )
    except json.JSONDecodeError:
        return WebSocketRequest(
            prompt=request,
            user_input="",
            context={},
            tags=[],
            labels={},
            agent="",
            ui_tools={}
        )

def _build_config(base_config: dict, request_id: str, ws_request: WebSocketRequest) -> dict:
    """
    Builds the configuration dictionary for an agent run.
    
    Merges base configuration with request-specific settings including:
    - request_id for tracking individual requests
    - agent selection (if specified)
    - ui_tools configuration (name and list of tools sent from the client)
    
    Args:
        base_config: The base configuration with thread_id and user_id.
        request_id: Unique identifier for this request.
        ws_request: The parsed WebSocket request.
        
    Returns:
        A configuration dictionary ready for agent.astream_events.
    """
    config = {
        **base_config,
        "configurable": {**base_config["configurable"]},
        "recursion_limit": 50, # Prevent infinite recursion in case of misbehaving agents
    }

    config["configurable"]["request_id"] = request_id
    config["configurable"]["request_metadata"] = {
        "agent": ws_request.agent,
        "user_input": ws_request.user_input,
        "context": ws_request.context,
        "labels": ws_request.labels,
        "tags": ws_request.tags,
        "ui_tools": ws_request.ui_tools
    }

    if ws_request.agent:
        config["configurable"]["agent"] = ws_request.agent
    else:
        config["configurable"]["agent"] = ""

    return config

async def _resolve_target_agent(
    agent: CompiledStateGraph | SupervisorGraph,
    config: dict,
    ws_request: WebSocketRequest,
    websocket: WebSocket,
    llm: BaseLanguageModel
) -> tuple[CompiledStateGraph | None, dict]:
    """
    Resolve which agent to call based on the request.

    If ws_request.agent names a known child agent, returns that child's compiled graph
    along with a config using the namespaced thread_id ``<parent>::child::<agent>`` (matching
    the convention used by the supervisor). Otherwise, returns the supervisor agent and the original config.

    If the supervisor thread is waiting on an interrupt, the answer must resume the graph that
    raised it, so the agent of the interrupted turn is used instead of ``ws_request.agent`` (the
    client sends the child agent's name when answering a confirmation raised via the supervisor).

    Args:
        agent: The supervisor (or single-agent) compiled graph.
        config: The current run config.
        ws_request: The parsed WebSocket request.

    Returns:
        A tuple of (target agent graph, config for that agent).
    """
    requested_agent = ws_request.agent
    if isinstance(agent, SupervisorGraph):
        state = await agent.aget_state(config=config)
        if state and state.interrupts:
            requested_agent = _get_interrupted_turn_agent(state)
    if not requested_agent:
        return agent, config

    if not hasattr(agent, "child_agents") or requested_agent not in agent.child_agents:
        logging.debug(f"Requested agent '{requested_agent}' not found in child_agents, falling back to supervisor")
        return agent, config

    child_agent = agent.child_agents[requested_agent]
    if child_agent and child_agent.needs_oauth2:
        await websocket.send_text("<message>")
        try:
            await handle_oauth_authentication(child_agent.config.name, websocket)
        except OAuth2Canceled as e:
            logging.debug(f"OAuth2 authentication cancelled: {e}")
            return None, config
        except Exception as e:
            logging.error(f"OAuth2 authentication failed")
            await websocket.send_text(f'<auth-error>{json.dumps({"message": str(e)})}</auth-error>')

            return None, config
        
        await websocket.send_text("</message>")
        child_agent.agent = await reload_agent_tools(llm, child_agent.config, websocket)
        child_agent.needs_oauth2 = False


    return child_agent.agent, config


async def _build_input_data(
    agent: CompiledStateGraph,
    config: dict,
    ws_request: WebSocketRequest,
    seed_messages: list[BaseMessage] | None = None,
) -> dict | Command:
    """
    Builds the input data for the agent, handling interrupt resumption.
    
    If the agent is waiting on an interrupt, resumes with the user's response.
    Otherwise, creates a new user message, preceded by ``seed_messages`` if given
    (the task prompt and output a follow-up conversation on an AITask starts with).
    
    Args:
        agent: The compiled LangGraph agent.
        config: The configuration dictionary for the agent run.
        ws_request: The parsed WebSocket request.
        seed_messages: Messages to add before the user message.
        
    Returns:
        Either a Command to resume an interrupt, or a messages dict for a new turn.
    """
    state = await agent.aget_state(config=config)
    
    if state.interrupts:
        _restore_ui_tools_metadata(config, state)
        return Command(resume=ws_request.prompt)

    input_messages = [
        *(seed_messages or []),
        HumanMessage(
            content=ws_request.prompt,
            additional_kwargs={
                "request_id": config["configurable"]["request_id"],
                "request_metadata": config["configurable"]["request_metadata"],
                "created_at": datetime.now().isoformat()
            }
        )
    ]

    if not seed_messages:
        return {"messages": input_messages}

    # Graphs that keep messages_history with MessagesHistoryMiddleware copy the seed from
    # messages (and ignore this key); the planner graph only records what it is given.
    return {
        "messages": input_messages,
        "messages_history": list(seed_messages),
    }

def _build_stop_reply(reason: str) -> str:
    """Builds the message sent to the client when a running execution has been stopped."""
    return f"<stop-message>{json.dumps({'reason': reason})}</stop-message>"


def _restore_ui_tools_metadata(config: dict, state) -> None:
    """Restore ``request_metadata.ui_tools`` from the interrupted turn on resume.

    When the client answers a human-validation interrupt (e.g. ``"yes"``) it usually
    omits the original ``tools`` payload, so ``_build_config`` rebuilds
    ``request_metadata.ui_tools`` as empty. Any agent invoked later in the same turn
    (e.g. a second agent in a multi-agent run) would then receive no UI tools config,
    producing an empty confirmation preview. This restores the UI tools from the last
    HumanMessage of the interrupted turn when the client did not resend them.
    """
    request_metadata = config.setdefault("configurable", {}).setdefault("request_metadata", {})
    if request_metadata.get("ui_tools"):
        return

    for msg in reversed(state.values.get("messages", [])):
        if isinstance(msg, HumanMessage):
            previous = (getattr(msg, "additional_kwargs", {}) or {}).get("request_metadata", {})
            previous_ui_tools = previous.get("ui_tools")
            if previous_ui_tools:
                request_metadata["ui_tools"] = previous_ui_tools
            break


def _get_interrupted_turn_agent(state) -> str:
    """Return the agent requested by the HumanMessage that started the interrupted turn ("" for the supervisor)."""
    for msg in reversed(state.values.get("messages", [])):
        if isinstance(msg, HumanMessage):
            request_metadata = (getattr(msg, "additional_kwargs", {}) or {}).get("request_metadata", {})
            return request_metadata.get("agent") or ""
    return ""
