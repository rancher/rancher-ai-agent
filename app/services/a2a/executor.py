"""Runs Liz's agent graph for A2A requests.

An A2A ``contextId`` is a Liz thread, a task is one run of the graph. A graph that
stops on an interrupt (human validation, plan approval) leaves its task in
``input-required``; the caller's next message resumes it.
"""

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.routes import DefaultServerCallContextBuilder
from a2a.auth.user import User
from a2a.server.tasks import TaskUpdater
from a2a.helpers.proto_helpers import new_task_from_user_message
from a2a.types import Message, Part, TaskState
from a2a.utils.constants import TERMINAL_TASK_STATES
from fastapi import Request
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from starlette.requests import HTTPConnection

from ...constants import STOP_REASON_PLANNING_MANUAL
from ...dependencies import get_llm
from ..agent._constants import NeedsOauth2, NoAgentAvailableError
from ..agent.factory import build_agent
from ..agent.stopped_run import (
    close_stopped_run,
    has_waiting_plan,
    manual_stop_reason,
    record_stopped_in_history,
)
from ..agent.supervisor import SupervisorGraph
from ..agent.tracing import tracing_callbacks
from ..llm import LLMNotConfiguredError
from ..agent.streaming import (
    extract_custom_event_text,
    extract_interrupt_value,
    extract_streaming_text,
    should_stream_text,
)
from .card import MARKDOWN

ARTIFACT_ID = "response"

BuildAgent = Callable[..., Awaitable[tuple[Any, list[dict]]]]


class RancherUser(User):
    """The Rancher user the auth middleware verified. The SDK scopes stored tasks by its name."""

    def __init__(self, user_id: str | None):
        self._user_id = user_id

    @property
    def is_authenticated(self) -> bool:
        return bool(self._user_id)

    @property
    def user_name(self) -> str:
        return self._user_id or ""


class RancherCallContextBuilder(DefaultServerCallContextBuilder):
    """Gives the executor the authenticated request: its cookies, app and user."""

    def build_user(self, request: Request) -> User:
        return RancherUser(request.scope.get("state", {}).get("user_id"))

    def build(self, request: Request):
        context = super().build(request)
        context.state["connection"] = request
        context.state["user_id"] = request.scope.get("state", {}).get("user_id")
        return context


class LizExecutor(AgentExecutor):
    def __init__(self, get_llm: Callable[[], Any] = get_llm, build: BuildAgent = build_agent):
        self._get_llm = get_llm
        self._build = build

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        connection: HTTPConnection = context.call_context.state["connection"]
        user_id: str = context.call_context.state["user_id"]
        updater = _updater_for(context, event_queue)

        # A message sent to a task that is still running is queued by the SDK and reaches us
        # once that task has finished. A finished task takes no more output, so running the
        # graph would use the agent's tools (with their side effects) for a reply nobody sees.
        if context.current_task and context.current_task.status.state in TERMINAL_TASK_STATES:
            logging.warning(
                "A2A task %s is already %s; not running the message sent to it. "
                "Clients should send follow-ups without a taskId unless the task is waiting for input.",
                context.task_id, TaskState.Name(context.current_task.status.state),
            )
            return

        if not context.current_task:
            await event_queue.enqueue_event(new_task_from_user_message(_required(context.message, "message")))
        await updater.start_work()

        try:
            await self._run(context, connection, user_id, updater)
        except Exception as e:  # CancelledError is not an Exception, so cancellation still propagates
            logging.error("A2A task %s failed", context.task_id, exc_info=True)
            await updater.failed(_text(updater, _failure_message(e)))

    async def _run(
        self, context: RequestContext, connection: HTTPConnection, user_id: str, updater: TaskUpdater
    ) -> None:
        if not await connection.app.memory_manager.can_access_thread(context.context_id, user_id):
            await updater.failed(_text(updater, "You do not have access to this conversation."))
            return

        try:
            llm = self._get_llm()
        except LLMNotConfiguredError as e:  # fixed text saying which setting is missing; any other error stays hidden
            await updater.failed(_text(updater, f"The language model is not configured: {e}"))
            return

        try:
            graph, agents = await self._build(llm=llm, connection=connection)
        except NoAgentAvailableError as e:
            logging.error("A2A task %s: no agent available: %s", context.task_id, e)
            await updater.failed(_text(updater, e.public_message))
            return
        except NeedsOauth2 as e:  # the only agent's MCP server wants the user to sign in
            await updater.requires_auth(_text(updater, _auth_message(e.agent_cfg.name)))
            return

        active = [a for a in agents if a.get("status") == "active"]
        single_agent = "" if isinstance(graph, SupervisorGraph) or len(active) != 1 else active[0]["name"]
        if single_agent and active[0].get("description") == "needs_oauth2":
            await updater.requires_auth(_text(updater, _auth_message(single_agent)))
            return

        config = _build_config(context, user_id, single_agent)

        # Only a reply to the task that raised an interrupt can answer it. A new task
        # finding one means that task was cancelled, so close it instead of resuming it.
        resume = False
        if (await graph.aget_state(config=config)).interrupts:
            resume = context.current_task is not None
            if not resume:
                plan_was_waiting = await has_waiting_plan(graph, config)
                await close_stopped_run(graph, config, force=True)
                if plan_was_waiting:
                    await _record_stopped(graph, config, "", STOP_REASON_PLANNING_MANUAL)
        input_data = _build_input(config, context.get_user_input(), resume)

        partial_text: list[str] = []
        try:
            interrupted = await _stream(graph, input_data, config, updater, partial_text)
        except NeedsOauth2 as e:
            await updater.requires_auth(_text(updater, _auth_message(e.agent_cfg.name)))
            return
        except asyncio.CancelledError:
            # Cancelled mid-run (e.g. by CancelTask): leave the thread valid for the next turn.
            await _close_cancelled_run(graph, config, "".join(partial_text))
            raise
        except Exception:
            # A failed tool call can leave the thread without its result, which would break the next turn.
            await _close_unfinished_run(graph, config)
            raise

        if not interrupted:
            await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await _updater_for(context, event_queue).cancel()


def _required[T](value: T | None, name: str) -> T:
    if value is None:
        raise ValueError(f"A2A request has no {name}")
    return value


def _updater_for(context: RequestContext, event_queue: EventQueue) -> TaskUpdater:
    return TaskUpdater(
        event_queue, _required(context.task_id, "task id"), _required(context.context_id, "context id")
    )


async def _stream(
    graph, input_data, config, updater: TaskUpdater, partial_text: list[str] | None = None
) -> bool:
    """Forward the graph's events to the task. Returns True if it stopped on an interrupt.

    If the graph fails part-way, the artifact of any text already sent is closed
    before the error propagates, so the caller is not left with an unfinished one.
    ``partial_text`` collects the text of the LLM call in progress; it is cleared when the
    call ends, since the middleware has stored the response by then, so it only holds
    text that would be lost if the run were cancelled.
    """
    sent_text = False
    try:
        async for stream in graph.astream_events(
            input_data, config=config, stream_mode=["updates", "messages", "custom", "events"]
        ):
            event = stream["event"]
            if event == "on_chat_model_stream" and should_stream_text(stream):
                if text := extract_streaming_text(stream):
                    await _send_text(updater, text, append=sent_text)
                    sent_text = True
                    if partial_text is not None:
                        partial_text.append(text)
            elif event == "on_chat_model_end":
                if partial_text is not None and should_stream_text(stream):
                    partial_text.clear()
            elif event == "on_custom_event":
                # Text the planner sends only as an event (its own reply, an error), which
                # the WebSocket forwards as it arrives. It starts a new paragraph.
                if text := extract_custom_event_text(stream):
                    await _send_text(updater, ("\n\n" if sent_text else "") + text, append=sent_text)
                    sent_text = True
            elif event == "on_chain_stream":
                if prompt := extract_interrupt_value(stream):
                    if sent_text:
                        sent_text = False
                        await _end_artifact(updater)
                    await updater.requires_input(_text(updater, prompt, markdown=True))
                    return True
    except Exception:
        if sent_text:
            await _end_artifact(updater)
        raise

    if sent_text:
        await _end_artifact(updater)
    return False


async def _send_text(updater: TaskUpdater, text: str, append: bool) -> None:
    await updater.add_artifact([_markdown(text)], artifact_id=ARTIFACT_ID, append=append)


async def _end_artifact(updater: TaskUpdater) -> None:
    await updater.add_artifact([], artifact_id=ARTIFACT_ID, append=True, last_chunk=True)


def _build_config(context: RequestContext, user_id: str, agent: str) -> RunnableConfig:
    config: RunnableConfig = {
        "configurable": {
            "thread_id": context.context_id,
            "user_id": user_id,
            "request_id": str(uuid.uuid4()),
            "agent": agent,
            "request_metadata": {
                "agent": agent,
                "user_input": context.get_user_input(),
                "context": {},
                "labels": None,
                "tags": None,
                "ui_tools": None,
            },
        },
        "recursion_limit": 50,  # same guard against runaway agents as the websocket
    }
    if callbacks := tracing_callbacks():
        config["callbacks"] = callbacks
    return config


def _build_input(config: RunnableConfig, prompt: str, resume: bool) -> dict | Command:
    if resume:
        return Command(resume=prompt)
    configurable = config["configurable"]
    return {
        "messages": [
            HumanMessage(
                content=prompt,
                additional_kwargs={
                    "request_id": configurable["request_id"],
                    "request_metadata": configurable["request_metadata"],
                    "created_at": datetime.now().isoformat(),
                },
            )
        ]
    }


async def _close_cancelled_run(graph, config: RunnableConfig, partial_text: str) -> None:
    """Close a run the caller cancelled and record it in the chat history, as the WebSocket does
    for a stop. Failures are logged, not raised, so they never hide the cancellation."""
    try:
        reason = await manual_stop_reason(graph, config)  # needs the plan, which closing clears
        await close_stopped_run(graph, config)
    except Exception:
        logging.error("Failed to close the cancelled run in thread %s",
                      config["configurable"]["thread_id"], exc_info=True)
        return
    await _record_stopped(graph, config, partial_text, reason)


async def _record_stopped(graph, config: RunnableConfig, partial_text: str, reason: str) -> None:
    try:
        await record_stopped_in_history(graph, config, partial_text, reason)
    except Exception:
        logging.error("Failed to record the stopped run in thread %s",
                      config["configurable"]["thread_id"], exc_info=True)


async def _close_unfinished_run(graph, config: RunnableConfig) -> None:
    """Repair the thread after a run that did not finish. A failure here is logged, not raised,
    so it never hides the cancellation or error being handled."""
    try:
        await close_stopped_run(graph, config)
    except Exception:
        logging.error("Failed to close the unfinished run in thread %s",
                      config["configurable"]["thread_id"], exc_info=True)


def _markdown(text: str) -> Part:
    """Text the agents wrote, which is Markdown, labelled so the caller can tell."""
    return Part(text=text, media_type=MARKDOWN)


def _text(updater: TaskUpdater, text: str, markdown: bool = False) -> Message:
    """An agent message: Liz's own notices are plain text, the agents' words are Markdown."""
    return updater.new_agent_message([_markdown(text) if markdown else Part(text=text)])


def _failure_message(error: Exception) -> str:
    """What the caller is told about an unexpected error: never the error's own text,
    which can carry endpoints, addresses or credentials. The details are in the log."""
    status = getattr(error, "status_code", None)
    prefix = f"The request failed (HTTP {status})." if isinstance(status, int) else "The request failed."
    return f"{prefix} See the Liz logs for details."


def _auth_message(agent_name: str) -> str:
    return (
        f"The '{agent_name}' agent needs you to sign in. "
        "Authenticate with it in the Rancher UI, then send your message again."
    )
