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
from a2a.server.tasks import TaskUpdater
from a2a.helpers.proto_helpers import new_task_from_user_message
from a2a.types import Message, Part
from fastapi import Request
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from starlette.requests import HTTPConnection

from ...dependencies import get_llm
from ..agent._constants import NeedsOauth2, NoAgentAvailableError
from ..agent.factory import build_agent
from ..agent.stopped_run import close_stopped_run
from ..agent.supervisor import SupervisorGraph
from ..llm import LLMNotConfiguredError
from ..agent.streaming import (
    extract_interrupt_value,
    extract_streaming_text,
    should_stream_text,
)

ARTIFACT_ID = "response"

BuildAgent = Callable[..., Awaitable[tuple[Any, list[dict]]]]


class RancherCallContextBuilder(DefaultServerCallContextBuilder):
    """Gives the executor the authenticated request: its cookies, app and user."""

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
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)

        if not context.current_task:
            await event_queue.enqueue_event(new_task_from_user_message(context.message))
        await updater.start_work()

        try:
            await self._run(context, connection, user_id, updater)
        except Exception as e:  # CancelledError is not an Exception, so cancellation still propagates
            logging.error("A2A task %s failed", context.task_id, exc_info=True)
            await updater.failed(_text(updater, _failure_message(e)))

    async def _run(self, context: RequestContext, connection: HTTPConnection, user_id: str, updater: TaskUpdater) -> None:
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
            await updater.failed(_text(updater, str(e)))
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
                await close_stopped_run(graph, config, force=True)
        input_data = _build_input(config, context.get_user_input(), resume)

        try:
            interrupted = await _stream(graph, input_data, config, updater)
        except NeedsOauth2 as e:
            await updater.requires_auth(_text(updater, _auth_message(e.agent_cfg.name)))
            return
        except asyncio.CancelledError:
            # Cancelled mid-run (e.g. by CancelTask): leave the thread valid for the next turn.
            await _close_cancelled_run(graph, config)
            raise

        if not interrupted:
            await updater.complete()


    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


async def _stream(graph, input_data, config, updater: TaskUpdater) -> bool:
    """Forward the graph's events to the task. Returns True if it stopped on an interrupt."""
    sent_text = False
    async for stream in graph.astream_events(
        input_data, config=config, stream_mode=["updates", "messages", "custom", "events"]
    ):
        event = stream["event"]
        if event == "on_chat_model_stream" and should_stream_text(stream):
            if text := extract_streaming_text(stream):
                await updater.add_artifact(
                    [Part(text=text)], artifact_id=ARTIFACT_ID, append=sent_text
                )
                sent_text = True
        elif event == "on_chain_stream":
            if prompt := extract_interrupt_value(stream):
                if sent_text:
                    await updater.add_artifact(
                        [], artifact_id=ARTIFACT_ID, append=True, last_chunk=True
                    )
                await updater.requires_input(_text(updater, prompt))
                return True

    if sent_text:
        await updater.add_artifact([], artifact_id=ARTIFACT_ID, append=True, last_chunk=True)
    return False


def _build_config(context: RequestContext, user_id: str, agent: str) -> dict:
    return {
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


def _build_input(config: dict, prompt: str, resume: bool) -> dict | Command:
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


async def _close_cancelled_run(graph, config: dict) -> None:
    try:
        await close_stopped_run(graph, config)
    except Exception:
        logging.error("Failed to close the cancelled run in thread %s",
                      config["configurable"]["thread_id"], exc_info=True)


def _text(updater: TaskUpdater, text: str) -> Message:
    return updater.new_agent_message([Part(text=text)])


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
