"""Exposes Liz as an A2A (Agent2Agent) agent. Off unless ``A2A_ENABLED=true``."""

import asyncio
import logging
import os
from collections.abc import Mapping

from a2a.server.context import ServerCallContext
from a2a.server.request_handlers import DefaultRequestHandlerV2
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.types import AgentCard
from fastapi import FastAPI
from google.protobuf.json_format import MessageToJson

from ..services.a2a.auth import A2AAuthMiddleware
from ..services.a2a.card import A2A_PATH, build_agent_card, build_public_card
from ..services.a2a.store import create_task_store
from ..services.a2a.executor import LizExecutor, RancherCallContextBuilder
from ..services.agent.factory import _load_agents_for_user as load_agents_for_user
from ..services.auth import _load_rancher_url as load_cluster_rancher_url
from ..services.auth import get_user_id_from_token


def a2a_enabled() -> bool:
    return os.environ.get("A2A_ENABLED", "false").lower() == "true"


def _base_url() -> str:
    return os.environ.get("A2A_BASE_URL") or os.environ.get("RANCHER_URL", "") or "http://localhost"


def _configured_rancher_url() -> str | None:
    """The Rancher URL from the environment only: safe to call while the app is being built."""
    return os.environ.get("RANCHER_URL", "").strip() or None


async def _rancher_url() -> str | None:
    """The Rancher URL, found the same way the rest of Liz finds it.

    The cluster lookup is a blocking call, so it runs on a request, in a thread,
    rather than while the app is imported.
    """
    return _configured_rancher_url() or await asyncio.to_thread(load_cluster_rancher_url)


async def _resolve_user(cookies: Mapping[str, str]) -> str | None:
    return await get_user_id_from_token(cookies)


def mount_a2a(app: FastAPI) -> None:
    """Add the A2A card and JSON-RPC routes to ``app`` when enabled."""
    if not a2a_enabled():
        return

    base_url = _base_url()
    task_store, app.state.a2a_engine = create_task_store(
        os.environ.get("DB_ENABLED", "false").lower() == "true",
        os.environ.get("DB_CONNECTION_STRING", ""),
    )
    public_card = build_public_card(base_url, _configured_rancher_url())
    logging.info("A2A is enabled. Agent Card served at /.well-known/agent-card.json:\n%s", MessageToJson(public_card))

    async def extended_card(_: AgentCard, call_context: ServerCallContext) -> AgentCard:
        configs = await load_agents_for_user(call_context.state["connection"])
        return build_agent_card(configs, base_url, rancher_url=await _rancher_url())

    async def public_card_modifier(_: AgentCard) -> AgentCard:
        return build_public_card(base_url, await _rancher_url())

    handler = DefaultRequestHandlerV2(
        agent_executor=LizExecutor(),
        task_store=task_store,
        agent_card=public_card,
        extended_agent_card=public_card,
        extended_card_modifier=extended_card,
    )
    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(public_card, card_modifier=public_card_modifier),
        jsonrpc_routes=create_jsonrpc_routes(
            handler, rpc_url=A2A_PATH, context_builder=RancherCallContextBuilder()
        ),
    )
    app.add_middleware(A2AAuthMiddleware, path_prefix=A2A_PATH, resolve_user=_resolve_user)
