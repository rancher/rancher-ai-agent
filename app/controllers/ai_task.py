"""
Kubernetes operator controller for AITask custom resources.

An AITask is one execution of an AITaskDefinition (created by the scheduler).
For each new AITask this controller builds an agent from the agents listed in
the task (a supervisor when there are several, a single agent when there is one)
and invokes it with the task prompt, using the unattended AITask system prompts.
The agents call their MCP servers with an agent token of the definition's CIBA grant
(``spec.ciba``, ``services/aitask_grant.py``).

The outcome (report or error, and the proposed changes) is stored in the LangGraph store
under ``AITASK_STORE_NAMESPACE`` keyed by the AITask uid.

Human validation: runs never pause. A tool that needs confirmation is not executed, the change
is recorded as a proposal instead (``status.proposedChanges``), and a user applies it later
from the follow-up chat. See ``services/aitask_runner.py``.
"""

import os

import aiosqlite
import kopf
from langchain_core.messages import HumanMessage
from langgraph.store.base import BaseStore
from psycopg_pool import AsyncConnectionPool

from ..services.agent import aitask_proposals
from ..services.aitask_runner import (
    build_task_graph,
    fail_record,
    finish_run,
    new_record,
    now,
    parse_result,  # noqa: F401 (re-exported)
    save_record,
    status_patch,
    task_id,
    task_token,
)
from ..services.llm import LLMManager
from ..services.memory import create_sqlite_store, create_store, postgres_enabled, sqlite_store_enabled, sqlite_store_path
from ..constants import AITASK_STORE_NAMESPACE  # noqa: F401

_FINISHED_PHASES = ("Succeeded", "Failed")

# Store and pool owned by the kopf event loop (see on_startup).
_store: BaseStore | None = None
_db_pool: AsyncConnectionPool | None = None
_sqlite_conn: aiosqlite.Connection | None = None


@kopf.on.startup()
async def on_startup(logger, **kwargs):
    """Create the LangGraph store on the kopf event loop (the FastAPI pool can't be shared across loops)."""
    global _store, _db_pool, _sqlite_conn
    if postgres_enabled():
        _db_pool = AsyncConnectionPool(
            conninfo=os.environ.get("DB_CONNECTION_STRING", ""),
            max_size=5,
            kwargs={"autocommit": True},
            open=False,
        )
        await _db_pool.open()
        _store = await create_store(_db_pool)
        backend = "postgres"
    elif sqlite_store_enabled():
        _store, _sqlite_conn = await create_sqlite_store(sqlite_store_path())
        backend = "sqlite"
    else:
        _store = await create_store(None)
        backend = "in-memory"
    logger.info(f"AITask store initialized ({backend})")


@kopf.on.cleanup()
async def on_cleanup(**kwargs):
    global _store, _db_pool, _sqlite_conn
    if _db_pool:
        await _db_pool.close()
    if _sqlite_conn:
        await _sqlite_conn.close()
    _db_pool = None
    _sqlite_conn = None
    _store = None


def _now() -> str:
    return now()


async def _save_result(uid: str, value: dict, logger) -> None:
    await save_record(_store, uid, value)


@kopf.on.resume('ai.cattle.io', 'v1alpha1', 'aitasks', timeout=3600.0)
@kopf.on.create('ai.cattle.io', 'v1alpha1', 'aitasks', timeout=3600.0)
async def run_ai_task(spec, status, name, namespace, uid, logger, patch, **kwargs):
    """
    Execute an AITask: build a supervisor (or single agent) from spec.agents,
    call it with spec.prompt and store the outcome in the LangGraph store.

    Changes that need human validation are proposed, not applied (``status.proposedChanges``).
    """
    status = status or {}
    phase = status.get('phase')
    if phase in _FINISHED_PHASES or phase == 'Running':
        # Already handled (e.g. operator restart); do not run twice.
        logger.info(f"AITask {namespace}/{name} already in phase {phase}, skipping")
        return

    record = new_record(name, spec)
    patch.status['phase'] = 'Running'
    patch.status['startTime'] = record["startTime"]

    try:
        token = await task_token(namespace, spec)
        graph, config, agents_metadata = await build_task_graph(LLMManager.get_instance(), record["agents"], uid, token)
        logger.info(f"AITask {namespace}/{name}: running with agents {[a['name'] for a in agents_metadata]}")
        result = await graph.ainvoke({"messages": [HumanMessage(content=record["prompt"])]}, config)
        await finish_run(graph, config, record, result)
        if record["phase"] == "Failed":
            logger.warning(f"AITask {namespace}/{name} failed: {record['error']}")
        else:
            logger.info(
                f"AITask {namespace}/{name} succeeded with result {record['result']}, "
                f"{len(record['proposals'])} proposed change(s)"
            )
    except Exception as e:
        logger.exception(f"AITask {namespace}/{name} failed")
        # Keep what was proposed before the failure, so it can still be reviewed.
        record["proposals"] = record.get("proposals") or aitask_proposals.pop(task_id(uid))
        fail_record(record, str(e))

    await _save_result(uid, record, logger)
    patch.status.update(status_patch(record))
