"""Where A2A tasks are kept: in Postgres when Liz's storage is enabled, else in memory."""

import logging

from a2a.server.tasks import InMemoryTaskStore, TaskStore
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

_SCHEMES = ("postgresql://", "postgres://")
_ASYNC_DRIVER = "postgresql+psycopg_async://"


def sqlalchemy_url(connection_string: str) -> str:
    """Turn Liz's ``DB_CONNECTION_STRING`` into a SQLAlchemy URL using the psycopg 3 driver.

    Liz already depends on psycopg 3, so this needs no extra driver, and libpq-style
    query parameters such as ``sslmode`` carry over unchanged.
    """
    for scheme in _SCHEMES:
        if connection_string.startswith(scheme):
            return _ASYNC_DRIVER + connection_string[len(scheme):]
    raise ValueError("DB_CONNECTION_STRING must be a postgresql:// URL to store A2A tasks")


def create_task_store(db_enabled: bool, connection_string: str) -> tuple[TaskStore, AsyncEngine | None]:
    """Return the task store and the engine to dispose of at shutdown (None for memory).

    Follows the same switch as the chat checkpoints, so tasks and the conversations
    they resume persist together. Connections are opened lazily, on first use.
    """
    if not db_enabled:
        return InMemoryTaskStore(), None
    try:
        engine = create_async_engine(sqlalchemy_url(connection_string))
    except ValueError as e:
        logging.error("%s. A2A tasks will be kept in memory.", e)
        return InMemoryTaskStore(), None

    from a2a.server.tasks.database_task_store import DatabaseTaskStore

    return DatabaseTaskStore(engine), engine
