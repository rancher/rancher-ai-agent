import pytest
from a2a.server.tasks import InMemoryTaskStore
from a2a.server.tasks.database_task_store import DatabaseTaskStore

from app.services.a2a.store import create_task_store, sqlalchemy_url


def test_postgresql_url_uses_the_async_psycopg_driver():
    assert sqlalchemy_url("postgresql://u:p@db:5432/liz") == "postgresql+psycopg_async://u:p@db:5432/liz"


def test_postgres_scheme_alias_is_accepted():
    assert sqlalchemy_url("postgres://u:p@db/liz") == "postgresql+psycopg_async://u:p@db/liz"


def test_query_parameters_are_kept():
    url = sqlalchemy_url("postgresql://u:p@db/liz?sslmode=require")

    assert url == "postgresql+psycopg_async://u:p@db/liz?sslmode=require"


@pytest.mark.parametrize("bad", ["", "host=db dbname=liz", "mysql://u:p@db/liz"])
def test_anything_but_a_postgres_url_is_rejected(bad):
    with pytest.raises(ValueError):
        sqlalchemy_url(bad)


def test_tasks_are_kept_in_memory_when_storage_is_disabled():
    store, engine = create_task_store(False, "postgresql://u:p@db/liz")

    assert isinstance(store, InMemoryTaskStore)
    assert engine is None


def test_tasks_are_stored_in_postgres_when_storage_is_enabled():
    store, engine = create_task_store(True, "postgresql://u:p@db/liz")

    assert isinstance(store, DatabaseTaskStore)
    assert engine is not None
    assert engine.url.drivername == "postgresql+psycopg_async"
    assert engine.dialect.is_async
    assert engine.dialect.driver == "psycopg"


def test_an_unusable_connection_string_is_an_error():
    with pytest.raises(ValueError, match="postgresql://"):
        create_task_store(True, "host=db dbname=liz")
