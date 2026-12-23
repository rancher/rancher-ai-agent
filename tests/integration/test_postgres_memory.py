"""
Integration tests for the Postgres-backed chat memory (checkpointer + chat index).

A real Postgres runs in a container (testcontainers). Random chats are created for
several users through the websocket, as the UI does, and the chat REST API and the
database contents are checked: the chat index, isolation between users, checkpoint
pruning, renames, deletes and the migration of chats created before the chat index.
"""
import json
import os
import random
import time
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import docker
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.base.id import uuid6

from app.main import app
from app.services import memory
from app.services.agent.loader import RANCHER_AGENT_PROMPT, AgentConfig, AuthenticationType
from app.services.llm import LLMManager
from app.services.memory import StorageType, create_memory_manager

from tests.integration.common import (
    FakeMessagesListChatModelWithTools,
    add,
    setup_agent_environment,
    start_mock_mcp_servers,
)

MOCK_MCP_PORT = 8006
POSTGRES_IMAGE = "postgres:17-alpine"
# Small page size so listing chats goes through several pages of the chat index.
STORE_PAGE_SIZE = 5
USERS = ["user-alice", "user-bob", "user-carol"]
# Fixed seed so a failure can be reproduced; the chat contents still look random.
SEED = 20261223
# Maximum time (seconds) to wait for the post-turn housekeeping of a chat.
HOUSEKEEPING_TIMEOUT = 10

WORDS = (
    "pod deployment service ingress node cluster namespace secret configmap volume "
    "helm fleet rancher etcd scheduler kubelet replica rollout probe quota"
).split()


def _docker_available() -> bool:
    try:
        docker.from_env().ping()
        return True
    except Exception:
        return False


# Locally the tests are skipped without Docker; in CI (CI=true) they must run.
pytestmark = pytest.mark.skipif(
    not os.environ.get("CI") and not _docker_available(),
    reason="Docker is not available to run the Postgres container",
)


@pytest.fixture(scope="module")
def postgres_url():
    from testcontainers.community.postgres import PostgresContainer

    with PostgresContainer(POSTGRES_IMAGE, driver=None) as postgres:
        yield postgres.get_connection_url()


@asynccontextmanager
async def _memory_only_lifespan(app):
    """Replaces the app lifespan: only the memory manager, no Kubernetes (CRDs, kopf)."""
    app.memory_manager = await create_memory_manager()
    app.state.ready = True
    yield
    await app.memory_manager.destroy()


async def _user_from_cookie(cookies) -> str | None:
    # The R_SESS cookie is the user id, so each request can act as a different user.
    return cookies.get("R_SESS")


@pytest.fixture(scope="module")
def client(module_monkeypatch, postgres_url):
    agent_config = AgentConfig(
        name="test-agent",
        displayName="Test Agent",
        description="Test agent for the Postgres memory integration tests",
        system_prompt=RANCHER_AGENT_PROMPT,
        mcp_url=f"http://localhost:{MOCK_MCP_PORT}/mcp",
        authentication=AuthenticationType.NONE,
    )
    setup_agent_environment(module_monkeypatch, [agent_config])
    module_monkeypatch.setattr("app.routers.websocket.get_user_id_from_token", _user_from_cookie)
    module_monkeypatch.setattr("app.routers.chat.get_user_id_from_token", _user_from_cookie)
    module_monkeypatch.setenv("DB_ENABLED", "true")
    module_monkeypatch.setenv("DB_CONNECTION_STRING", postgres_url)
    module_monkeypatch.setattr(memory, "_STORE_PAGE_SIZE", STORE_PAGE_SIZE)
    module_monkeypatch.setattr(app.router, "lifespan_context", _memory_only_lifespan)

    fake_llm = FakeMessagesListChatModelWithTools(
        responses=[AIMessage(content=f"fake answer {i}") for i in range(1000)]
    )
    fake_llm.all_calls = []
    module_monkeypatch.setattr(LLMManager, "_instance", fake_llm)

    processes = start_mock_mcp_servers({MOCK_MCP_PORT: ("mock", [add])})
    try:
        # As a context manager the TestClient keeps one event loop for the whole module,
        # which the memory manager's connection pool is bound to.
        with TestClient(app) as test_client:
            yield test_client
    finally:
        for process in processes:
            process.terminate()
            process.join(timeout=5)


@pytest.fixture(scope="module")
def chats(client):
    """
    Creates random chats for every user and returns them as
    ``{user_id: {chat_id: [prompt, ...]}}``, the prompts in the order they were sent.
    """
    rng = random.Random(SEED)
    created: dict[str, dict[str, list[str]]] = {user: {} for user in USERS}
    for user in USERS:
        for _ in range(rng.randint(8, 14)):
            prompts = [_random_prompt(rng) for _ in range(rng.randint(1, 3))]
            chat_id = _send_chat(client, user, prompts)
            created[user][chat_id] = prompts
    return created


def _random_prompt(rng: random.Random) -> str:
    words = " ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 8)))
    # The suffix keeps prompts (and so chat names) unique.
    return f"{words.capitalize()} #{rng.randrange(10**6):06d}?"


def _send_chat(client: TestClient, user: str, prompts: list[str], chat_id: str | None = None) -> str:
    """Sends ``prompts`` as consecutive turns of a chat, as the UI does, and returns the chat id."""
    url = f"/v1/ws/messages/{chat_id}" if chat_id else "/v1/ws/messages"
    with client.websocket_connect(url, headers=_auth(user)) as websocket:
        metadata = websocket.receive_text()
        assert metadata.startswith("<chat-metadata>")
        chat_id = json.loads(metadata.removeprefix("<chat-metadata>").removesuffix("</chat-metadata>"))["chatId"]
        for prompt in prompts:
            websocket.send_text(json.dumps({"prompt": prompt}))
            response = ""
            while not response.endswith("</message>"):
                response += websocket.receive_text()
            assert "<error>" not in response, response
        # Closing the test websocket cancels the server task, so wait for the post-turn
        # housekeeping of the last turn (chat indexing, then checkpoint pruning) first.
        _wait_for_housekeeping(client, user, chat_id)
    return chat_id


def _wait_for_housekeeping(client: TestClient, user: str, chat_id: str) -> None:
    deadline = time.monotonic() + HOUSEKEEPING_TIMEOUT
    while True:
        indexed = _run(client, _query, "SELECT count(*) FROM store WHERE prefix = %s AND key = %s", (f"chats.{user}", chat_id))
        checkpoints = _run(client, _query, "SELECT count(*) FROM checkpoints WHERE thread_id = %s", (chat_id,))
        if indexed == [(1,)] and checkpoints == [(1,)]:
            return
        assert time.monotonic() < deadline, f"chat {chat_id}: indexed={indexed}, checkpoints={checkpoints}"
        time.sleep(0.05)


def _auth(user: str) -> dict:
    return {"Cookie": f"R_SESS={user}"}


def _list_chats(client: TestClient, user: str, **params) -> list[dict]:
    response = client.get("/v1/api/chats", headers=_auth(user), params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _run(client: TestClient, coroutine_function, *args):
    """Runs ``coroutine_function(*args)`` on the app's event loop (where the connection pool lives)."""
    return client.portal.call(coroutine_function, *args)


async def _query(sql: str, params: tuple = ()) -> list[tuple]:
    async with app.memory_manager.db_pool.connection() as conn:
        cursor = await conn.execute(sql, params)
        return await cursor.fetchall()


def test_uses_postgres_and_is_a_new_installation(client):
    assert app.memory_manager.storage_type == StorageType.POSTGRES
    # The database had no checkpoints on the first start, so no legacy migration is needed.
    assert app.memory_manager.has_legacy_chats is False
    rows = _run(client, _query, "SELECT value FROM store WHERE prefix = 'chats_index' AND key = 'install'")
    assert rows == [({"legacy_chats": False},)]


def test_each_user_lists_exactly_their_chats(client, chats):
    for user, user_chats in chats.items():
        listed = _list_chats(client, user)

        assert {chat["id"] for chat in listed} == set(user_chats)
        assert all(chat["userId"] == user for chat in listed)
        # The chat is named after its first message.
        assert {chat["id"]: chat["name"] for chat in listed} == {
            chat_id: prompts[0] for chat_id, prompts in user_chats.items()
        }
        assert all(chat["createdAt"] for chat in listed)


def test_chat_list_is_sorted_by_creation_date(client, chats):
    user = USERS[0]
    descending = [chat["createdAt"] for chat in _list_chats(client, user)]
    ascending = [chat["createdAt"] for chat in _list_chats(client, user, sort="createdAt:asc")]

    assert len(descending) > STORE_PAGE_SIZE
    assert descending == sorted(descending, reverse=True)
    assert ascending == sorted(ascending)


def test_every_chat_is_in_the_chat_index(client, chats):
    for user, user_chats in chats.items():
        rows = _run(client, _query, "SELECT key, value FROM store WHERE prefix = %s", (f"chats.{user}",))
        assert {key: value["name"] for key, value in rows} == {
            chat_id: prompts[0] for chat_id, prompts in user_chats.items()
        }


def test_only_the_latest_checkpoint_of_each_thread_is_kept(client, chats):
    rows = _run(client, _query, "SELECT thread_id, count(*) FROM checkpoints GROUP BY thread_id")
    checkpoints_per_thread = dict(rows)

    all_chat_ids = {chat_id for user_chats in chats.values() for chat_id in user_chats}
    assert all_chat_ids <= set(checkpoints_per_thread)
    assert {thread: count for thread, count in checkpoints_per_thread.items() if count != 1} == {}


def test_history_survives_pruning(client, chats):
    for user, user_chats in chats.items():
        for chat_id, prompts in user_chats.items():
            response = client.get(f"/v1/api/chats/{chat_id}/messages", headers=_auth(user))
            assert response.status_code == 200, response.text
            messages = response.json()

            assert [m["message"] for m in messages if m["role"] == "user"] == prompts
            assert sum(m["role"] == "agent" for m in messages) == len(prompts)


def test_continuing_a_chat_keeps_its_name_and_creation_date(client, chats):
    user = USERS[1]
    chat_id, prompts = next(iter(chats[user].items()))
    before = client.get(f"/v1/api/chats/{chat_id}", headers=_auth(user)).json()

    new_prompt = "One more question?"
    _send_chat(client, user, [new_prompt], chat_id=chat_id)
    prompts.append(new_prompt)

    after = client.get(f"/v1/api/chats/{chat_id}", headers=_auth(user)).json()
    assert after == before
    rows = _run(client, _query, "SELECT count(*) FROM checkpoints WHERE thread_id = %s", (chat_id,))
    assert rows == [(1,)]


def test_users_cannot_read_other_users_chats(client, chats):
    owner, other = USERS[0], USERS[1]
    chat_id = next(iter(chats[owner]))

    assert client.get(f"/v1/api/chats/{chat_id}", headers=_auth(other)).status_code == 404
    assert chat_id not in {chat["id"] for chat in _list_chats(client, other)}
    with pytest.raises(Exception):
        with client.websocket_connect(f"/v1/ws/messages/{chat_id}", headers=_auth(other)) as websocket:
            websocket.receive_text()


def test_rename_chat(client, chats):
    user = USERS[2]
    chat_id = sorted(chats[user])[0]

    response = client.put(f"/v1/api/chats/{chat_id}", headers=_auth(user), json={"name": "Renamed chat"})
    assert response.status_code == 200, response.text
    assert response.json()["name"] == "Renamed chat"

    assert client.get(f"/v1/api/chats/{chat_id}", headers=_auth(user)).json()["name"] == "Renamed chat"
    assert {chat["id"]: chat["name"] for chat in _list_chats(client, user)}[chat_id] == "Renamed chat"
    chats[user][chat_id][0] = "Renamed chat"


def test_delete_chat(client, chats):
    user = USERS[2]
    chat_id = sorted(chats[user])[-1]

    assert client.delete(f"/v1/api/chats/{chat_id}", headers=_auth(user)).status_code == 204
    del chats[user][chat_id]

    assert client.get(f"/v1/api/chats/{chat_id}", headers=_auth(user)).status_code == 404
    assert {chat["id"] for chat in _list_chats(client, user)} == set(chats[user])
    assert _run(client, _query, "SELECT count(*) FROM checkpoints WHERE thread_id = %s", (chat_id,)) == [(0,)]
    assert _run(client, _query, "SELECT count(*) FROM store WHERE key = %s", (chat_id,)) == [(0,)]


def test_legacy_chats_are_indexed_on_first_listing(client, chats):
    """Simulates an upgrade: the chats exist only as checkpoints, without a chat index."""
    user = USERS[1]
    manager = app.memory_manager

    async def drop_index_and_unprune():
        async with manager.db_pool.connection() as conn:
            await conn.execute("DELETE FROM store WHERE prefix = %s", (f"chats.{user}",))
            await conn.execute("DELETE FROM store WHERE prefix = 'chats_index'")
        # A pre-upgrade chat has several checkpoints: add one more turn's worth to a chat.
        chat_id = next(iter(chats[user]))
        config = {"configurable": {"thread_id": chat_id, "checkpoint_ns": ""}}
        latest = await manager.get_checkpointer().aget_tuple(config)
        newer = {**latest.checkpoint, "id": str(uuid6())}
        await manager.get_checkpointer().aput(latest.config, newer, latest.metadata, {})
        return chat_id

    unpruned_chat_id = _run(client, drop_index_and_unprune)
    assert _run(client, _query, "SELECT count(*) FROM checkpoints WHERE thread_id = %s", (unpruned_chat_id,)) == [(2,)]

    # On the next start the existing checkpoints mark the installation as an upgrade.
    assert _run(client, manager._detect_legacy_chats) is True
    manager.has_legacy_chats = True
    try:
        listed = _list_chats(client, user)
    finally:
        manager.has_legacy_chats = False

    assert {chat["id"]: chat["name"] for chat in listed} == {
        chat_id: prompts[0] for chat_id, prompts in chats[user].items()
    }
    assert _run(client, _query, "SELECT count(*) FROM store WHERE prefix = %s", (f"chats.{user}",)) == [
        (len(chats[user]),)
    ]
    # The migration also prunes the user's threads.
    assert _migration_marker(client, user) == {"indexed": True, "pending_prune": [], "prune_attempts": 1}
    assert _checkpoint_count(client, unpruned_chat_id) == 1


def test_failed_legacy_pruning_is_retried_on_the_next_listing(client, chats, module_monkeypatch):
    """A thread the migration could not prune stays pending and is pruned by a later listing, without a rescan."""
    user = USERS[1]
    manager = app.memory_manager
    checkpointer = manager.get_checkpointer()
    chat_id = next(iter(chats[user]))

    async def simulate_upgrade():
        async with manager.db_pool.connection() as conn:
            await conn.execute("DELETE FROM store WHERE prefix IN (%s, 'chats_indexed')", (f"chats.{user}",))
        config = {"configurable": {"thread_id": chat_id, "checkpoint_ns": ""}}
        latest = await checkpointer.aget_tuple(config)
        await checkpointer.aput(latest.config, {**latest.checkpoint, "id": str(uuid6())}, latest.metadata, {})

    _run(client, simulate_upgrade)
    real_aprune = checkpointer.aprune

    async def aprune_failing_for_chat(thread_ids, strategy):
        if thread_ids == [chat_id]:
            raise RuntimeError("could not serialize access due to concurrent update")
        return await real_aprune(thread_ids, strategy=strategy)

    manager.has_legacy_chats = True
    try:
        with module_monkeypatch.context() as patch:
            patch.setattr(checkpointer, "aprune", aprune_failing_for_chat)
            first = _list_chats(client, user)
        assert _migration_marker(client, user)["pending_prune"] == [chat_id]
        assert _checkpoint_count(client, chat_id) == 2

        scans = []
        real_alist = checkpointer.alist
        with module_monkeypatch.context() as patch:
            patch.setattr(checkpointer, "alist", lambda *a, **kw: scans.append(kw) or real_alist(*a, **kw))
            second = _list_chats(client, user)
    finally:
        manager.has_legacy_chats = False

    assert {c["id"] for c in first} == {c["id"] for c in second} == set(chats[user])
    assert scans == []
    assert _migration_marker(client, user) == {"indexed": True, "pending_prune": [], "prune_attempts": 2}
    assert _checkpoint_count(client, chat_id) == 1


def _migration_marker(client: TestClient, user: str) -> dict:
    rows = _run(client, _query, "SELECT value FROM store WHERE prefix = 'chats_indexed' AND key = %s", (user,))
    assert len(rows) == 1
    return rows[0][0]


def _checkpoint_count(client: TestClient, thread_id: str) -> int:
    return _run(client, _query, "SELECT count(*) FROM checkpoints WHERE thread_id = %s", (thread_id,))[0][0]


def test_delete_all_chats_only_affects_the_user(client, chats):
    user = USERS[0]

    assert client.delete("/v1/api/chats", headers=_auth(user)).status_code == 204
    chats[user].clear()

    assert _list_chats(client, user) == []
    assert _run(client, _query, "SELECT count(*) FROM store WHERE prefix = %s", (f"chats.{user}",)) == [(0,)]
    for other in USERS[1:]:
        assert {chat["id"] for chat in _list_chats(client, other)} == set(chats[other])


def test_chat_is_listed_even_if_the_post_turn_housekeeping_fails(client, chats, module_monkeypatch):
    """The chat is indexed before its first turn runs, so a failed after_turn does not hide it."""
    user = USERS[2]
    prompt = "Is this chat listed without the housekeeping?"
    # after_turn catches its own errors; here it does nothing, as if it was interrupted.
    failing = AsyncMock()
    with module_monkeypatch.context() as patch:
        patch.setattr(app.memory_manager, "after_turn", failing)
        with client.websocket_connect("/v1/ws/messages", headers=_auth(user)) as websocket:
            chat_id = json.loads(
                websocket.receive_text().removeprefix("<chat-metadata>").removesuffix("</chat-metadata>")
            )["chatId"]
            websocket.send_text(json.dumps({"prompt": prompt}))
            response = ""
            while not response.endswith("</message>"):
                response += websocket.receive_text()
    failing.assert_awaited()
    chats[user][chat_id] = [prompt]

    assert {chat["id"]: chat["name"] for chat in _list_chats(client, user)}[chat_id] == prompt
