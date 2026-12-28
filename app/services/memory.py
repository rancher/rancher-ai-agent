import os
import re
import logging
from enum import Enum
from typing import cast
from psycopg_pool import AsyncConnectionPool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.base import CheckpointMetadata, CheckpointTuple, empty_checkpoint
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres.aio import AsyncPostgresStore
from langchain_core.messages import BaseMessage
from langchain_core.runnables.config import RunnableConfig

from ..services.agent.loader import DEFAULT_AGENT_NAME
from ..constants import CONTEXT_PARAMETERS_SUFFIX

# Store namespaces. The chat index holds one small item per chat ({"name", "createdAt"}) so
# listing chats does not deserialize every checkpoint of every thread.
_CHATS_NAMESPACE = "chats"
# The user a chat was indexed for before its first checkpoint (key: chat id): {"user_id": str}.
# The chat index is per user, so this is what keeps another user from claiming a chat whose
# first turn failed before writing a checkpoint (see can_access_thread).
_CHAT_OWNERS_NAMESPACE = ("chat_owners",)
_STORE_PAGE_SIZE = 100

# One-time migration of chats created before the chat index existed (upgrade from a version
# that only had the checkpointer). It is only needed when upgrading an installation that
# already has checkpoints; a new installation indexes every chat from its first turn and
# never runs it. See MemoryManager._detect_legacy_chats.
#
# Records whether this installation predates the chat index: {"legacy_chats": bool}.
_CHAT_INDEX_INSTALL_NAMESPACE = ("chats_index",)
_CHAT_INDEX_INSTALL_KEY = "install"
# Users whose pre-upgrade chats have already been migrated (key: user id):
# {"indexed": True, "pending_prune": [thread ids not pruned yet], "prune_attempts": int}.
_CHATS_INDEXED_NAMESPACE = ("chats_indexed",)
# How many times the migration tries to prune a user's pre-upgrade threads before giving up.
_LEGACY_PRUNE_MAX_ATTEMPTS = 3

class StorageType(str, Enum):
    """Enum for different types of memory storage."""
    IN_MEMORY = "in-memory"
    POSTGRES = "postgres"


# token_usage entry fields -> API fields
_USAGE_FIELDS = {
    "input_tokens": "inputTokens",
    "output_tokens": "outputTokens",
    "total_tokens": "totalTokens",
    "cache_read": "cacheReadTokens",
    "cache_creation": "cacheCreationTokens",
}
_CHILD_THREAD_SEPARATORS = ("::child::", "::planner::")
# Threads holding the usage of LLM calls made outside the agent graph (e.g. /complete/ui-tools or any other async endpoint).
_USAGE_THREAD_SEPARATOR = "::usage::"
# Agent credited with the usage of the chat's own thread (supervisor or planner).
ORCHESTRATOR_AGENT = "supervisor"


def _empty_usage() -> dict:
    usage: dict = {field: 0 for field in _USAGE_FIELDS.values()}
    usage["llmCalls"] = 0
    usage["unreportedCalls"] = 0
    return usage


def _add_usage(usage: dict, entry: dict) -> None:
    for field, api_field in _USAGE_FIELDS.items():
        usage[api_field] += entry.get(field, 0) or 0
    usage["llmCalls"] += 1
    if entry.get("reported") is False:
        usage["unreportedCalls"] += 1


def _summarize_usage(records: list[tuple[str, dict]]) -> dict:
    """Totals of ``(agent, entry)`` records, broken down by agent, source and provider/model."""
    total = _empty_usage()
    groups: dict[str, dict] = {"byAgent": {}, "bySource": {}}
    by_model: dict[str, dict[str, dict]] = {}
    for agent, entry in records:
        _add_usage(total, entry)
        for group, key in (
            ("byAgent", agent),
            ("bySource", entry.get("source") or "agent"),
        ):
            _add_usage(groups[group].setdefault(key, _empty_usage()), entry)
        models = by_model.setdefault(entry.get("provider") or "unknown", {})
        _add_usage(models.setdefault(entry.get("model") or "unknown", _empty_usage()), entry)
    return {**total, **groups, "byModel": by_model}


def _split_thread_id(thread_id: str) -> tuple[str, str | None]:
    """Split a thread id into its chat id and, for a child-agent thread, the agent name."""
    if _USAGE_THREAD_SEPARATOR in thread_id:
        return thread_id.split(_USAGE_THREAD_SEPARATOR, 1)[0], None
    for separator in _CHILD_THREAD_SEPARATORS:
        if separator in thread_id:
            chat_id, agent = thread_id.split(separator, 1)
            return chat_id, agent
    return thread_id, None


def _chats_namespace(user_id: str) -> tuple[str, ...]:
    # Namespace labels cannot contain periods.
    return (_CHATS_NAMESPACE, user_id.replace("%", "%25").replace(".", "%2E"))


def chat_thread_ids(chat_id: str, agent_names) -> list[str]:
    """The chat's own thread and the threads its child agents may use (``<chat_id>::child::<agent>``, ``<chat_id>::planner::<agent>``)."""
    thread_ids = [chat_id]
    for name in agent_names:
        thread_ids += [f"{chat_id}{separator}{name}" for separator in _CHILD_THREAD_SEPARATORS]
    return thread_ids

def _chat_metadata_from_first_message(message: BaseMessage, name: str = "") -> dict:
    """The chat's name and creation date, taken from its first message unless ``name`` is given."""
    additional_kwargs = message.additional_kwargs or {}
    if not name:
        request_metadata = additional_kwargs.get("request_metadata", {})
        summary_label = request_metadata.get("labels", {}).get("summary", "")
        if summary_label:
            # Use summary label as chat name if available, sanitizing it by removing any HTML tags
            name = re.sub(r'<[^>]+>', '', summary_label)
        else:
            # Use content of first User message as default chat name
            name = request_metadata.get("user_input", "") or "Untitled Chat"
    return {"name": name, "created_at": additional_kwargs.get("created_at")}


class MemoryManager:
    """
    Manages chat memories using a database or in-memory storage.
    """
    def __init__(self):
        self.db_enabled = os.environ.get("DB_ENABLED", "false").lower() == "true"
        self.db_url = os.environ.get("DB_CONNECTION_STRING", "")
        self.db_pool: AsyncConnectionPool | None = None
        self.checkpointer: AsyncPostgresSaver | InMemorySaver | None = None
        self.store: BaseStore = InMemoryStore()
        self.storage_type: StorageType | None = None
        # Whether there are chats from before the chat index that may still need to be migrated.
        # Only ever True for a Postgres installation upgraded from a version without the index.
        self.has_legacy_chats = False

    async def initialize(self):
        if os.environ.get("DB_ENABLED", "false").lower() == "true":
            logging.info("Initializing PostgreSQL Checkpointer...")

            self.db_pool = AsyncConnectionPool(
                conninfo=self.db_url, 
                max_size=20,
                kwargs={"autocommit": True},
                open=False
            )
            
            await self.db_pool.open()

            self.checkpointer = AsyncPostgresSaver(self.db_pool)  # type: ignore[arg-type]

            await self.checkpointer.setup()

            store = AsyncPostgresStore(self.db_pool)  # type: ignore[arg-type]
            await store.setup()
            self.store = store
            self.storage_type = StorageType.POSTGRES
            self.has_legacy_chats = await self._detect_legacy_chats()

            logging.info("Using PostgreSQL Checkpointer for checkpoints.")
        else:
            self.checkpointer = InMemorySaver()
            self.storage_type = StorageType.IN_MEMORY
            
            logging.info("Using InMemorySaver for checkpoints.")
                        
    async def _detect_legacy_chats(self) -> bool:
        """
        Tell whether this installation has chats from before the chat index (i.e. it was upgraded).

        Decided once, on the first start of a version with the chat index, and stored so later
        starts reuse the answer: if checkpoints already exist then, the installation is an
        upgrade and its pre-existing chats are migrated (lazily, per user, see ``fetch_chats``).
        A new installation has no checkpoints on its first start, so it is recorded as having
        no legacy chats and the migration never runs, even after chats are created.
        """
        item = await self.store.aget(_CHAT_INDEX_INSTALL_NAMESPACE, _CHAT_INDEX_INSTALL_KEY)
        if item:
            return bool(item.value.get("legacy_chats"))

        assert self.db_pool is not None
        async with self.db_pool.connection() as conn:
            cursor = await conn.execute("SELECT EXISTS (SELECT 1 FROM checkpoints)")
            row = await cursor.fetchone()
        legacy_chats = bool(row and row[0])

        await self.store.aput(
            _CHAT_INDEX_INSTALL_NAMESPACE, _CHAT_INDEX_INSTALL_KEY, {"legacy_chats": legacy_chats}, index=False,
        )
        if legacy_chats:
            logging.info("Existing chats found: they will be added to the chat index the first time each user lists their chats.")
        return legacy_chats

    async def destroy(self):
        if self.db_pool:
            await self.db_pool.close()
            logging.info("PostgreSQL pool closed.")

    def get_checkpointer(self) -> AsyncPostgresSaver | InMemorySaver:
        if not self.checkpointer:
            raise RuntimeError("MemoryManager not initialized. Call initialize() first.")
        return self.checkpointer

    def _filter_by_tags(self, tag_filters: list[dict], tags: list, role: str) -> bool:
        """
        TODO: add custom tag filtering logic here.
        Check if any of the tags are in the excluded tags list.
        
        Args:
            tag_filters: list of tag filter dicts
            tags: list of tags to check
            role: "human" or "ai"
        Returns:
            bool: True if none of the tags are in the excluded tags, False otherwise.
        """
        for tag in tags:
            for excluded in tag_filters:
                for tag_role, excluded_tags in excluded.items():
                    if tag_role == role and tag in excluded_tags:
                        return False
        return True
    
    def _is_empty_chat(self, checkpoint_tuple: CheckpointTuple, tag_filters: list[dict] = []) -> bool:
        """
        Check if a chat is empty from the checkpoint tuple.
        A chat is considered empty if it does not contain any messages besides tag-filtered messages.
        
        Example:
            tag_filters = [
                { "human": ["welcome"] },
                { "ai": ["welcome"] },
            ]
        """        
        channel_values = checkpoint_tuple.checkpoint.get("channel_values", {})
        agent_metatdata = channel_values.get("agent_metadata", {})
        messages = channel_values.get("messages", [])
        tags = agent_metatdata.get("tags", [])

        is_empty = True
        for msg in messages:
            if self._filter_by_tags(tag_filters, tags, msg.type):
                is_empty = False
                break
            
        return is_empty
    
    def _get_chat_metadata(self, checkpointTuple: CheckpointTuple) -> dict:
        """
        Extract chat metadata from a checkpoint tuple.
        """
        name = checkpointTuple.metadata.get("chat_name", "")
        messages = checkpointTuple.checkpoint.get("channel_values", {}).get("messages_history", [])
        if not messages:
            return {"name": name, "created_at": None}
        # First message is used for chat metadata
        return _chat_metadata_from_first_message(messages[0], name)

    @staticmethod
    def _chat_row(chat_id: str, user_id: str, value: dict) -> dict:
        return {
            "id": chat_id,
            "userId": user_id,
            "name": value.get("name"),
            "createdAt": value.get("createdAt"),
        }

    async def _index_chat(self, chat_id: str, user_id: str, chat_metadata: dict) -> None:
        await self.store.aput(
            _chats_namespace(user_id),
            chat_id,
            {"name": chat_metadata.get("name"), "createdAt": chat_metadata.get("created_at")},
            index=False,
        )

    async def prune_threads(self, thread_ids: list[str]) -> list[str]:
        """
        Keep only the latest checkpoint of each thread (with its pending writes), deleting the older ones.

        The latest checkpoint holds the whole state (including ``messages_history``), so the
        thread can still be resumed and its history read; only time travel to older
        checkpoints is lost, which the agent does not use. Only the Postgres checkpointer
        supports pruning; with the in-memory one this is a no-op.

        Each thread is pruned on its own, so a failure (e.g. a concurrent prune of the same
        thread) does not stop the others. Failures are logged, never raised: pruning is
        housekeeping and must not break the chat.

        Returns:
            The threads that could not be pruned.
        """
        if self.storage_type != StorageType.POSTGRES:
            return []
        failed = []
        for thread_id in thread_ids:
            try:
                await self.get_checkpointer().aprune([thread_id], strategy="keep_latest")
            except Exception as e:
                logging.warning(f"Failed to prune checkpoints of thread {thread_id}: {e}")
                failed.append(thread_id)
        return failed

    async def index_new_chat(self, chat_id: str, user_id: str, first_message: BaseMessage) -> None:
        """
        Index a chat before its first turn runs, from the message that starts it.

        Indexing up front means a chat whose post-turn housekeeping fails or is interrupted
        (see ``after_turn``) is still listed. A chat that is already indexed, or that already
        has messages (one from before the chat index, indexed from its checkpoint instead),
        is left as is. A failure is only logged: ``after_turn`` indexes the chat too.

        Args:
            chat_id: The ID of the chat thread.
            user_id: The ID of the user.
            first_message: The user message of the turn about to run.
        """
        try:
            if await self.store.aget(_chats_namespace(user_id), chat_id):
                return
            config = RunnableConfig(configurable={"thread_id": chat_id})
            checkpoint_tuple = await self.get_checkpointer().aget_tuple(config=config)
            if checkpoint_tuple and not self._is_empty_chat(checkpoint_tuple):
                return
            owner = await self.store.aget(_CHAT_OWNERS_NAMESPACE, chat_id)
            if owner and owner.value.get("user_id") != user_id:
                return
            await self.store.aput(_CHAT_OWNERS_NAMESPACE, chat_id, {"user_id": user_id}, index=False)
            await self._index_chat(chat_id, user_id, _chat_metadata_from_first_message(first_message))
        except Exception as e:
            logging.warning(f"Failed to index new chat {chat_id}: {e}")

    async def after_turn(self, chat_id: str, user_id: str, agent_names=()) -> None:
        """
        Housekeeping run after each turn of a chat: index the chat if it is not yet in the
        chat index and prune the old checkpoints of the chat's threads.

        Args:
            chat_id: The ID of the chat thread.
            user_id: The ID of the user.
            agent_names: Names of the child agents, whose threads are pruned too.
        """
        try:
            # fetch_chat indexes the chat if it is not yet indexed and has messages.
            await self.fetch_chat(chat_id, user_id)
        except Exception as e:
            logging.warning(f"Failed to index chat {chat_id}: {e}")
        await self.prune_threads(chat_thread_ids(chat_id, agent_names))

    async def fetch_chats(self, user_id: str, filters: dict = {}) -> list:
        """
        TODO: implement filtering logic.
        Fetch the chats of a specific user from the chat index.

        Args:
            user_id: The ID of the user.
            filters: A dictionary to filter chat threads.

        Returns:
            A list of chat thread records.
        """
        # One-time migration after an upgrade: the first time each user lists their chats,
        # their chats created before the chat index existed are indexed (and their threads
        # pruned). That first listing is as slow as before the upgrade; every later one only
        # reads the index. On a new installation has_legacy_chats is False and this never runs.
        if self.has_legacy_chats:
            marker = await self.store.aget(_CHATS_INDEXED_NAMESPACE, user_id)
            if not marker:
                await self._index_legacy_chats(user_id)
            elif marker.value.get("pending_prune"):
                # A previous migration could not prune some threads: retry only those.
                await self._prune_legacy_threads(user_id, marker.value["pending_prune"], marker.value.get("prune_attempts", 0))

        rows = []
        offset = 0
        while True:
            items = await self.store.asearch(_chats_namespace(user_id), limit=_STORE_PAGE_SIZE, offset=offset)
            rows += [self._chat_row(item.key, user_id, item.value) for item in items]
            if len(items) < _STORE_PAGE_SIZE:
                return rows
            offset += len(items)

    async def _index_legacy_chats(self, user_id: str) -> None:
        """
        Upgrade migration: index the user's pre-upgrade chats from their checkpoints and prune
        all of the user's threads. The scan runs at most once per user (see ``fetch_chats``).
        """
        thread_ids: set[str] = set()
        for row in await self._scan_chats(user_id, thread_ids):
            # Chats already indexed (e.g. renamed, or used since the index exists) are up to date.
            if await self.store.aget(_chats_namespace(user_id), row["id"]):
                continue
            await self._index_chat(row["id"], user_id, {"name": row["name"], "created_at": row["createdAt"]})

        await self._prune_legacy_threads(user_id, sorted(thread_ids), attempts=0)

    async def _prune_legacy_threads(self, user_id: str, thread_ids: list[str], attempts: int) -> None:
        """
        Prune the user's pre-upgrade threads and record the ones still to prune in the migration marker.

        The marker is written before pruning, with every thread pending, so the user is never
        scanned again even if pruning is interrupted: the chats are already indexed and the
        next listing only retries the pending threads. After ``_LEGACY_PRUNE_MAX_ATTEMPTS``
        attempts the remaining threads are given up on, so a thread that can never be pruned
        does not cost every listing a retry.
        """
        await self._write_migration_marker(user_id, thread_ids, attempts)
        failed = await self.prune_threads(thread_ids)
        attempts += 1
        if failed and attempts >= _LEGACY_PRUNE_MAX_ATTEMPTS:
            logging.warning(
                f"Giving up pruning {len(failed)} pre-upgrade thread(s) of user {user_id} after {attempts} attempts."
            )
            failed = []
        await self._write_migration_marker(user_id, failed, attempts)

    async def _write_migration_marker(self, user_id: str, pending_prune: list[str], attempts: int) -> None:
        await self.store.aput(
            _CHATS_INDEXED_NAMESPACE,
            user_id,
            {"indexed": True, "pending_prune": pending_prune, "prune_attempts": attempts},
            index=False,
        )

    async def _scan_chats(self, user_id: str, thread_ids: set[str]) -> list:
        """
        Build the user's chat list by scanning their checkpoints (slow: reads every checkpoint).

        The IDs of all the user's threads (including child, planner and usage threads) are added to ``thread_ids``.
        """
        rows = []

        chat_ids = set()
        async for checkpoint_tuple in self.get_checkpointer().alist(config=None, filter={"user_id": user_id}):
            chat_id = checkpoint_tuple.config.get("configurable", {}).get("thread_id", "")
            user_id = checkpoint_tuple.metadata.get("user_id", "")
            if chat_id:
                thread_ids.add(chat_id)

            if not chat_id or not user_id:
                continue

            if _split_thread_id(chat_id)[0] != chat_id: # skip child, plan and usage threads
                continue

            if self._is_empty_chat(checkpoint_tuple):
                logging.debug(f"Chat_id: {chat_id}, user_id: {user_id} is empty, skipping")
                continue
            
            logging.debug(f"Processing checkpoint_tuple for chat_id: {chat_id}, user_id: {user_id}")

            if chat_id not in chat_ids:
                chat_ids.add(chat_id)
                
                chat_metadata = self._get_chat_metadata(checkpoint_tuple)
                rows.append({
                    "id": chat_id,
                    "userId": user_id,
                    "name": chat_metadata.get("name"),
                    "createdAt": chat_metadata.get("created_at")
                })

        return rows
    
    async def delete_chats(self, user_id: str) -> None:
        """
        Delete all chat threads for a specific user.

        Args:
            user_id: The ID of the user.
        """
        thread_ids = []
        async for checkpoint_tuple in self.get_checkpointer().alist(config=None, filter={"user_id": user_id}):
            thread_id = checkpoint_tuple.config.get('configurable', {}).get('thread_id', '')
            if thread_id not in thread_ids:
                thread_ids.append(thread_id)
        
        # Then delete them after iteration is complete
        for thread_id in thread_ids:
            await self.get_checkpointer().adelete_thread(thread_id)
            logging.debug(f"Deleted thread: {thread_id}, user_id: {user_id}")

        namespace = _chats_namespace(user_id)
        while items := await self.store.asearch(namespace, limit=_STORE_PAGE_SIZE):
            for item in items:
                await self.store.adelete(namespace, item.key)
                await self._delete_chat_owner(item.key, user_id)

    async def _load_token_usage(self, user_id: str, chat_id: str) -> list[tuple[str, dict]]:
        """Read the token usage recorded in the threads of a user's chat.

        A chat's usage is spread over its own thread, its child-agent threads
        (``<chat_id>::child::<agent>`` and ``<chat_id>::planner::<agent>``) and its
        ``<chat_id>::usage::<key>`` threads.

        Returns:
            ``(agent, entry)`` records.
        """
        entries_by_thread: dict[str, dict] = {}
        seen: set[tuple[str, str]] = set()

        async for checkpoint_tuple in self.get_checkpointer().alist(config=None, filter={"user_id": user_id}):
            configurable = checkpoint_tuple.config.get("configurable", {})
            thread_id = configurable.get("thread_id", "")
            checkpoint_ns = configurable.get("checkpoint_ns", "")
            if not thread_id or _split_thread_id(thread_id)[0] != chat_id:
                continue

            # Checkpoints come newest first and token_usage is cumulative, so only the
            # latest one of each thread is read.
            if (thread_id, checkpoint_ns) in seen:
                continue
            seen.add((thread_id, checkpoint_ns))

            token_usage = checkpoint_tuple.checkpoint.get("channel_values", {}).get("token_usage") or {}
            entries_by_thread.setdefault(thread_id, {}).update(token_usage)

        records = []
        for thread_id, entries in entries_by_thread.items():
            thread_agent = _split_thread_id(thread_id)[1]
            for entry in entries.values():
                records.append((thread_agent or entry.get("agent") or ORCHESTRATOR_AGENT, entry))
        return records

    async def fetch_chat_usage(self, chat_id: str, user_id: str) -> dict:
        """
        Fetch the tokens consumed by a chat, including its child agents.

        Args:
            chat_id: The ID of the chat thread.
            user_id: The ID of the user.
        Returns:
            Token totals broken down by agent, source and model.
        """
        records = await self._load_token_usage(user_id, chat_id)
        return {"chatId": chat_id, **_summarize_usage(records)}

    async def record_chat_usage(self, chat_id: str, user_id: str, usage: dict) -> None:
        """
        Record the usage of LLM calls made outside the agent graph, attributing it to a chat.

        Each update is stored in its own ``<chat_id>::usage::<key>`` thread, so concurrent
        calls never overwrite each other and the usage is read and deleted with the chat.

        Args:
            chat_id: The ID of the chat the calls belong to.
            user_id: The ID of the user.
            usage: A ``{key: token_usage entry}`` update.
        """
        checkpointer = self.get_checkpointer()
        for key, entry in usage.items():
            version = checkpointer.get_next_version(None, None)
            checkpoint = empty_checkpoint()
            checkpoint["channel_values"] = {"token_usage": {key: entry}}
            checkpoint["channel_versions"] = {"token_usage": version}
            await checkpointer.aput(
                config=RunnableConfig(configurable={
                    "thread_id": f"{chat_id}{_USAGE_THREAD_SEPARATOR}{key}", "checkpoint_ns": "",
                }),
                checkpoint=checkpoint,
                metadata=cast(CheckpointMetadata, {"user_id": user_id, "source": "update", "step": 0, "parents": {}}),
                new_versions={"token_usage": version},
            )

    async def fetch_chat(self, chat_id: str, user_id: str) -> dict | None:
        """
        Fetch a specific chat thread from the chat index, indexing it from its latest
        checkpoint if it is not indexed yet.

        Args:
            chat_id: The ID of the chat thread.
            user_id: The ID of the user.
        Returns:
            A chat thread record or None if not found.
        """
        # Fast path: the chat is already indexed. It is not when it is in its first turn, empty,
        # from before the chat index and not yet migrated, failed to be indexed, or not this user's;
        # then fall back to its latest checkpoint below.
        item = await self.store.aget(_chats_namespace(user_id), chat_id)
        if item:
            return self._chat_row(chat_id, user_id, item.value)

        config = RunnableConfig(configurable={"thread_id": chat_id, "user_id": user_id})
        checkpoint_tuple = await self.get_checkpointer().aget_tuple(config=config)

        if checkpoint_tuple and checkpoint_tuple.metadata.get("user_id") == user_id:
            logging.debug(f"Found checkpoint_tuple for chat_id: {chat_id}, user_id: {user_id}")

            if self._is_empty_chat(checkpoint_tuple):
                logging.debug(f"Chat_id: {chat_id}, user_id: {user_id} is empty, skipping")
                return None

            chat_metadata = self._get_chat_metadata(checkpoint_tuple)
            await self._index_chat(chat_id, user_id, chat_metadata)
            return self._chat_row(chat_id, user_id, {"name": chat_metadata.get("name"), "createdAt": chat_metadata.get("created_at")})

        return None

    async def can_access_thread(self, thread_id: str, user_id: str) -> bool:
        """
        Check whether a user may read or write a thread.

        A thread that does not exist yet can be used by anyone, as it will be created for
        that user, unless another user's chat was indexed under it before its first turn
        failed (see ``index_new_chat``). A descendant thread (child agent, planner or usage)
        also requires access to its chat. An existing thread can only be used by the user that owns its latest
        checkpoint; one without an owner is refused.

        Args:
            thread_id: The ID of the thread.
            user_id: The ID of the user.
        Returns:
            True if the user may use the thread, False otherwise.
        """
        if not user_id:
            return False

        # A child-agent, planner or usage thread belongs to its chat: without this, another
        # user could create one the chat's owner has not used yet.
        chat_id = _split_thread_id(thread_id)[0]
        if chat_id != thread_id and not await self.can_access_thread(chat_id, user_id):
            return False

        config = RunnableConfig(configurable={"thread_id": thread_id})
        checkpoint_tuple = await self.get_checkpointer().aget_tuple(config=config)
        if not checkpoint_tuple:
            owner = await self.store.aget(_CHAT_OWNERS_NAMESPACE, thread_id)
            return not owner or owner.value.get("user_id") == user_id

        return checkpoint_tuple.metadata.get("user_id") == user_id

    async def _delete_chat_owner(self, chat_id: str, user_id: str) -> None:
        owner = await self.store.aget(_CHAT_OWNERS_NAMESPACE, chat_id)
        if owner and owner.value.get("user_id") == user_id:
            await self.store.adelete(_CHAT_OWNERS_NAMESPACE, chat_id)

    async def update_chat(self, chat_id: str, user_id: str, chat_data: dict) -> dict | None:
        """
        Update a specific chat thread for a specific user.

        Args:
            chat_id: The ID of the chat thread.
            user_id: The ID of the user.
            chat_data: The chat data to update.
        Returns:
            The updated chat thread record.
        """
        chat = await self.fetch_chat(chat_id, user_id)
        if not chat:
            return None

        name = chat_data.get("name")
        if name and isinstance(name, str):
            chat["name"] = name
            await self._index_chat(chat_id, user_id, {"name": name, "created_at": chat.get("createdAt")})

        return chat
    
    async def delete_chat(self, chat_id: str, user_id: str) -> None:
        """
        Delete a specific chat thread for a specific user, with its child-agent and usage threads.

        Args:
            chat_id: The ID of the chat thread.
            user_id: The ID of the user.
        """
        config = RunnableConfig(configurable={"thread_id": chat_id})
        checkpoint_tuple = await self.get_checkpointer().aget_tuple(config=config)

        if checkpoint_tuple and checkpoint_tuple.metadata.get("user_id") == user_id:
            thread_ids = {chat_id}
            async for child_tuple in self.get_checkpointer().alist(config=None, filter={"user_id": user_id}):
                thread_id = child_tuple.config.get("configurable", {}).get("thread_id", "")
                if _split_thread_id(thread_id)[0] == chat_id:
                    thread_ids.add(thread_id)

            for thread_id in thread_ids:
                await self.get_checkpointer().adelete_thread(thread_id)
                logging.debug(f"Deleted thread: {thread_id}, user_id: {user_id}")

        # Outside the ownership check: a chat indexed before its first turn may have no
        # checkpoint (the turn failed), and the user's namespace only holds their own chats.
        await self.store.adelete(_chats_namespace(user_id), chat_id)
        await self._delete_chat_owner(chat_id, user_id)

    async def fetch_messages(self, chat_id: str, user_id: str, filters: dict = {}) -> list:
        """
        TODO: implement tags filtering logic.
        Fetch messages from the database based on filter configuration.

        Args:
            chat_id: The ID of the chat thread.
            user_id: The ID of the user.
            filters: A dictionary to filter messages.
        Returns:
            A list of message records.
            
        Filters example:
            tag_filters = [
                { "human": ["welcome"] },
                { "ai": ["welcome"] },
            ]
        """
        limit = filters.get("limit")

        rows = []
        
        config = RunnableConfig(configurable={"thread_id": chat_id, "user_id": user_id})
        checkpoint_tuple = await self.get_checkpointer().aget_tuple(config=config)

        if not checkpoint_tuple or checkpoint_tuple.metadata.get("user_id") != user_id:
            return rows

        all_messages = checkpoint_tuple.checkpoint.get("channel_values", {}).get("messages_history", [])

        for message in all_messages:
            if message.type == 'human' and message.content != "":
                request_metadata = message.additional_kwargs.get("request_metadata", {})
                tags = request_metadata.get("tags", [])

                rows.append({
                    "chatId": chat_id,
                    "role": "user",
                    "agent": request_metadata.get("agent", None),
                    "message": message.content.split(CONTEXT_PARAMETERS_SUFFIX)[0],
                    "context": request_metadata.get("context", None),
                    "labels": request_metadata.get("labels", None),
                    "tags": tags,
                    "createdAt": message.additional_kwargs.get("created_at"),
                })
            elif message.type == 'ai' and (
                # .text skips non-text content blocks (e.g. tool_use-only messages from Bedrock/Anthropic)
                str(message.text) or message.additional_kwargs.get("mcp_response") or message.additional_kwargs.get("stopped")
            ):
                request_metadata = message.additional_kwargs.get("request_metadata", {})
                text = str(message.text)
                mcp_response = message.additional_kwargs.get("mcp_response") or ""

                # A stopped message is emitted as two rows (partial text, then an empty marker with
                # "stopped") so the UI gets the same two messages as the live stream. Written by
                # _record_stopped_in_history in routers/websocket.py. Keep both in sync.
                if text or mcp_response:
                    rows.append({
                        "chatId": chat_id,
                        "role": "agent",
                        "agent": request_metadata.get("agent", None),
                        "message": mcp_response + text,
                        "tools": message.additional_kwargs.get("ui_tools", []),
                        "tags": request_metadata.get("tags", []),
                        "createdAt": message.additional_kwargs.get("created_at"),
                    })

                if message.additional_kwargs.get("stopped"):
                    rows.append({
                        "chatId": chat_id,
                        "role": "agent",
                        "agent": request_metadata.get("agent", None),
                        "message": "",
                        "tools": [],
                        "tags": request_metadata.get("tags", []),
                        "stopped": message.additional_kwargs.get("stopped", ""),
                        "createdAt": message.additional_kwargs.get("created_at"),
                    })
            elif message.type == 'tool' and message.additional_kwargs.get("interrupt_message", "") != "":
                rows.append({
                    "chatId": chat_id,
                    "role": "agent",
                    "agent": message.additional_kwargs.get("selected_agent", ""),
                    "message": message.additional_kwargs.get("interrupt_message", ""),
                    "confirmation": message.additional_kwargs.get("confirmation", None),
                    "tools": message.additional_kwargs.get("ui_tools", []) or (getattr(message, "artifact", None) or {}).get("ui_tools", []),
                    "createdAt": message.additional_kwargs.get("created_at"),
                })
            

            if limit and len(rows) >= limit:
                return rows[:limit]

        return rows

async def create_memory_manager() -> MemoryManager:
    """
    Factory function to create a MemoryManager instance.

    Returns:
        An instance of MemoryManager.
    """
    
    manager = MemoryManager()
    await manager.initialize()

    logging.info("MemoryManager created and initialized")
    return manager
