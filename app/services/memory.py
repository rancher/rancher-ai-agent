import os
import re
import logging
from enum import Enum
from typing import cast
from psycopg_pool import AsyncConnectionPool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.base import CheckpointMetadata, CheckpointTuple, empty_checkpoint
from langchain_core.runnables.config import RunnableConfig

from ..services.agent.loader import DEFAULT_AGENT_NAME
from ..constants import CONTEXT_PARAMETERS_SUFFIX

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
# A thinking phase of the model (up to the end of the text when it is not closed), or a stray closing tag.
_THINKING = re.compile(r"<think>.*?(?:</think>|\Z)|</think>", re.DOTALL)


def _without_thinking(text: str) -> str:
    """Remove the model's thoughts from an answer. A text without them is returned unchanged."""
    answer, removed = _THINKING.subn("", text)
    return answer.strip() if removed else text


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

class MemoryManager:
    """
    Manages chat memories using a database or in-memory storage.
    """
    def __init__(self):
        self.db_enabled = os.environ.get("DB_ENABLED", "false").lower() == "true"
        self.db_url = os.environ.get("DB_CONNECTION_STRING", "")
        self.db_pool: AsyncConnectionPool | None = None
        self.checkpointer: AsyncPostgresSaver | InMemorySaver | None = None
        self.storage_type: StorageType | None = None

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
            self.storage_type = StorageType.POSTGRES

            logging.info("Using PostgreSQL Checkpointer for checkpoints.")
        else:
            self.checkpointer = InMemorySaver()
            self.storage_type = StorageType.IN_MEMORY
            
            logging.info("Using InMemorySaver for checkpoints.")
                        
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
        metadata = checkpointTuple.metadata
        channel_values = checkpointTuple.checkpoint.get("channel_values", {})

        name = metadata.get("chat_name", "")
        created_at = None
        
        messages = channel_values.get("messages_history", [])
        if messages and len(messages) > 0:
            # First message is used for chat metadata
            message = messages[0]

            additional_kwargs = message.additional_kwargs
            created_at = additional_kwargs.get("created_at") if additional_kwargs else None

            if not name:
                request_metadata = message.additional_kwargs.get("request_metadata", {})

                user_input = request_metadata.get("user_input", "")
                labels = request_metadata.get("labels", {})

                summary_label = labels.get("summary", "")
                if summary_label:
                    # Use summary label as chat name if available, sanitizing it by removing any HTML tags
                    name = re.sub(r'<[^>]+>', '', summary_label)
                else:
                    # Use content of first User message as default chat name
                    name = user_input if user_input else "Untitled Chat"

        return {
            "name": name,
            "created_at": created_at
        }

    async def fetch_chats(self, user_id: str, filters: dict = {}) -> list:
        """
        TODO: implement filtering logic.
        Fetch chat threads from the database for a specific user.

        Args:
            user_id: The ID of the user.
            filters: A dictionary to filter chat threads.

        Returns:
            A list of chat thread records.
        """
        rows = []

        chat_ids = set()
        async for checkpoint_tuple in self.get_checkpointer().alist(config=None, filter={"user_id": user_id}):
            chat_id = checkpoint_tuple.config.get("configurable", {}).get("thread_id", "")
            user_id = checkpoint_tuple.metadata.get("user_id", "")
            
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
        Fetch a specific chat thread from the database.

        Args:
            chat_id: The ID of the chat thread.
            user_id: The ID of the user.
        Returns:
            A chat thread record or None if not found.
        """
        config = RunnableConfig(configurable={"thread_id": chat_id, "user_id": user_id})
        checkpoint_tuple = await self.get_checkpointer().aget_tuple(config=config)

        if checkpoint_tuple and checkpoint_tuple.metadata.get("user_id") == user_id:
            logging.debug(f"Found checkpoint_tuple for chat_id: {chat_id}, user_id: {user_id}")

            if self._is_empty_chat(checkpoint_tuple):
                logging.debug(f"Chat_id: {chat_id}, user_id: {user_id} is empty, skipping")
                return None

            chat_metadata = self._get_chat_metadata(checkpoint_tuple)
            chat = {
                "id": chat_id,
                "userId": user_id,
                "name": chat_metadata.get("name"),
                "createdAt": chat_metadata.get("created_at"),
            }
            return chat

        return None

    async def can_access_thread(self, thread_id: str, user_id: str) -> bool:
        """
        Check whether a user may read or write a thread.

        A thread that does not exist yet can be used by anyone, as it will be created for
        that user. An existing thread can only be used by the user that owns its latest
        checkpoint; one without an owner is refused.

        Args:
            thread_id: The ID of the thread.
            user_id: The ID of the user.
        Returns:
            True if the user may use the thread, False otherwise.
        """
        if not user_id:
            return False

        config = RunnableConfig(configurable={"thread_id": thread_id})
        checkpoint_tuple = await self.get_checkpointer().aget_tuple(config=config)
        if not checkpoint_tuple:
            return True

        return checkpoint_tuple.metadata.get("user_id") == user_id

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
        name = chat_data.get("name")
        
        if name and isinstance(name, str) and len(name) > 0:
            config = RunnableConfig(configurable={ "thread_id": chat_id, "user_id": user_id, "checkpoint_ns": ""})
            
            checkpoint_tuple = await self.get_checkpointer().aget_tuple(config)
            
            if checkpoint_tuple and checkpoint_tuple.metadata.get("user_id") == user_id:
                current_metadata = dict(checkpoint_tuple.metadata) if checkpoint_tuple.metadata else {}

                new_metadata = {**current_metadata, "chat_name": name}

                await self.get_checkpointer().aput(
                    config=config,
                    checkpoint=checkpoint_tuple.checkpoint,
                    metadata=cast(CheckpointMetadata, new_metadata),
                    new_versions={}
                )

        chat = await self.fetch_chat(chat_id, user_id)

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
                text = _without_thinking(str(message.text))
                mcp_response = message.additional_kwargs.get("mcp_response") or ""

                # A stopped message is emitted as two rows (partial text, then an empty marker with
                # "stopped") so the UI gets the same two messages as the live stream. When only
                # thoughts were streamed there is just the marker. Written by
                # _record_stopped_in_history in routers/websocket.py. Keep both in sync.
                if text or mcp_response or message.additional_kwargs.get("ui_tools"):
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
