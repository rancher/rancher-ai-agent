"""Chat Events: the steps of the work on a request (agent runs, MCP tool calls, UI tools choice) shown by the UI."""

import json
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from langchain_core.callbacks.manager import dispatch_custom_event


class ChatEvent:
    """One step of the work on a request; ``start()`` and ``end()`` build its two frames."""

    def __init__(self, type: str, name: str, **fields: str):
        self.tokens = 0
        self._started = time.monotonic()
        started_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        self._data = {"id": str(uuid.uuid4()), "type": type, "name": name, **fields, "startedAt": started_at}

    def start(self) -> str:
        return f"<processing-subagent-start>{json.dumps(self._data)}</processing-subagent-start>"

    def end(self) -> str:
        data = {**self._data, "durationMs": int((time.monotonic() - self._started) * 1000)}
        if self.tokens:
            data["tokens"] = self.tokens
        return f"<processing-subagent-end>{json.dumps(data)}</processing-subagent-end>"


@contextmanager
def chat_event(type: str, name: str, **fields: str):
    """Send the start and the end of a Chat Event around a step that runs inside a graph.

    A cancelled step (stop, new request) is not an ``Exception``: it sends no end.
    """
    event = ChatEvent(type, name, **fields)
    dispatch_custom_event("chat_event", event.start())
    try:
        yield event
    except Exception:
        dispatch_custom_event("chat_event", event.end())
        raise
    dispatch_custom_event("chat_event", event.end())


def run_tokens(before, after) -> int:
    """Tokens of the agent's LLM calls recorded between two states of its thread, without the UI tools choice."""
    known = before.values.get("token_usage") or {}
    usage = after.values.get("token_usage") or {}
    return sum(
        entry["total_tokens"]
        for call_id, entry in usage.items()
        if call_id not in known and entry["source"] != "ui-tools"
    )
