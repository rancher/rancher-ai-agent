"""Run tracing shared by every transport adapter (WebSocket, A2A)."""

import os

from langfuse.langchain import CallbackHandler

_LANGFUSE_SETTINGS = ("LANGFUSE_SECRET_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_HOST")


def tracing_callbacks() -> list:
    """The callbacks that trace a run in Langfuse, or none when Langfuse is not fully configured."""
    if all(os.environ.get(name) for name in _LANGFUSE_SETTINGS):
        return [CallbackHandler()]
    return []
