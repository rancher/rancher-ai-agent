"""Unit tests for the Chat Events helpers."""

from types import SimpleNamespace

from app.services.agent.chat_events import run_tokens


def test_run_tokens_counts_only_the_new_calls_of_the_agent():
    earlier = {"a": {"source": "agent", "total_tokens": 1000}}
    before = SimpleNamespace(values={"token_usage": earlier})
    after = SimpleNamespace(values={"token_usage": {
        **earlier,
        "b": {"source": "agent", "total_tokens": 100},
        "c": {"source": "summarization", "total_tokens": 20},
        "d": {"source": "agent", "total_tokens": 0, "reported": False},
        "e": {"source": "ui-tools", "total_tokens": 300},
    }})

    assert run_tokens(before, after) == 120
