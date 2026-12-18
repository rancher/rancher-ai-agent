from unittest.mock import MagicMock, patch

import pytest

from app.services.agent.tracing import tracing_callbacks

VARS = ("LANGFUSE_SECRET_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_HOST")


def test_no_callbacks_when_langfuse_is_not_configured(monkeypatch):
    _configure(monkeypatch, set())

    assert tracing_callbacks() == []


@pytest.mark.parametrize("missing", VARS)
def test_no_callbacks_when_a_langfuse_setting_is_missing(monkeypatch, missing):
    _configure(monkeypatch, set(VARS) - {missing})

    assert tracing_callbacks() == []


def test_a_langfuse_handler_when_it_is_fully_configured(monkeypatch):
    _configure(monkeypatch, set(VARS))

    with patch("app.services.agent.tracing.CallbackHandler") as handler:
        handler.return_value = MagicMock()
        callbacks = tracing_callbacks()

    assert callbacks == [handler.return_value]


def _configure(monkeypatch, present: set[str]) -> None:
    for name in VARS:
        if name in present:
            monkeypatch.setenv(name, "x")
        else:
            monkeypatch.delenv(name, raising=False)
