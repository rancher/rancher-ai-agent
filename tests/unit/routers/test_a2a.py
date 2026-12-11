from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from app.routers.a2a import mount_a2a
from app.services.agent.loader import AgentConfig

CARD_PATH = "/.well-known/agent-card.json"
RPC_PATH = "/v1/api/a2a"
HEADERS = {"A2A-Version": "1.0", "Authorization": "Bearer good"}


def test_nothing_is_exposed_unless_enabled(monkeypatch):
    monkeypatch.delenv("A2A_ENABLED", raising=False)

    assert _client().get(CARD_PATH).status_code == 404


def test_public_card_is_served_without_credentials_and_lists_no_agents(enabled):
    response = _client().get(CARD_PATH)

    assert response.status_code == 200
    card = response.json()
    assert card["name"] == "Liz"
    assert [skill["id"] for skill in card["skills"]] == ["liz"]
    assert card["supportedInterfaces"][0]["url"] == "https://rancher.example.com/v1/api/a2a"


def test_rpc_endpoint_requires_credentials(enabled):
    response = _client().post(RPC_PATH, json={}, headers={"A2A-Version": "1.0"})

    assert response.status_code == 401


def test_extended_card_lists_the_agents_the_user_can_reach(enabled):
    body = {"jsonrpc": "2.0", "id": 1, "method": "GetExtendedAgentCard", "params": {}}
    with patch("app.routers.a2a.get_user_id_from_token", _resolve), \
         patch("app.routers.a2a.load_agents_for_user",
               AsyncMock(return_value=[_agent("rancher"), _agent("fleet")])):
        response = _client().post(RPC_PATH, json=body, headers=HEADERS)

    skills = response.json()["result"]["skills"]
    assert [s["id"] for s in skills] == ["rancher", "fleet"]


def test_tasks_stay_in_memory_when_storage_is_disabled(enabled, monkeypatch):
    monkeypatch.setenv("DB_ENABLED", "false")
    app = FastAPI()

    mount_a2a(app)

    assert app.state.a2a_engine is None


def test_tasks_use_the_database_when_storage_is_enabled(enabled, monkeypatch):
    monkeypatch.setenv("DB_ENABLED", "true")
    monkeypatch.setenv("DB_CONNECTION_STRING", "postgresql://u:p@db/liz")
    app = FastAPI()

    mount_a2a(app)

    assert app.state.a2a_engine.url.drivername == "postgresql+psycopg_async"


def _agent(name: str) -> AgentConfig:
    return AgentConfig(
        name=name, displayName=name.title(), description=f"{name} agent",
        system_prompt="p", mcp_url="",
    )


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("A2A_ENABLED", "true")
    monkeypatch.setenv("A2A_BASE_URL", "https://rancher.example.com")


def _client() -> TestClient:
    app = FastAPI()
    mount_a2a(app)
    return TestClient(app)


async def _resolve(cookies):
    return "u-1" if cookies.get("R_SESS") == "good" else None
