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


def test_the_public_agent_card_is_logged_on_startup(enabled, caplog):
    with caplog.at_level("INFO"):
        mount_a2a(FastAPI())

    assert "Agent Card" in caplog.text
    assert '"name": "Liz"' in caplog.text
    assert "https://rancher.example.com/v1/api/a2a" in caplog.text


def test_nothing_is_logged_when_a2a_is_disabled(monkeypatch, caplog):
    monkeypatch.delenv("A2A_ENABLED", raising=False)

    with caplog.at_level("INFO"):
        mount_a2a(FastAPI())

    assert "Agent Card" not in caplog.text


def test_public_card_offers_oauth_through_rancher(enabled):
    card = _client().get(CARD_PATH).json()

    flow = card["securitySchemes"]["rancherOAuth"]["oauth2SecurityScheme"]["flows"]["authorizationCode"]
    assert flow["authorizationUrl"] == "https://rancher.example.com/oidc/authorize"
    assert flow["tokenUrl"] == "https://rancher.example.com/oidc/token"
    assert "rancherToken" in card["securitySchemes"]


def test_extended_card_offers_oauth_too(enabled):
    body = {"jsonrpc": "2.0", "id": 1, "method": "GetExtendedAgentCard", "params": {}}
    with patch("app.routers.a2a.get_user_id_from_token", _resolve), \
         patch("app.routers.a2a.load_agents_for_user", AsyncMock(return_value=[_agent("rancher")])):
        response = _client().post(RPC_PATH, json=body, headers=HEADERS)

    assert "rancherOAuth" in response.json()["result"]["securitySchemes"]


def test_the_rancher_url_falls_back_to_the_cluster_setting(enabled, monkeypatch):
    monkeypatch.delenv("RANCHER_URL")

    with patch("app.routers.a2a.load_rancher_url", return_value="https://internal.example.com"):
        card = _client().get(CARD_PATH).json()

    flow = card["securitySchemes"]["rancherOAuth"]["oauth2SecurityScheme"]["flows"]["authorizationCode"]
    assert flow["authorizationUrl"] == "https://internal.example.com/oidc/authorize"


def test_the_card_url_falls_back_to_the_rancher_url_found_in_the_cluster(enabled, monkeypatch):
    monkeypatch.delenv("RANCHER_URL")
    monkeypatch.delenv("A2A_BASE_URL", raising=False)

    with patch("app.routers.a2a.load_rancher_url", return_value="https://internal.example.com"):
        card = _client().get(CARD_PATH).json()

    assert card["supportedInterfaces"][0]["url"] == f"https://internal.example.com{RPC_PATH}"


def test_a2a_stays_off_without_a_rancher_url(enabled, monkeypatch, caplog):
    monkeypatch.delenv("RANCHER_URL")

    with patch("app.routers.a2a.load_rancher_url", return_value=None), caplog.at_level("WARNING"):
        response = _client().get(CARD_PATH)

    assert response.status_code == 404
    assert "RANCHER_URL" in caplog.text


def test_a_blank_rancher_url_counts_as_unset(enabled, monkeypatch):
    monkeypatch.setenv("RANCHER_URL", "  ")

    with patch("app.routers.a2a.load_rancher_url", return_value=None):
        assert _client().get(CARD_PATH).status_code == 404


def _agent(name: str) -> AgentConfig:
    return AgentConfig(
        name=name, displayName=name.title(), description=f"{name} agent",
        system_prompt="p", mcp_url="",
    )


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("A2A_ENABLED", "true")
    monkeypatch.setenv("A2A_BASE_URL", "https://rancher.example.com")
    monkeypatch.setenv("RANCHER_URL", "https://rancher.example.com")


def _client() -> TestClient:
    app = FastAPI()
    mount_a2a(app)
    return TestClient(app)


async def _resolve(cookies):
    return "u-1" if cookies.get("R_SESS") == "good" else None
