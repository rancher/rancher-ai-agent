import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from app.services.a2a.auth import A2AAuthMiddleware

PREFIX = "/v1/api/a2a"


def test_rejects_request_without_credentials():
    client, _ = _client({"good": "u-1"})

    response = client.post(PREFIX)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_rejects_invalid_token():
    client, _ = _client({"good": "u-1"})

    response = client.post(PREFIX, headers={"Authorization": "Bearer bad"})

    assert response.status_code == 401


def test_the_bearer_token_is_passed_on_in_the_request_state():
    client, seen = _client({"good": "u-1"})

    response = client.post(PREFIX, headers={"Authorization": "Bearer good"})

    assert response.status_code == 200
    assert seen["token"] == "good"
    assert seen["user_id"] == "u-1"


def test_the_bearer_token_is_not_turned_into_a_cookie():
    client, seen = _client({"good": "u-1"})

    client.post(PREFIX, headers={"Authorization": "Bearer good", "Cookie": "other=1"})

    assert seen["cookies"] == {"other": "1"}


def test_an_r_sess_cookie_alone_is_not_accepted():
    client, _ = _client({"good": "u-1"})

    response = client.post(PREFIX, headers={"Cookie": "R_SESS=good"})

    assert response.status_code == 401


def test_paths_outside_the_prefix_are_not_authenticated():
    client, _ = _client({})

    assert client.get("/.well-known/agent-card.json").status_code == 200
    assert client.get("/other").status_code == 200


def test_a_path_that_only_starts_like_the_prefix_is_not_protected():
    client, _ = _client({})

    assert client.post(PREFIX + "-other").status_code == 200


def _client(valid_tokens: dict[str, str]):
    """An app whose resolver accepts ``valid_tokens`` (token -> user id)."""
    seen = {}

    async def resolve_user(token):
        return valid_tokens.get(token)

    async def endpoint(request: Request):
        seen["cookies"] = dict(request.cookies)
        seen["user_id"] = request.scope["state"].get("user_id")
        seen["token"] = request.scope["state"].get("rancher_token")
        return JSONResponse({"ok": True})

    app = Starlette(routes=[
        Route(PREFIX, endpoint, methods=["POST"]),
        Route("/.well-known/agent-card.json", endpoint),
        Route("/other", endpoint),
        Route(PREFIX + "-other", endpoint, methods=["POST"]),
    ])
    app.add_middleware(A2AAuthMiddleware, path_prefix=PREFIX, resolve_user=resolve_user)
    return TestClient(app), seen
