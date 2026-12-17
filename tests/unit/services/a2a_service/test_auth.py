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


def test_bearer_token_is_exposed_as_r_sess_cookie():
    client, seen = _client({"good": "u-1"})

    response = client.post(PREFIX, headers={"Authorization": "Bearer good"})

    assert response.status_code == 200
    assert seen["cookies"]["R_SESS"] == "good"
    assert seen["user_id"] == "u-1"


def test_accepts_existing_r_sess_cookie():
    client, seen = _client({"good": "u-1"})

    response = client.post(PREFIX, headers={"Cookie": "R_SESS=good"})

    assert response.status_code == 200
    assert seen["user_id"] == "u-1"


def test_bearer_token_overrides_a_stale_cookie_and_keeps_others():
    client, seen = _client({"good": "u-1"})

    response = client.post(
        PREFIX,
        headers={"Authorization": "Bearer good", "Cookie": "R_SESS=stale; other=1"},
    )

    assert response.status_code == 200
    assert seen["cookies"] == {"R_SESS": "good", "other": "1"}


def test_paths_outside_the_prefix_are_not_authenticated():
    client, _ = _client({})

    assert client.get("/.well-known/agent-card.json").status_code == 200
    assert client.get("/other").status_code == 200


def test_a_path_that_only_starts_like_the_prefix_is_not_protected():
    client, _ = _client({})

    assert client.post(PREFIX + "-other").status_code == 200


def _client(valid_tokens: dict[str, str]):
    """An app whose resolver accepts ``valid_tokens`` (R_SESS value -> user id)."""
    seen = {}

    async def resolve_user(cookies):
        return valid_tokens.get(cookies.get("R_SESS", ""))

    async def endpoint(request: Request):
        seen["cookies"] = dict(request.cookies)
        seen["user_id"] = request.scope["state"].get("user_id")
        return JSONResponse({"ok": True})

    app = Starlette(routes=[
        Route(PREFIX, endpoint, methods=["POST"]),
        Route("/.well-known/agent-card.json", endpoint),
        Route("/other", endpoint),
        Route(PREFIX + "-other", endpoint, methods=["POST"]),
    ])
    app.add_middleware(A2AAuthMiddleware, path_prefix=PREFIX, resolve_user=resolve_user)
    return TestClient(app), seen
