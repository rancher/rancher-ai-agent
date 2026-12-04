"""Unit tests for the Rancher CIBA client (app/services/ciba.py)."""

import time
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.services import ciba


def _resp(status_code: int, body: dict | None = None) -> httpx.Response:
    return httpx.Response(status_code, json=body if body is not None else {})


@pytest.fixture
def post_form():
    with patch.object(ciba, "_post_form", AsyncMock()) as m:
        yield m


@pytest.fixture(autouse=True)
def no_sleep():
    with patch.object(ciba, "_sleep", AsyncMock()) as m:
        yield m


def test_binding_message_printable_and_truncated():
    assert ciba.binding_message("scale\ndefault/web\t2->5") == "scale default/web 2->5"
    long = ciba.binding_message("x" * 150)
    assert len(long) == 100 and long.endswith("...")


def test_request_id_of():
    assert ciba.request_id_of("ciba-0123.secret") == "ciba-0123"


def test_credentials_require_enabled(monkeypatch):
    ciba._reset_credentials_cache()
    monkeypatch.delenv("CIBA_ENABLED", raising=False)
    with pytest.raises(ciba.CibaNotConfigured):
        ciba.client_credentials()


def test_credentials_from_env(monkeypatch):
    ciba._reset_credentials_cache()
    monkeypatch.setenv("CIBA_ENABLED", "true")
    monkeypatch.setenv("CIBA_CLIENT_ID", "client")
    monkeypatch.setenv("CIBA_CLIENT_SECRET", "secret")
    try:
        assert ciba.client_credentials() == ("client", "secret")
    finally:
        ciba._reset_credentials_cache()


def test_credentials_missing_secret_name(monkeypatch):
    ciba._reset_credentials_cache()
    monkeypatch.setenv("CIBA_ENABLED", "true")
    monkeypatch.delenv("CIBA_CLIENT_ID", raising=False)
    monkeypatch.delenv("CIBA_CLIENT_SECRET_NAME", raising=False)
    with pytest.raises(ciba.CibaNotConfigured):
        ciba.client_credentials()


@pytest.mark.asyncio
async def test_start_request(post_form):
    post_form.return_value = _resp(200, {"auth_req_id": "ciba-1.secret", "expires_in": 600, "interval": 5})

    request = await ciba.start_request("u-abc", ["read", "write"], "AITask x: scale\nweb")

    path, data = post_form.call_args.args
    assert path == "/oidc/bc-authorize"
    assert data == {"login_hint": "u-abc", "scope": "read write", "binding_message": "AITask x: scale web"}
    assert request.request_id == "ciba-1"
    assert (request.expires_in, request.interval) == (600, 5)


@pytest.mark.asyncio
async def test_start_request_refused(post_form):
    post_form.return_value = _resp(400, {"error": "invalid_request", "error_description": "too many pending requests"})
    with pytest.raises(ciba.CibaError, match="too many pending requests"):
        await ciba.start_request("u-abc", ["read"], "x")


@pytest.mark.asyncio
async def test_poll_token(post_form):
    post_form.return_value = _resp(200, {"access_token": "ext/token-a:b", "expires_in": 900, "refresh_token": "r1"})

    result = await ciba.poll("ciba-1.secret")

    assert post_form.call_args.args[1] == {"grant_type": ciba.CIBA_GRANT_TYPE, "auth_req_id": "ciba-1.secret"}
    assert isinstance(result, ciba.TokenResponse)
    assert (result.access_token, result.expires_in, result.refresh_token) == ("ext/token-a:b", 900, "r1")


@pytest.mark.asyncio
async def test_poll_pending_and_slow_down(post_form):
    post_form.return_value = _resp(400, {"error": "authorization_pending"})
    assert isinstance(await ciba.poll("a.b"), ciba.Pending)

    post_form.return_value = _resp(400, {"error": "slow_down"})
    result = await ciba.poll("a.b", interval=58)
    assert isinstance(result, ciba.SlowDown) and result.interval == ciba.MAX_INTERVAL


@pytest.mark.asyncio
@pytest.mark.parametrize("error, exc", [
    ("access_denied", ciba.CibaDenied),
    ("expired_token", ciba.CibaExpired),
    ("invalid_grant", ciba.CibaInvalidGrant),
])
async def test_poll_final_errors(post_form, error, exc):
    post_form.return_value = _resp(400, {"error": error})
    with pytest.raises(exc):
        await ciba.poll("a.b")


@pytest.mark.asyncio
async def test_poll_server_error(post_form):
    post_form.return_value = _resp(500, {"error": "server_error"})
    with pytest.raises(ciba.CibaError) as e:
        await ciba.poll("a.b")
    assert type(e.value) is ciba.CibaError


@pytest.mark.asyncio
async def test_wait_for_token_handles_pending_slow_down_and_errors(post_form, no_sleep):
    post_form.side_effect = [
        _resp(400, {"error": "authorization_pending"}),
        _resp(400, {"error": "slow_down"}),
        _resp(500, {"error": "server_error"}),
        _resp(200, {"access_token": "tok", "expires_in": 60}),
    ]

    token = await ciba.wait_for_token("a.b", 5, time.time() + 600)

    assert token.access_token == "tok"
    assert [c.args[0] for c in no_sleep.call_args_list] == [5, 5, 10, 10]


@pytest.mark.asyncio
async def test_wait_for_token_denied(post_form):
    post_form.side_effect = [_resp(400, {"error": "authorization_pending"}), _resp(400, {"error": "access_denied"})]
    with pytest.raises(ciba.CibaDenied):
        await ciba.wait_for_token("a.b", 5, time.time() + 600)


@pytest.mark.asyncio
async def test_wait_for_token_deadline(post_form):
    post_form.return_value = _resp(400, {"error": "authorization_pending"})
    with pytest.raises(ciba.CibaExpired):
        await ciba.wait_for_token("a.b", 5, time.time() - 60)


@pytest.mark.asyncio
async def test_refresh(post_form):
    post_form.return_value = _resp(200, {"access_token": "tok2", "expires_in": 900, "refresh_token": "r2"})

    token = await ciba.refresh("r1")

    assert post_form.call_args.args[1] == {"grant_type": "refresh_token", "refresh_token": "r1"}
    assert (token.access_token, token.refresh_token) == ("tok2", "r2")


@pytest.mark.asyncio
async def test_refresh_invalid(post_form):
    post_form.return_value = _resp(400, {"error": "invalid_grant"})
    with pytest.raises(ciba.CibaInvalidGrant):
        await ciba.refresh("r1")


def _mock_http(status_code: int):
    client = AsyncMock()
    client.post.return_value = httpx.Response(status_code)
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=client)
    ctx.__aexit__ = AsyncMock(return_value=False)
    return client, patch("app.services.ciba.httpx.AsyncClient", return_value=ctx)


@pytest.mark.asyncio
@patch("app.services.ciba._get_tls_verify", return_value=True)
@patch("app.services.ciba._rancher_url", return_value="https://rancher.test")
async def test_decide_relays_with_user_token(_url, _tls):
    client, mock = _mock_http(204)
    with mock:
        await ciba.decide("user-login-token", "ciba-1", approve=True)

    url = client.post.call_args.args[0]
    kwargs = client.post.call_args.kwargs
    assert url == "https://rancher.test/oidc/ciba/requests/ciba-1"
    assert kwargs["json"] == {"decision": "approve"}
    assert kwargs["headers"]["Authorization"] == "Bearer user-login-token"


@pytest.mark.asyncio
@patch("app.services.ciba._get_tls_verify", return_value=True)
@patch("app.services.ciba._rancher_url", return_value="https://rancher.test")
async def test_decide_deny_not_found(_url, _tls):
    client, mock = _mock_http(404)
    with mock, pytest.raises(ciba.CibaNotFound):
        await ciba.decide("tok", "ciba-1", approve=False)
    assert client.post.call_args.kwargs["json"] == {"decision": "deny"}


@pytest.mark.asyncio
@patch("app.services.ciba._get_tls_verify", return_value=True)
@patch("app.services.ciba._rancher_url", return_value="https://rancher.test")
async def test_decide_rejected_token(_url, _tls):
    _, mock = _mock_http(401)
    with mock, pytest.raises(ciba.CibaError, match="login session token"):
        await ciba.decide("api-key", "ciba-1", approve=True)
