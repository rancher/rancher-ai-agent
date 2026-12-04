"""Unit tests for the CIBA grants of AITaskDefinitions (app/services/aitask_grant.py)."""

import base64
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from kubernetes.client.rest import ApiException

from app.services import aitask_grant, ciba

NS = "cattle-ai-agent-system"
CIBA_SPEC = {"approver": "u-abc", "scopes": ["write", "read"]}


class FakeCore:
    """Minimal in-memory CoreV1Api for Secrets, with resourceVersion checks."""

    def __init__(self):
        self.secrets: dict[str, SimpleNamespace] = {}
        self.version = 0

    def _store(self, body, name):
        self.version += 1
        data = {k: base64.b64encode(v.encode()).decode() for k, v in (body.string_data or {}).items()}
        owners = body.metadata.owner_references or []
        self.secrets[name] = SimpleNamespace(
            data=data,
            metadata=SimpleNamespace(
                labels=body.metadata.labels, resource_version=str(self.version), owner_references=owners,
            ),
        )
        return self.secrets[name]

    def read_namespaced_secret(self, name, namespace):
        if name not in self.secrets:
            raise ApiException(status=404)
        return self.secrets[name]

    def create_namespaced_secret(self, namespace, body):
        if body.metadata.name in self.secrets:
            raise ApiException(status=409)
        return self._store(body, body.metadata.name)

    def replace_namespaced_secret(self, name, namespace, body):
        current = self.secrets.get(name)
        if current is None:
            raise ApiException(status=404)
        if body.metadata.resource_version and body.metadata.resource_version != current.metadata.resource_version:
            raise ApiException(status=409)
        return self._store(body, name)

    def delete_namespaced_secret(self, name, namespace):
        if self.secrets.pop(name, None) is None:
            raise ApiException(status=404)

    def data(self, definition="daily") -> dict:
        secret = self.secrets[aitask_grant.grant_secret_name(definition)]
        return {k: base64.b64decode(v).decode() for k, v in secret.data.items()}


@pytest.fixture
def core():
    fake = FakeCore()
    with patch.object(aitask_grant, "_core", return_value=fake):
        yield fake


@pytest.fixture(autouse=True)
def approver_exists():
    with patch.object(aitask_grant, "approver_exists", AsyncMock(return_value=True)) as m:
        yield m


@pytest.fixture
def start_request():
    with patch.object(aitask_grant.ciba, "start_request", AsyncMock(
        return_value=ciba.CibaRequest(auth_req_id="ciba-1.secret", expires_in=600, interval=5),
    )) as m:
        yield m


@pytest.fixture
def poll():
    with patch.object(aitask_grant.ciba, "poll", AsyncMock(return_value=ciba.Pending())) as m:
        yield m


@pytest.fixture
def refresh():
    with patch.object(aitask_grant.ciba, "refresh", AsyncMock()) as m:
        yield m


@pytest.fixture
def patch_status():
    with patch.object(aitask_grant, "patch_authorization_status", AsyncMock()) as m:
        yield m


@pytest.mark.asyncio
async def test_reconcile_starts_request(core, start_request, poll):
    sleep_for, grant = await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)

    start_request.assert_awaited_once()
    login_hint, scopes, message = start_request.call_args.args
    assert (login_hint, scopes) == ("u-abc", ["read", "write"])
    assert "daily" in message
    assert grant["state"] == aitask_grant.STATE_PENDING
    assert sleep_for == 5
    stored = core.data()
    assert stored["auth_req_id"] == "ciba-1.secret"
    assert core.secrets["aitask-grant-daily"].metadata.labels[aitask_grant.LABEL_TASK_GRANT] == "true"
    assert core.secrets["aitask-grant-daily"].metadata.owner_references[0].uid == "uid-1"

    status = aitask_grant.authorization_status(grant)
    assert status["state"] == "Pending"
    assert status["requestID"] == "ciba-1"
    assert status["scopes"] == ["read", "write"]
    assert "secret" not in str(status)


@pytest.mark.asyncio
async def test_reconcile_authorized(core, start_request, poll):
    await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)
    poll.return_value = ciba.TokenResponse(access_token="tok1", expires_in=900, refresh_token="r1")

    sleep_for, grant = await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)

    assert grant["state"] == aitask_grant.STATE_AUTHORIZED
    assert sleep_for == aitask_grant.IDLE_SECONDS
    stored = core.data()
    assert stored["refresh_token"] == "r1"
    assert "auth_req_id" not in stored
    # The owner reference is kept when the Secret is replaced.
    assert core.secrets["aitask-grant-daily"].metadata.owner_references[0].uid == "uid-1"
    status = aitask_grant.authorization_status(grant)
    assert status["requestID"] is None and status["authorizedAt"]
    assert "r1" not in str(status) and "tok1" not in str(status)
    assert (await aitask_grant.authorization_state(NS, "daily", CIBA_SPEC)) == (True, "")


@pytest.mark.asyncio
async def test_denied_is_not_asked_again(core, start_request, poll):
    await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)
    poll.side_effect = ciba.CibaDenied("no")

    _, grant = await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)
    assert grant["state"] == aitask_grant.STATE_DENIED

    _, grant = await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)
    assert grant["state"] == aitask_grant.STATE_DENIED
    assert start_request.await_count == 1
    ok, message = await aitask_grant.authorization_state(NS, "daily", CIBA_SPEC)
    assert not ok and "Denied" in message


@pytest.mark.asyncio
async def test_expired_request(core, start_request, poll):
    await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)
    poll.side_effect = ciba.CibaExpired("expired")

    _, grant = await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)
    assert grant["state"] == aitask_grant.STATE_EXPIRED


@pytest.mark.asyncio
async def test_spec_change_voids_grant(core, start_request, poll):
    await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)
    poll.return_value = ciba.TokenResponse(access_token="tok1", expires_in=900, refresh_token="r1")
    await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)
    poll.return_value = ciba.Pending()

    _, grant = await aitask_grant.reconcile(NS, "daily", "uid-1", {"approver": "u-other", "scopes": ["read"]})

    assert grant["state"] == aitask_grant.STATE_PENDING
    assert grant["approver"] == "u-other"
    assert start_request.await_count == 2
    assert (await aitask_grant.authorization_state(NS, "daily", CIBA_SPEC))[0] is False


@pytest.mark.asyncio
async def test_start_authorization_replaces_grant(core, start_request, poll):
    await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)
    poll.side_effect = ciba.CibaDenied("no")
    await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)

    grant = await aitask_grant.start_authorization(NS, "daily", "uid-1", CIBA_SPEC)

    assert grant["state"] == aitask_grant.STATE_PENDING
    assert core.data()["state"] == aitask_grant.STATE_PENDING


@pytest.mark.asyncio
async def test_unknown_approver_fails(core, start_request, approver_exists):
    approver_exists.return_value = False

    _, grant = await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)

    assert grant["state"] == aitask_grant.STATE_FAILED
    assert "doesn't exist" in grant["message"]
    start_request.assert_not_called()


@pytest.mark.asyncio
async def test_refused_request_fails(core, start_request):
    start_request.side_effect = ciba.CibaError("too many pending requests")

    _, grant = await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)

    assert grant["state"] == aitask_grant.STATE_FAILED
    assert "too many" in grant["message"]


async def _authorized(core, start_request, poll, token: ciba.TokenResponse):
    await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)
    poll.return_value = token
    await aitask_grant.reconcile(NS, "daily", "uid-1", CIBA_SPEC)


@pytest.mark.asyncio
async def test_run_token_uses_valid_token(core, start_request, poll, refresh):
    await _authorized(core, start_request, poll, ciba.TokenResponse("tok1", 3600, "r1"))

    assert await aitask_grant.run_token(NS, "daily", CIBA_SPEC) == "tok1"
    refresh.assert_not_called()


@pytest.mark.asyncio
async def test_run_token_refreshes_and_rotates(core, start_request, poll, refresh):
    await _authorized(core, start_request, poll, ciba.TokenResponse("tok1", 60, "r1"))
    refresh.return_value = ciba.TokenResponse("tok2", 900, "r2")

    assert await aitask_grant.run_token(NS, "daily", CIBA_SPEC) == "tok2"

    refresh.assert_awaited_once_with("r1")
    stored = core.data()
    assert (stored["access_token"], stored["refresh_token"]) == ("tok2", "r2")
    assert int(stored["access_expires_at"]) > time.time() + 800


@pytest.mark.asyncio
async def test_run_token_invalid_refresh_expires_grant(core, start_request, poll, refresh, patch_status):
    await _authorized(core, start_request, poll, ciba.TokenResponse("tok1", 60, "r1"))
    refresh.side_effect = ciba.CibaInvalidGrant("revoked")

    with pytest.raises(aitask_grant.GrantError, match="Authorize it again"):
        await aitask_grant.run_token(NS, "daily", CIBA_SPEC)

    assert core.data()["state"] == aitask_grant.STATE_EXPIRED
    assert "refresh_token" not in core.data()
    assert patch_status.call_args.args[2]["state"] == aitask_grant.STATE_EXPIRED


@pytest.mark.asyncio
async def test_run_token_without_refresh_token(core, start_request, poll, refresh, patch_status):
    await _authorized(core, start_request, poll, ciba.TokenResponse("tok1", 120, None))
    assert "no refresh token" in core.data()["message"]

    # Still valid (more than MIN_TOKEN_SECONDS left): used as is.
    assert await aitask_grant.run_token(NS, "daily", CIBA_SPEC) == "tok1"

    secret = core.secrets["aitask-grant-daily"]
    secret.data["access_expires_at"] = base64.b64encode(str(int(time.time())).encode()).decode()
    with pytest.raises(aitask_grant.GrantError, match="expired"):
        await aitask_grant.run_token(NS, "daily", CIBA_SPEC)
    assert core.data()["state"] == aitask_grant.STATE_EXPIRED
    refresh.assert_not_called()


@pytest.mark.asyncio
async def test_run_token_not_authorized(core):
    with pytest.raises(aitask_grant.GrantError, match="not authorized"):
        await aitask_grant.run_token(NS, "daily", CIBA_SPEC)
