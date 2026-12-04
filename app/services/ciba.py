"""
Client of Rancher's CIBA (OpenID Connect Client-Initiated Backchannel Authentication) endpoints.

The agent is registered in Rancher as an ``OIDCClient`` with a ``backchannel`` block. With its
client credentials it can ask a Rancher user to approve a set of backchannel scopes:

* ``POST /oidc/bc-authorize`` starts a request for a user (``login_hint``) and returns an
  ``auth_req_id``. The part before the dot is the request ID, which is not secret: the user
  decides on it with ``POST /oidc/ciba/requests/{id}``. The full ``auth_req_id`` collects the
  token, so it is only stored where the agent alone can read it.
* ``POST /oidc/token`` with the CIBA grant is polled until the user approves (agent token),
  denies (``access_denied``) or lets the request expire (``expired_token``).
* ``POST /oidc/token`` with ``grant_type=refresh_token`` mints a new agent token from the
  refresh token of an approved request (assumed: Rancher's POC doesn't return one yet).

The agent never decides on a request itself. ``decide`` only relays the decision of a user,
sent with that user's own login token, as Rancher requires.

See ``docs/aitask-ciba.md``.
"""

import asyncio
import base64
import logging
import os
import time
from dataclasses import dataclass

import httpx
from kubernetes import client

from .agent.loader import _load_k8s_config
from .auth import _get_tls_verify, _load_rancher_url

CIBA_GRANT_TYPE = "urn:openid:params:grant-type:ciba"

MAX_BINDING_MESSAGE = 100
DEFAULT_INTERVAL = 5
MAX_INTERVAL = 60
SLOW_DOWN_STEP = 5

DEFAULT_NAMESPACE = "cattle-ai-agent-system"


class CibaError(Exception):
    """A CIBA request failed. The message is safe to show (no secrets)."""
    pass


class CibaDenied(CibaError):
    """The user denied the request (or was disabled after approving). Final."""
    pass


class CibaExpired(CibaError):
    """The user didn't decide in time. Final."""
    pass


class CibaInvalidGrant(CibaError):
    """Unknown or already collected ``auth_req_id``, or a refresh token that is no longer valid. Final."""
    pass


class CibaNotFound(CibaError):
    """``decide``: the request doesn't belong to the user, was already decided or expired."""
    pass


class CibaNotConfigured(CibaError):
    pass


@dataclass
class CibaRequest:
    auth_req_id: str
    expires_in: int
    interval: int

    @property
    def request_id(self) -> str:
        """The request ID the approver decides on (the part of ``auth_req_id`` before the dot)."""
        return request_id_of(self.auth_req_id)


@dataclass
class TokenResponse:
    access_token: str
    expires_in: int
    refresh_token: str | None = None
    scope: str | None = None


class Pending:
    """``poll``: the user hasn't decided yet."""
    pass


@dataclass
class SlowDown:
    """``poll``: polled too fast; poll at most every *interval* seconds."""
    interval: int


def request_id_of(auth_req_id: str) -> str:
    return auth_req_id.split(".", 1)[0]


def ciba_enabled() -> bool:
    """CIBA support is enabled with CIBA_ENABLED=true (Helm ``agenticTask.ciba.enabled``)."""
    return os.environ.get("CIBA_ENABLED", "false").lower() == "true"


def binding_message(text: str) -> str:
    """*text* as a valid binding message: printable characters only, at most 100."""
    cleaned = "".join(c if c.isprintable() else " " for c in text).strip()
    if len(cleaned) > MAX_BINDING_MESSAGE:
        cleaned = cleaned[: MAX_BINDING_MESSAGE - 3].rstrip() + "..."
    return cleaned


# --- configuration ---------------------------------------------------------------

_credentials: tuple[str, str] | None = None


def _reset_credentials_cache() -> None:
    global _credentials
    _credentials = None


def client_credentials() -> tuple[str, str]:
    """
    The OIDC client ID and secret of the agent.

    ``CIBA_CLIENT_ID``/``CIBA_CLIENT_SECRET`` (for development) win. Otherwise they are read from
    the Secret ``CIBA_CLIENT_SECRET_NAME`` in the agent namespace (keys ``client-id`` and
    ``client-secret``). Cached after the first read.

    Raises:
        CibaNotConfigured: If CIBA is disabled or the credentials are missing.
    """
    global _credentials
    if not ciba_enabled():
        raise CibaNotConfigured("CIBA is not enabled in the agent (agenticTask.ciba.enabled)")
    if _credentials:
        return _credentials

    client_id = os.environ.get("CIBA_CLIENT_ID", "").strip()
    client_secret = os.environ.get("CIBA_CLIENT_SECRET", "").strip()
    if not (client_id and client_secret):
        name = os.environ.get("CIBA_CLIENT_SECRET_NAME", "").strip()
        if not name:
            raise CibaNotConfigured("The CIBA client Secret is not configured (agenticTask.ciba.clientSecretName)")
        namespace = os.environ.get("POD_NAMESPACE", DEFAULT_NAMESPACE)
        try:
            _load_k8s_config()
            secret = client.CoreV1Api().read_namespaced_secret(name, namespace)
        except Exception as e:
            raise CibaNotConfigured(f"Unable to read the CIBA client Secret '{name}': {e}")
        data = secret.data or {}
        try:
            client_id = base64.b64decode(data.get("client-id", "")).decode().strip()
            client_secret = base64.b64decode(data.get("client-secret", "")).decode().strip()
        except Exception:
            client_id = client_secret = ""
        if not (client_id and client_secret):
            raise CibaNotConfigured(f"The CIBA client Secret '{name}' needs the keys client-id and client-secret")

    _credentials = (client_id, client_secret)
    return _credentials


def _rancher_url() -> str:
    url = os.environ.get("RANCHER_URL", "").strip() or _load_rancher_url()
    if not url:
        raise CibaNotConfigured("Rancher URL is not configured and could not be resolved")
    return url.rstrip("/")


# --- HTTP ----------------------------------------------------------------------

async def _post_form(path: str, data: dict) -> httpx.Response:
    client_id, client_secret = await asyncio.to_thread(client_credentials)
    url = f"{_rancher_url()}{path}"
    try:
        async with httpx.AsyncClient(timeout=10.0, verify=_get_tls_verify()) as http_client:
            return await http_client.post(
                url, data=data, auth=(client_id, client_secret), headers={"Accept": "application/json"},
            )
    except httpx.HTTPError as e:
        raise CibaError(f"Request to Rancher {path} failed: {e}") from e


def _error_of(resp: httpx.Response) -> tuple[str, str]:
    try:
        body = resp.json()
    except ValueError:
        return "", resp.text[:200]
    if not isinstance(body, dict):
        return "", str(body)[:200]
    return str(body.get("error") or ""), str(body.get("error_description") or "")


def _token_response(resp: httpx.Response) -> TokenResponse:
    body = resp.json()
    token = body.get("access_token")
    if not token:
        raise CibaError("Rancher returned no access token")
    return TokenResponse(
        access_token=token,
        expires_in=int(body.get("expires_in") or 0),
        refresh_token=body.get("refresh_token") or None,
        scope=body.get("scope"),
    )


async def start_request(login_hint: str, scopes: list[str], message: str, requested_expiry: int | None = None) -> CibaRequest:
    """
    Ask user *login_hint* (a Rancher user ID) to approve *scopes*, showing *message*.

    Rancher doesn't tell whether the user exists: a request for an unknown user just expires.

    Raises:
        CibaError: If Rancher refuses the request (e.g. too many pending requests).
    """
    data = {"login_hint": login_hint, "scope": " ".join(scopes)}
    msg = binding_message(message)
    if msg:
        data["binding_message"] = msg
    if requested_expiry:
        data["requested_expiry"] = str(int(requested_expiry))
    resp = await _post_form("/oidc/bc-authorize", data)
    if resp.status_code != 200:
        error, description = _error_of(resp)
        raise CibaError(f"Rancher refused the approval request (HTTP {resp.status_code}): {error} {description}".strip())
    body = resp.json()
    auth_req_id = body.get("auth_req_id")
    if not auth_req_id:
        raise CibaError("Rancher returned no auth_req_id")
    return CibaRequest(
        auth_req_id=auth_req_id,
        expires_in=int(body.get("expires_in") or 120),
        interval=int(body.get("interval") or DEFAULT_INTERVAL),
    )


async def poll(auth_req_id: str, interval: int = DEFAULT_INTERVAL) -> TokenResponse | Pending | SlowDown:
    """
    Poll the token endpoint once for *auth_req_id*.

    Raises:
        CibaDenied / CibaExpired / CibaInvalidGrant: Final outcomes.
        CibaError: Other errors (``server_error`` and network errors can be retried).
    """
    resp = await _post_form("/oidc/token", {"grant_type": CIBA_GRANT_TYPE, "auth_req_id": auth_req_id})
    if resp.status_code == 200:
        return _token_response(resp)
    error, description = _error_of(resp)
    if error == "authorization_pending":
        return Pending()
    if error == "slow_down":
        return SlowDown(min(interval + SLOW_DOWN_STEP, MAX_INTERVAL))
    if error == "access_denied":
        raise CibaDenied("The approver denied the request")
    if error == "expired_token":
        raise CibaExpired("The approval request expired before the approver decided")
    if error == "invalid_grant":
        raise CibaInvalidGrant("The approval request is unknown or was already used")
    raise CibaError(f"Rancher token endpoint returned HTTP {resp.status_code}: {error} {description}".strip())


async def wait_for_token(
    auth_req_id: str,
    interval: int,
    deadline: float,
    wake: "asyncio.Event | None" = None,
) -> TokenResponse:
    """
    Poll for *auth_req_id* until the user decides or the request expires (*deadline*, a
    ``time.time()`` value). Honours ``interval`` and ``slow_down``, and retries transient errors.
    Setting *wake* polls right away (e.g. after the user decided in the chat).

    Raises:
        CibaDenied / CibaExpired / CibaInvalidGrant / CibaNotConfigured.
    """
    interval = max(1, interval or DEFAULT_INTERVAL)
    while True:
        await _sleep(interval, wake)
        try:
            result = await poll(auth_req_id, interval)
        except (CibaDenied, CibaExpired, CibaInvalidGrant, CibaNotConfigured):
            raise
        except CibaError as e:
            if time.time() > deadline + interval:
                raise CibaExpired(f"The approval request expired ({e})")
            logging.warning(f"Polling CIBA request {request_id_of(auth_req_id)} failed, retrying: {e}")
            continue
        if isinstance(result, TokenResponse):
            return result
        if isinstance(result, SlowDown):
            interval = result.interval
        if time.time() > deadline + interval:
            # Rancher keeps expired requests for a while and answers expired_token; this is a fallback.
            raise CibaExpired("The approval request expired before the approver decided")


async def _sleep(seconds: float, wake: "asyncio.Event | None") -> None:
    if wake is None:
        await asyncio.sleep(seconds)
        return
    try:
        await asyncio.wait_for(wake.wait(), timeout=seconds)
        wake.clear()
    except asyncio.TimeoutError:
        pass


async def refresh(refresh_token: str) -> TokenResponse:
    """
    Mint a new agent token from *refresh_token*.

    Raises:
        CibaInvalidGrant: The refresh token is no longer valid (expired, revoked, user removed).
        CibaError: Other errors.
    """
    resp = await _post_form("/oidc/token", {"grant_type": "refresh_token", "refresh_token": refresh_token})
    if resp.status_code == 200:
        return _token_response(resp)
    error, description = _error_of(resp)
    if error in ("invalid_grant", "access_denied", "expired_token"):
        raise CibaInvalidGrant(f"The authorization is no longer valid: {error} {description}".strip())
    raise CibaError(f"Rancher token endpoint returned HTTP {resp.status_code}: {error} {description}".strip())


async def decide(user_token: str, request_id: str, approve: bool) -> None:
    """
    Relay the decision of a user on CIBA request *request_id* to Rancher, authenticated with
    that user's own login token (*user_token*, the ``R_SESS`` value). Rancher only accepts the
    decision of the user the request was made for.

    Raises:
        CibaNotFound: Not the user's request, already decided, or expired.
        CibaError: Other errors (e.g. the token is not a login token).
    """
    if not user_token:
        raise CibaError("Missing Rancher session token")
    url = f"{_rancher_url()}/oidc/ciba/requests/{request_id}"
    try:
        async with httpx.AsyncClient(timeout=10.0, verify=_get_tls_verify()) as http_client:
            resp = await http_client.post(
                url,
                json={"decision": "approve" if approve else "deny"},
                headers={"Authorization": f"Bearer {user_token}", "Accept": "application/json"},
            )
    except httpx.HTTPError as e:
        raise CibaError(f"Request to Rancher /oidc/ciba/requests failed: {e}") from e
    if resp.status_code in (200, 204):
        return
    if resp.status_code == 404:
        raise CibaNotFound("The approval request doesn't belong to you, was already decided or expired")
    if resp.status_code in (401, 403):
        raise CibaError(
            "Rancher rejected your token for approvals: a login session token is required "
            f"(HTTP {resp.status_code})"
        )
    raise CibaError(f"Rancher returned HTTP {resp.status_code} for the decision")
