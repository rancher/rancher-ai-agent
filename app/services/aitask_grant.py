"""
CIBA grants of AITaskDefinitions.

A definition with ``spec.ciba`` runs as its approver: the approver authorizes the definition
once, with CIBA, and every run gets a short-lived agent token minted from the refresh token of
that approval. Write steps are not approved by CIBA: runs only propose them, and a user applies
them later from the follow-up chat.

The grant is kept in a Secret owned by the definition (``aitask-grant-<definition>``, labelled
``ai.cattle.io/task-grant=true``). Only the agent reads it. It holds:

* ``state``: Pending, Authorized, Denied, Expired or Failed
* ``approver`` and ``scopes``: what was asked for. A change of ``spec.ciba`` voids the grant.
* while Pending: ``auth_req_id`` (secret), ``request_id``, ``expires_at`` and ``interval``
* once Authorized: ``refresh_token``, the last ``access_token`` and ``access_expires_at``

``status.authorization`` of the definition mirrors it without the secrets, so the approver can
find the request ID to approve.

Requests that are denied or expire are not asked again: set the
``ai.cattle.io/authorize-requested-at`` annotation (or call
``POST /v1/api/aitaskdefinitions/{name}/authorize``) to start over.

Rancher's CIBA POC doesn't return refresh tokens yet. Without one, runs use the token of the
approval until it expires, and the grant then becomes Expired.
"""

import asyncio
import base64
import logging
import time
from datetime import datetime, timezone

from kubernetes import client
from kubernetes.client.rest import ApiException

from ..constants import LABEL_TASK_DEFINITION, LABEL_TASK_GRANT
from . import ciba
from .agent.loader import _load_k8s_config

GROUP = "ai.cattle.io"
VERSION = "v1alpha1"

STATE_PENDING = "Pending"
STATE_AUTHORIZED = "Authorized"
STATE_DENIED = "Denied"
STATE_EXPIRED = "Expired"
STATE_FAILED = "Failed"

# Seconds between checks of a grant that is not pending (spec changes, re-authorization).
IDLE_SECONDS = 15.0
# An access token with less than this left is refreshed before a run.
REFRESH_MARGIN_SECONDS = 300
# Without a refresh token, an access token with less than this left is no longer used.
MIN_TOKEN_SECONDS = 30


class GrantError(Exception):
    """A run can't get a token from the grant. The message is shown in the task error."""
    pass


def grant_secret_name(definition: str) -> str:
    return f"aitask-grant-{definition}"


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _now_iso() -> str:
    return _iso(time.time())


def normalized_scopes(scopes) -> str:
    return " ".join(sorted({s for s in (scopes or []) if s}))


def matches(grant: dict, ciba_spec: dict) -> bool:
    """Whether *grant* was asked for the approver and scopes of *ciba_spec*."""
    return (
        grant.get("approver") == (ciba_spec or {}).get("approver")
        and grant.get("scopes") == normalized_scopes((ciba_spec or {}).get("scopes"))
    )


# --- Secret ---------------------------------------------------------------------

def _core() -> client.CoreV1Api:
    _load_k8s_config()
    return client.CoreV1Api()


async def read_grant(namespace: str, definition: str) -> dict | None:
    """The grant of *definition* (decoded Secret data, plus ``_resourceVersion``), or None."""
    def _read():
        try:
            return _core().read_namespaced_secret(grant_secret_name(definition), namespace)
        except ApiException as e:
            if e.status == 404:
                return None
            raise

    secret = await asyncio.to_thread(_read)
    if secret is None:
        return None
    labels = (secret.metadata.labels if secret.metadata else None) or {}
    if labels.get(LABEL_TASK_GRANT) != "true":
        logging.warning(f"Secret {namespace}/{grant_secret_name(definition)} is not a task grant, ignored")
        return None
    grant = {k: base64.b64decode(v).decode() for k, v in (secret.data or {}).items()}
    grant["_resourceVersion"] = secret.metadata.resource_version
    owners = secret.metadata.owner_references or []
    if owners:
        grant["_ownerUid"] = owners[0].uid
    return grant


def _secret_body(namespace: str, definition: str, definition_uid: str | None, grant: dict) -> client.V1Secret:
    owner = []
    definition_uid = definition_uid or grant.get("_ownerUid")
    if definition_uid:
        owner = [client.V1OwnerReference(
            api_version=f"{GROUP}/{VERSION}", kind="AITaskDefinition", name=definition,
            uid=definition_uid, controller=True, block_owner_deletion=False,
        )]
    return client.V1Secret(
        metadata=client.V1ObjectMeta(
            name=grant_secret_name(definition),
            namespace=namespace,
            labels={LABEL_TASK_GRANT: "true", LABEL_TASK_DEFINITION: definition},
            owner_references=owner or None,
            resource_version=grant.get("_resourceVersion"),
        ),
        type="Opaque",
        string_data={k: str(v) for k, v in grant.items() if not k.startswith("_") and v not in (None, "")},
    )


async def write_grant(namespace: str, definition: str, definition_uid: str | None, grant: dict) -> dict:
    """
    Create or replace the grant Secret of *definition*. A grant read with ``read_grant`` is
    replaced only if unchanged since (``_resourceVersion``), otherwise ``ApiException(409)``.
    Returns the grant with its new ``_resourceVersion``.
    """
    def _write():
        api = _core()
        body = _secret_body(namespace, definition, definition_uid, grant)
        if grant.get("_resourceVersion"):
            return api.replace_namespaced_secret(grant_secret_name(definition), namespace, body)
        try:
            return api.create_namespaced_secret(namespace, body)
        except ApiException as e:
            if e.status != 409:
                raise
            current = api.read_namespaced_secret(grant_secret_name(definition), namespace)
            body.metadata.resource_version = current.metadata.resource_version
            return api.replace_namespaced_secret(grant_secret_name(definition), namespace, body)

    secret = await asyncio.to_thread(_write)
    written = {k: v for k, v in grant.items() if v not in (None, "")}
    written["_resourceVersion"] = secret.metadata.resource_version if secret and secret.metadata else None
    if definition_uid or grant.get("_ownerUid"):
        written["_ownerUid"] = definition_uid or grant.get("_ownerUid")
    return written


async def delete_grant(namespace: str, definition: str) -> None:
    def _delete():
        try:
            _core().delete_namespaced_secret(grant_secret_name(definition), namespace)
        except ApiException as e:
            if e.status != 404:
                raise
    await asyncio.to_thread(_delete)


def authorization_status(grant: dict | None) -> dict:
    """``status.authorization`` for *grant* (no secrets). Absent keys are None, so a merge patch clears them."""
    grant = grant or {}
    pending = grant.get("state") == STATE_PENDING
    expires_at = grant.get("expires_at")
    return {
        "state": grant.get("state") or None,
        "approver": grant.get("approver") or None,
        "scopes": grant.get("scopes", "").split() or None,
        "requestID": grant.get("request_id") if pending else None,
        "expiresAt": _iso(float(expires_at)) if pending and expires_at else None,
        "authorizedAt": grant.get("authorized_at") or None,
        "message": grant.get("message") or None,
    }


async def patch_authorization_status(namespace: str, definition: str, authorization: dict) -> None:
    def _patch():
        _load_k8s_config()
        client.CustomObjectsApi().patch_namespaced_custom_object_status(
            group=GROUP, version=VERSION, namespace=namespace, plural="aitaskdefinitions",
            name=definition, body={"status": {"authorization": authorization}},
        )
    await asyncio.to_thread(_patch)


# --- approver -------------------------------------------------------------------

async def approver_exists(user_id: str) -> bool | None:
    """
    Whether Rancher user *user_id* exists. Rancher doesn't tell (an approval request for an
    unknown user just expires), so the agent checks it. None if it can't be checked.
    """
    def _get():
        _load_k8s_config()
        return client.CustomObjectsApi().get_cluster_custom_object(
            group="management.cattle.io", version="v3", plural="users", name=user_id,
        )
    try:
        await asyncio.to_thread(_get)
        return True
    except ApiException as e:
        if e.status == 404:
            return False
        logging.debug(f"Unable to check Rancher user {user_id} (HTTP {e.status})")
        return None
    except Exception as e:
        logging.debug(f"Unable to check Rancher user {user_id}: {e}")
        return None


# --- authorization flow -------------------------------------------------------------

def _new_grant(ciba_spec: dict) -> dict:
    return {"approver": ciba_spec.get("approver", ""), "scopes": normalized_scopes(ciba_spec.get("scopes"))}


async def start_authorization(namespace: str, definition: str, definition_uid: str | None, ciba_spec: dict) -> dict:
    """
    Ask the approver of *ciba_spec* to authorize *definition*, replacing any previous grant.
    Returns the new grant (Pending, or Failed if the request could not be made).
    """
    grant = _new_grant(ciba_spec)
    previous = await read_grant(namespace, definition)
    if previous:
        grant["_resourceVersion"] = previous.get("_resourceVersion")
        grant["_ownerUid"] = previous.get("_ownerUid")

    exists = await approver_exists(grant["approver"])
    if exists is False:
        grant.update(state=STATE_FAILED, message=f"Rancher user {grant['approver']} doesn't exist")
        return await write_grant(namespace, definition, definition_uid, grant)

    try:
        request = await ciba.start_request(
            grant["approver"], grant["scopes"].split(), f"AITask {definition}: authorize task runs",
        )
    except ciba.CibaNotConfigured:
        raise
    except ciba.CibaError as e:
        grant.update(state=STATE_FAILED, message=str(e))
        return await write_grant(namespace, definition, definition_uid, grant)

    grant.update(
        state=STATE_PENDING,
        auth_req_id=request.auth_req_id,
        request_id=request.request_id,
        expires_at=str(int(time.time() + request.expires_in)),
        interval=str(request.interval),
        message=f"Waiting for {grant['approver']} to approve request {request.request_id}",
    )
    logging.info(f"AITaskDefinition {namespace}/{definition}: CIBA request {request.request_id} sent to {grant['approver']}")
    return await write_grant(namespace, definition, definition_uid, grant)


def _authorized(grant: dict, token: ciba.TokenResponse) -> dict:
    authorized = {k: v for k, v in grant.items() if k in ("approver", "scopes", "_resourceVersion", "_ownerUid")}
    authorized.update(
        state=STATE_AUTHORIZED,
        authorized_at=_now_iso(),
        access_token=token.access_token,
        access_expires_at=str(int(time.time() + token.expires_in)),
        refresh_token=token.refresh_token,
    )
    if not token.refresh_token:
        authorized["message"] = (
            "Rancher returned no refresh token: runs work until "
            f"{_iso(time.time() + token.expires_in)}, then the task must be authorized again"
        )
    return authorized


async def poll_authorization(namespace: str, definition: str, definition_uid: str | None, grant: dict) -> dict:
    """Poll the pending request of *grant* once and return the updated grant."""
    auth_req_id = grant.get("auth_req_id", "")
    interval = int(grant.get("interval") or ciba.DEFAULT_INTERVAL)
    expires_at = float(grant.get("expires_at") or 0)
    updated = dict(grant)
    try:
        result = await ciba.poll(auth_req_id, interval)
    except ciba.CibaDenied:
        updated = {**_strip_pending(grant), "state": STATE_DENIED, "message": f"{grant.get('approver')} denied the authorization"}
    except (ciba.CibaExpired, ciba.CibaInvalidGrant) as e:
        updated = {**_strip_pending(grant), "state": STATE_EXPIRED, "message": str(e)}
    except ciba.CibaNotConfigured:
        raise
    except ciba.CibaError as e:
        logging.warning(f"AITaskDefinition {namespace}/{definition}: polling the CIBA request failed: {e}")
        if time.time() > expires_at + interval:
            updated = {**_strip_pending(grant), "state": STATE_EXPIRED, "message": f"The authorization request expired ({e})"}
        else:
            return grant
    else:
        if isinstance(result, ciba.TokenResponse):
            updated = _authorized(grant, result)
            logging.info(f"AITaskDefinition {namespace}/{definition}: authorized by {grant.get('approver')}")
        elif isinstance(result, ciba.SlowDown):
            updated["interval"] = str(result.interval)
        elif time.time() > expires_at + interval:
            updated = {**_strip_pending(grant), "state": STATE_EXPIRED, "message": "The authorization request expired before the approver decided"}
        else:
            return grant
    return await write_grant(namespace, definition, definition_uid, updated)


def _strip_pending(grant: dict) -> dict:
    return {k: v for k, v in grant.items() if k not in ("auth_req_id", "request_id", "expires_at", "interval", "message")}


async def reconcile(namespace: str, definition: str, definition_uid: str | None, ciba_spec: dict) -> tuple[float, dict | None]:
    """
    Move the grant of *definition* forward. Called by the definition daemon.

    Returns the seconds to sleep and the grant (None if there is nothing to show).
    """
    grant = await read_grant(namespace, definition)
    if grant and not matches(grant, ciba_spec):
        logging.info(f"AITaskDefinition {namespace}/{definition}: spec.ciba changed, the previous authorization is void")
        grant = None
    if grant is None:
        grant = await start_authorization(namespace, definition, definition_uid, ciba_spec)
    if grant.get("state") == STATE_PENDING:
        grant = await poll_authorization(namespace, definition, definition_uid, grant)
        if grant.get("state") == STATE_PENDING:
            return float(grant.get("interval") or ciba.DEFAULT_INTERVAL), grant
    return IDLE_SECONDS, grant


async def authorization_state(namespace: str, definition: str, ciba_spec: dict) -> tuple[bool, str]:
    """Whether *definition* is authorized for *ciba_spec*, and a message if it isn't."""
    try:
        grant = await read_grant(namespace, definition)
    except Exception as e:
        return False, f"Unable to read the authorization: {e}"
    if not grant or not matches(grant, ciba_spec):
        return False, "The task is not authorized yet"
    if grant.get("state") != STATE_AUTHORIZED:
        return False, f"The task is not authorized ({grant.get('state')}): {grant.get('message') or ''}".strip()
    return True, ""


async def run_token(namespace: str, definition: str, ciba_spec: dict) -> str:
    """
    An agent token for a run of *definition*: the stored one if it is still valid long enough,
    otherwise a new one minted from the refresh token (a rotated refresh token is stored).

    Raises:
        GrantError: If the definition is not authorized, or the authorization expired.
    """
    for _ in range(3):
        grant = await read_grant(namespace, definition)
        if not grant or not matches(grant, ciba_spec):
            raise GrantError(f"AITaskDefinition {definition} is not authorized by {ciba_spec.get('approver')} yet")
        if grant.get("state") != STATE_AUTHORIZED:
            raise GrantError(
                f"AITaskDefinition {definition} is not authorized ({grant.get('state')}). "
                "Authorize it again (ai.cattle.io/authorize-requested-at)"
            )

        left = float(grant.get("access_expires_at") or 0) - time.time()
        refresh_token = grant.get("refresh_token")
        if grant.get("access_token") and (left > REFRESH_MARGIN_SECONDS or (not refresh_token and left > MIN_TOKEN_SECONDS)):
            return grant["access_token"]
        if not refresh_token:
            await _expire(namespace, definition, grant, "The authorization expired and Rancher returned no refresh token")
            raise GrantError(f"The authorization of AITaskDefinition {definition} expired. Authorize it again")

        try:
            token = await ciba.refresh(refresh_token)
        except ciba.CibaInvalidGrant as e:
            await _expire(namespace, definition, grant, str(e))
            raise GrantError(f"The authorization of AITaskDefinition {definition} is no longer valid. Authorize it again")
        except ciba.CibaError as e:
            raise GrantError(f"Unable to get a token for AITaskDefinition {definition}: {e}")

        grant.update(
            access_token=token.access_token,
            access_expires_at=str(int(time.time() + token.expires_in)),
            refresh_token=token.refresh_token or refresh_token,
        )
        try:
            await write_grant(namespace, definition, None, grant)
        except ApiException as e:
            if e.status == 409:
                # Refreshed at the same time by another run: use the token it stored.
                continue
            logging.warning(f"Unable to store the refreshed token of {definition}: {e}")
        return token.access_token
    raise GrantError(f"Unable to get a token for AITaskDefinition {definition}: the grant keeps changing")


async def _expire(namespace: str, definition: str, grant: dict, message: str) -> None:
    expired = {k: v for k, v in grant.items() if k in ("approver", "scopes", "authorized_at", "_resourceVersion", "_ownerUid")}
    expired.update(state=STATE_EXPIRED, message=message)
    try:
        expired = await write_grant(namespace, definition, None, expired)
        await patch_authorization_status(namespace, definition, authorization_status(expired))
    except Exception as e:
        logging.warning(f"Unable to mark the authorization of {definition} as expired: {e}")
