import logging
from datetime import datetime, timezone

from typing import Literal

from fastapi import APIRouter, HTTPException, Path, Query, Request, status
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from ..constants import (
    AITASK_STORE_NAMESPACE,
    ANNOTATION_AUTHORIZE_REQUESTED_AT,
    ANNOTATION_RUN_REQUESTED_AT,
    LABEL_TASK_DEFINITION,
    LABEL_TRIGGER,
    LABEL_VALUE_PATTERN,
)
from ..controllers.ai_task_definition import _api as _k8s_api
from ..controllers.ai_task_definition import has_active_task, manual_task_name, not_authorized_reason
from ..services import aitask_approval, ciba
from ..services.aitask_chat import aitask_chat_id, session_token
from ..services.auth import get_user_id_from_token
from ..services.rbac import (
    AITASK_DEFINITION_STEVE_TYPE,
    AITASK_STEVE_TYPE,
    AccessDenied,
    NotFound,
    RBACError,
    accessible_resource,
    accessible_resources,
    patch_resource,
)

router = APIRouter(prefix="/v1/api", tags=["aitasks"])

NAMESPACE = "cattle-ai-agent-system"

# AITaskDefinition names are used as label values, so validating them as such also
# keeps the label selector built from ``definition`` a single equality term.
_LABEL_VALUE_PATTERN = LABEL_VALUE_PATTERN


def _summary(task: dict) -> dict:
    """Summary of an AITask CR, as returned by the list endpoint."""
    metadata = task.get("metadata", {})
    spec = task.get("spec", {})
    task_status = task.get("status") or {}
    return {
        "name": metadata.get("name"),
        "taskDefinitionRef": spec.get("taskDefinitionRef"),
        "trigger": (metadata.get("labels") or {}).get(LABEL_TRIGGER),
        "phase": task_status.get("phase") or "Pending",
        "pendingValidation": bool(task_status.get("pendingValidation")),
        "startTime": task_status.get("startTime"),
        "completionTime": task_status.get("completionTime"),
        "createdAt": metadata.get("creationTimestamp"),
    }


def _definition_summary(definition: dict) -> dict:
    """Summary of an AITaskDefinition CR, as returned by the list endpoint."""
    metadata = definition.get("metadata", {})
    spec = definition.get("spec", {})
    definition_status = definition.get("status") or {}
    return {
        "name": metadata.get("name"),
        "displayName": spec.get("displayName"),
        "prompt": spec.get("prompt"),
        "agents": spec.get("agents") or [],
        "schedule": spec.get("schedule") or "",
        "timeZone": spec.get("timeZone") or "UTC",
        "suspend": bool(spec.get("suspend")),
        "lastScheduleTime": definition_status.get("lastScheduleTime"),
        "nextRunTime": definition_status.get("nextRunTime"),
        "conditions": definition_status.get("conditions") or [],
        "ciba": spec.get("ciba"),
        "authorization": definition_status.get("authorization"),
        "createdAt": metadata.get("creationTimestamp"),
    }


class Decision(BaseModel):
    """A decision on a CIBA approval request."""
    decision: Literal["approve", "deny"]


def _now_annotation_value() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _ciba_http_error(e: ciba.CibaError, approver: str | None) -> HTTPException:
    if isinstance(e, ciba.CibaNotFound):
        return HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Only {approver or 'the approver'} can decide, and only while the request is pending",
        )
    if isinstance(e, ciba.CibaNotConfigured):
        return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e))
    logging.error(f"CIBA decision failed: {e}")
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e))


def _session_token(request: Request) -> str:
    """
    Rancher session token of the caller. AITasks are read through Rancher as this
    user, so Rancher authenticates the token and enforces the user's (and their
    groups') permissions on ``aitasks.ai.cattle.io``.
    """
    token = session_token(request.cookies)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")
    return token


def _rbac_http_error(e: RBACError, what: str) -> HTTPException:
    if isinstance(e, AccessDenied):
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden")
    if isinstance(e, NotFound):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"{what} not found")
    logging.error(f"Error resolving {what}: {e}")
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Unable to verify permissions with Rancher")


@router.get("/aitaskdefinitions")
async def get_ai_task_definitions(request: Request) -> JSONResponse:
    """
    List the AITaskDefinitions the user may access, sorted by display name.
    """
    token = _session_token(request)

    try:
        definitions = await accessible_resources(token, AITASK_DEFINITION_STEVE_TYPE, NAMESPACE)
    except RBACError as e:
        raise _rbac_http_error(e, "AITaskDefinitions")

    try:
        items = [_definition_summary(d) for d in definitions]
        items.sort(key=lambda d: ((d.get("displayName") or d.get("name") or "").lower(), d.get("name") or ""))
        return JSONResponse(status_code=status.HTTP_200_OK, content=items)
    except Exception as e:
        logging.error(f"Error listing AITaskDefinitions: {e}", exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )


@router.post("/aitaskdefinitions/{name}/run", status_code=status.HTTP_202_ACCEPTED)
async def run_ai_task_definition(
    request: Request,
    name: str = Path(..., max_length=63, pattern=_LABEL_VALUE_PATTERN),
) -> JSONResponse:
    """
    Run an AITaskDefinition now.

    Sets the run-requested-at annotation on the definition as the calling user, so
    Rancher checks that the user may ``patch`` it. The scheduler controller then
    creates the AITask, whose name is returned. Returns 409 if an AITask of the
    definition is still active.
    """
    token = _session_token(request)

    try:
        definition = await accessible_resource(token, AITASK_DEFINITION_STEVE_TYPE, NAMESPACE, name)
    except RBACError as e:
        raise _rbac_http_error(e, "AITaskDefinition")

    try:
        active = await has_active_task(_k8s_api(), NAMESPACE, name)
    except Exception as e:
        logging.error(f"Error checking active AITasks of {name}: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error")
    if active:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="An AITask of this definition is still active")
    reason = await not_authorized_reason(NAMESPACE, name, definition.get("spec") or {})
    if reason:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=reason)

    requested_at = _now_annotation_value()
    patch = {"metadata": {"annotations": {ANNOTATION_RUN_REQUESTED_AT: requested_at}}}
    try:
        await patch_resource(token, AITASK_DEFINITION_STEVE_TYPE, NAMESPACE, name, patch)
    except RBACError as e:
        raise _rbac_http_error(e, "AITaskDefinition")

    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content={"name": manual_task_name(name, requested_at), "requestedAt": requested_at},
    )


@router.post("/aitaskdefinitions/{name}/authorize", status_code=status.HTTP_202_ACCEPTED)
async def authorize_ai_task_definition(
    request: Request,
    name: str = Path(..., max_length=63, pattern=_LABEL_VALUE_PATTERN),
) -> JSONResponse:
    """
    Ask the approver of a CIBA AITaskDefinition (``spec.ciba``) to authorize it again, e.g.
    after a denied or expired request. The current grant is dropped.

    Sets the authorize-requested-at annotation as the calling user, so Rancher checks that the
    user may ``patch`` the definition. The new request ID is then in ``status.authorization``.
    """
    token = _session_token(request)
    try:
        definition = await accessible_resource(token, AITASK_DEFINITION_STEVE_TYPE, NAMESPACE, name)
    except RBACError as e:
        raise _rbac_http_error(e, "AITaskDefinition")
    if not (definition.get("spec") or {}).get("ciba"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="This AITaskDefinition doesn't use CIBA")

    requested_at = _now_annotation_value()
    patch = {"metadata": {"annotations": {ANNOTATION_AUTHORIZE_REQUESTED_AT: requested_at}}}
    try:
        await patch_resource(token, AITASK_DEFINITION_STEVE_TYPE, NAMESPACE, name, patch)
    except RBACError as e:
        raise _rbac_http_error(e, "AITaskDefinition")
    return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content={"requestedAt": requested_at})


@router.post("/aitaskdefinitions/{name}/authorization", status_code=status.HTTP_204_NO_CONTENT)
async def decide_ai_task_definition_authorization(
    request: Request,
    body: Decision,
    name: str = Path(..., max_length=63, pattern=_LABEL_VALUE_PATTERN),
):
    """
    Approve or deny the pending CIBA authorization of an AITaskDefinition.

    The decision is relayed to Rancher with the caller's own login token
    (``POST /oidc/ciba/requests/{id}``): Rancher only accepts it from the approver.
    """
    token = _session_token(request)
    try:
        definition = await accessible_resource(token, AITASK_DEFINITION_STEVE_TYPE, NAMESPACE, name)
    except RBACError as e:
        raise _rbac_http_error(e, "AITaskDefinition")
    authorization = (definition.get("status") or {}).get("authorization") or {}
    approver = ((definition.get("spec") or {}).get("ciba") or {}).get("approver")
    if authorization.get("state") != "Pending" or not authorization.get("requestID"):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="No authorization request is pending")
    try:
        await ciba.decide(token, authorization["requestID"], body.decision == "approve")
    except ciba.CibaError as e:
        raise _ciba_http_error(e, approver)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/aitasks/{name}/approval", status_code=status.HTTP_204_NO_CONTENT)
async def decide_ai_task_approval(
    request: Request,
    body: Decision,
    name: str = Path(..., max_length=63, pattern=_LABEL_VALUE_PATTERN),
):
    """
    Approve or deny the step a CIBA AITask waits on (``status.approval``).

    The decision is relayed to Rancher with the caller's own login token: Rancher only accepts
    it from the approver. The run then resumes in the background (use the follow-up chat to
    see it streamed).
    """
    token = _session_token(request)
    try:
        task = await accessible_resource(token, AITASK_STEVE_TYPE, NAMESPACE, name)
    except RBACError as e:
        raise _rbac_http_error(e, "AITask")
    uid = task.get("metadata", {}).get("uid", "")
    item = await request.app.memory_manager.get_store().aget(AITASK_STORE_NAMESPACE, uid) if uid else None
    pending = ((item.value if item else {}) or {}).get("pendingValidation") or {}
    if not (task.get("status") or {}).get("pendingValidation") or not pending.get("ciba"):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="The task is not waiting for a CIBA approval")
    try:
        await aitask_approval.decide(token, pending, body.decision == "approve")
    except ciba.CibaError as e:
        raise _ciba_http_error(e, pending["ciba"].get("approver"))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/aitasks")
async def get_ai_tasks(
    request: Request,
    definition: str = Query(..., max_length=63, pattern=_LABEL_VALUE_PATTERN),
) -> JSONResponse:
    """
    List the AITasks of AITaskDefinition ``definition`` the user may access,
    newest first.
    """
    token = _session_token(request)
    label_selector = f"{LABEL_TASK_DEFINITION}={definition}"

    try:
        tasks = await accessible_resources(token, AITASK_STEVE_TYPE, NAMESPACE, label_selector)
    except RBACError as e:
        raise _rbac_http_error(e, "AITasks")

    try:
        items = [_summary(t) for t in tasks]
        items.sort(key=lambda t: t.get("createdAt") or "", reverse=True)
        return JSONResponse(status_code=status.HTTP_200_OK, content=items)
    except Exception as e:
        logging.error(f"Error listing AITasks: {e}", exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )


@router.get("/aitasks/{name}")
async def get_ai_task(request: Request, name: str) -> JSONResponse:
    """
    Get an AITask (if the user may access it) with the outcome stored by the
    executor (``output``/``error``, ``validationId``/``validationMessage`` while the task waits for
    human validation, and the answered ``validations``) and the id of the user's follow-up chat on it
    (``chatId``, opened with ``/v1/ws/messages?aitask=<name>``; the chat exists once
    the user has sent a first message).
    """
    token = _session_token(request)

    try:
        task = await accessible_resource(token, AITASK_STEVE_TYPE, NAMESPACE, name)
    except RBACError as e:
        raise _rbac_http_error(e, "AITask")

    try:
        spec = task.get("spec", {})
        uid = task.get("metadata", {}).get("uid", "")
        item = await request.app.memory_manager.get_store().aget(AITASK_STORE_NAMESPACE, uid) if uid else None
        stored = item.value if item else {}
        user_id = await get_user_id_from_token(request.cookies) if uid else None
        pending_validation = (
            (stored.get("pendingValidation") or {}) if (task.get("status") or {}).get("pendingValidation") else {}
        )

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                **_summary(task),
                "prompt": spec.get("prompt"),
                "agents": spec.get("agents") or [],
                "output": stored.get("output"),
                "error": stored.get("error"),
                "validationId": pending_validation.get("id"),
                "validationMessage": pending_validation.get("message"),
                "approval": pending_validation.get("ciba"),
                "ciba": spec.get("ciba"),
                "validations": stored.get("validations") or [],
                "chatId": aitask_chat_id(uid, user_id) if user_id else None,
            },
        )
    except Exception as e:
        logging.error(f"Error fetching AITask {name}: {e}", exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )
