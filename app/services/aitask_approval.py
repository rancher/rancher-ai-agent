"""
CIBA approval of the write steps of AITasks.

When a run of a task with ``spec.ciba`` reaches a tool that needs human validation, the run
pauses as for any task, and the agent also asks the approver, with CIBA, to approve that step
(``request_step_approval``). The binding message names the action, and the AITask
``status.approval.requestID`` is the request the approver decides on:

* in the follow-up chat: the user's yes/no is relayed to Rancher with their own login token
  (``answer_from_chat``). Rancher only accepts the decision of the approver.
* with ``POST /v1/api/aitasks/{name}/approval`` (same relay), or directly in Rancher
  (``POST /oidc/ciba/requests/{id}``).

One background poller per request collects the outcome:

* approved: the run resumes with the agent token of the approval. A later write step asks again.
* denied: the run resumes with "no" (the step is skipped, the report is still written).
* expired: the task fails.

When the decision comes from the chat, the poller hands the outcome over to the chat, which
resumes the run and streams it. ``claim_validation`` makes sure a run is resumed only once.

The ``auth_req_id`` (which, with the client credentials, collects the token) is only kept in
memory. Like the paused run itself (in-memory checkpointer), it is lost on restart, and the task
is then failed (``LOST_RUN_ERROR``).
"""

import asyncio
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..constants import VALIDATION_VIA_CIBA
from . import ciba
from .aitask_runner import (
    StreamFn,
    build_validation_answer,
    claim_validation,
    continue_task,
    fail_record,
    load_record,
    patch_task_status,
    save_record,
    status_patch,
)

_CONFIRMATION_TAG = "confirmation-response"


@dataclass
class _StepApproval:
    validation_id: str
    auth_req_id: str
    expires_at: float
    interval: int
    approver: str
    namespace: str
    name: str
    uid: str
    spec: dict
    store: object
    llm: object
    loop: asyncio.AbstractEventLoop
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    ready: threading.Event = field(default_factory=threading.Event)
    # Set when the chat takes over resuming the run.
    handoff: bool = False
    # (response "yes"/"no" or None, agent token or None, error or None)
    result: tuple[str | None, str | None, str | None] | None = None
    task: asyncio.Task | None = None


_approvals: dict[str, _StepApproval] = {}
_approvals_lock = threading.Lock()


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def step_binding_message(task_name: str, interrupt_message: str) -> str:
    """
    The binding message shown to the approver for a step: the action and its target, from the
    confirmation payload built by the human validation middleware.
    """
    payload = (interrupt_message or "").strip()
    prefix, suffix = f"<{_CONFIRMATION_TAG}>", f"</{_CONFIRMATION_TAG}>"
    if payload.startswith(prefix) and payload.endswith(suffix):
        payload = payload[len(prefix):-len(suffix)]
    action = "run a write action"
    try:
        data = json.loads(payload)
        if isinstance(data, list) and data:
            data = data[0]
        if isinstance(data, dict):
            if data.get("type") == "external":
                action = str(data.get("name") or "tool")
                args = data.get("args") or {}
                target = "/".join(str(args[k]) for k in ("namespace", "name") if args.get(k))
                kind = args.get("kind") or args.get("resourceKind") or ""
                action = " ".join(p for p in (action, str(kind), target) if p)
            else:
                resource = data.get("resource") or {}
                target = "/".join(str(resource[k]) for k in ("namespace", "name") if resource.get(k))
                action = " ".join(p for p in (str(data.get("type") or "change"), str(resource.get("kind") or ""), target) if p)
    except (json.JSONDecodeError, TypeError, AttributeError):
        pass
    return ciba.binding_message(f"{action} (AITask {task_name})")


async def request_step_approval(store, llm, namespace: str, name: str, uid: str, spec: dict, record: dict) -> dict:
    """
    Ask the approver of CIBA task *name* to approve the step its run is waiting on, and start
    polling for the decision. Returns the record, with ``pendingValidation.ciba`` (request ID,
    expiry and approver), or failed if the request can't be made.
    """
    pending = record.get("pendingValidation") or {}
    ciba_spec = spec.get("ciba") or {}
    approver = ciba_spec.get("approver", "")
    try:
        request = await ciba.start_request(
            approver, list(ciba_spec.get("scopes") or []), step_binding_message(name, pending.get("message", "")),
        )
    except ciba.CibaError as e:
        logging.error(f"AITask {namespace}/{name}: unable to ask {approver} for approval: {e}")
        return fail_record(record, f"Unable to ask {approver} to approve the step: {e}")

    expires_at = time.time() + request.expires_in
    pending["ciba"] = {"requestId": request.request_id, "expiresAt": _iso(expires_at), "approver": approver}
    record["pendingValidation"] = pending

    approval = _StepApproval(
        validation_id=pending["id"], auth_req_id=request.auth_req_id, expires_at=expires_at,
        interval=request.interval, approver=approver, namespace=namespace, name=name, uid=uid,
        spec=dict(spec), store=store, llm=llm, loop=asyncio.get_running_loop(),
    )
    with _approvals_lock:
        _approvals[approval.validation_id] = approval
    approval.task = asyncio.create_task(_poll(approval), name=f"aitask-approval-{name}")
    logging.info(f"AITask {namespace}/{name}: CIBA request {request.request_id} sent to {approver}")
    return record


async def _poll(approval: _StepApproval) -> None:
    try:
        token = await ciba.wait_for_token(approval.auth_req_id, approval.interval, approval.expires_at, approval.wake)
        outcome = ("yes", token.access_token, None)
    except ciba.CibaDenied:
        outcome = ("no", None, None)
    except ciba.CibaExpired:
        outcome = (None, None, f"The approval request expired before {approval.approver} decided")
    except ciba.CibaError as e:
        outcome = (None, None, f"The approval request failed: {e}")
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logging.exception(f"Polling the approval of AITask {approval.name} failed")
        outcome = (None, None, f"The approval request failed: {e}")

    with approval.lock:
        approval.result = outcome
        handed_over = approval.handoff
    approval.ready.set()
    if handed_over:
        return
    _forget(approval.validation_id)
    try:
        await _resolve(approval, outcome, approval.store, approval.llm)
    except Exception:
        logging.exception(f"Resuming AITask {approval.name} after its approval failed")


def _forget(validation_id: str) -> None:
    with _approvals_lock:
        _approvals.pop(validation_id, None)


async def _resolve(approval: _StepApproval, outcome, store, llm, stream: StreamFn | None = None) -> dict | None:
    """Resume (or fail) the run waiting on *approval* with *outcome*. None if it was resumed elsewhere."""
    if not claim_validation(approval.validation_id):
        return None
    record = await load_record(store, approval.uid)
    if not record or (record.get("pendingValidation") or {}).get("id") != approval.validation_id:
        logging.info(f"AITask {approval.name}: validation {approval.validation_id} no longer pending")
        return None

    response, token, error = outcome
    if error:
        record = fail_record(record, error)
        await save_record(store, approval.uid, record)
        try:
            await patch_task_status(approval.namespace, approval.name, status_patch(record))
        except Exception:
            logging.exception(f"Failed to patch the status of AITask {approval.namespace}/{approval.name}")
        return record

    answer = build_validation_answer(approval.validation_id, response, approval.approver, via=VALIDATION_VIA_CIBA)
    logging.info(f"AITask {approval.namespace}/{approval.name}: step {'approved' if response == 'yes' else 'denied'} by {approval.approver}")
    return await continue_task(
        store, llm, approval.namespace, approval.name, approval.uid, approval.spec, record, answer, stream, token=token,
    )


def _wake(approval: _StepApproval) -> None:
    approval.loop.call_soon_threadsafe(approval.wake.set)


class ApprovalNotPending(Exception):
    """The step is no longer waiting for this approval (resumed elsewhere, or lost on restart)."""
    pass


async def decide(user_token: str, pending: dict, approve: bool) -> None:
    """
    Relay the decision of the user holding *user_token* on the CIBA request of *pending* (a
    record's ``pendingValidation``) to Rancher, and make its poller check right away.

    Raises:
        ciba.CibaNotFound: The user is not the approver, or the request is no longer pending.
        ciba.CibaError: Other errors.
    """
    request_id = (pending.get("ciba") or {}).get("requestId")
    if not request_id:
        raise ciba.CibaError("This validation is not approved with CIBA")
    await ciba.decide(user_token, request_id, approve)
    with _approvals_lock:
        approval = _approvals.get(pending.get("id", ""))
    if approval:
        _wake(approval)


async def answer_from_chat(user_token: str, pending: dict, approve: bool, store, llm, stream: StreamFn) -> dict:
    """
    Relay the chat user's decision to Rancher, then resume the run in the chat (streamed with
    *stream*, using the chat's *store* and *llm*) once the poller has the outcome.

    Returns the updated record.

    Raises:
        ciba.CibaNotFound / ciba.CibaError: From the relay (see ``decide``).
        ApprovalNotPending: The run was resumed by someone else, or can't be resumed.
    """
    with _approvals_lock:
        approval = _approvals.get(pending.get("id", ""))
    if approval is None:
        raise ApprovalNotPending("The task is no longer waiting for this approval")
    with approval.lock:
        if approval.result is not None:
            raise ApprovalNotPending("The approval was already decided, the task resumed in the background")
        approval.handoff = True

    try:
        await decide(user_token, pending, approve)
    except ciba.CibaError:
        # Not decided: give the outcome back to the poller.
        with approval.lock:
            approval.handoff = False
            outcome = approval.result
        if outcome is not None:
            # The poller finished meanwhile (e.g. the approver decided in Rancher): resume in the background.
            _forget(approval.validation_id)
            asyncio.create_task(_resolve(approval, outcome, store, llm))
        raise

    timeout = max(approval.expires_at - time.time(), 0) + 2 * ciba.MAX_INTERVAL
    if not await asyncio.to_thread(approval.ready.wait, timeout):
        raise ApprovalNotPending("Rancher didn't confirm the decision in time")
    _forget(approval.validation_id)
    record = await _resolve(approval, approval.result, store, llm, stream)
    if record is None:
        raise ApprovalNotPending("The task was resumed by someone else")
    return record


def cancel_all() -> None:
    """Stop the pollers (shutdown)."""
    with _approvals_lock:
        approvals = list(_approvals.values())
        _approvals.clear()
    for approval in approvals:
        if approval.task and not approval.task.done():
            approval.loop.call_soon_threadsafe(approval.task.cancel)
