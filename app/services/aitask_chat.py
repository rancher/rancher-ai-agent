"""
Follow-up conversations on AITask runs.

A user who can read an AITask can open a chat that continues from the task's
output (websocket ``/v1/ws/messages?aitask=<name>``). Each user gets their own
conversation per AITask run, with a deterministic thread id so reconnecting
reopens it. The follow-up runs as that user (their agents, token and RBAC),
not as the task identity.

The task output is read from the LangGraph store (written by the executor) and
added as the first two messages of the conversation (task prompt and task
output) on the user's first turn. From then on it is a normal chat thread.

Task runs never apply changes that need human validation: they propose them
(``record["proposals"]``). The seed then ends with a message that lists the proposals. To
apply one, the user sends its apply prompt in the chat: the agent calls the tool as the user,
and the user confirms the change in the chat before it runs.
"""

import hashlib
import json
import os
from dataclasses import dataclass, field
from uuid import uuid4


from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.store.base import BaseStore

from ..constants import AITASK_SEED_KWARG, AITASK_STORE_NAMESPACE
from .rbac import AITASK_STEVE_TYPE, accessible_resource

NAMESPACE = "cattle-ai-agent-system"

AITASK_CHAT_TAG = "aitask"

_FINISHED_PHASES = ("Succeeded", "Failed")

# Longest arguments of a proposal shown in the seed message.
_MAX_ARGS_CHARS = 1000


class TaskNotFinished(Exception):
    """Raised when a follow-up is requested for an AITask that has no outcome yet."""
    pass


@dataclass
class AITaskChat:
    """An AITask as seen by its follow-up chat."""
    name: str
    uid: str
    task: dict
    record: dict
    # Messages the conversation starts with.
    seed_messages: list[BaseMessage] = field(default_factory=list)


def session_token(cookies) -> str:
    """Rancher session token of the caller (``RANCHER_API_TOKEN`` env, for dev, or the ``R_SESS`` cookie)."""
    return os.environ.get("RANCHER_API_TOKEN", cookies.get("R_SESS", ""))


def aitask_chat_id(task_uid: str, user_id: str) -> str:
    """Thread id of *user_id*'s follow-up conversation on the AITask with uid *task_uid*."""
    user_hash = hashlib.sha256(user_id.encode()).hexdigest()[:16]
    return f"aitask-{task_uid}-{user_hash}"


def build_seed_messages(task: dict, record: dict) -> list[BaseMessage]:
    """
    The messages a follow-up conversation starts with: the task prompt and its
    output (or the error of a failed run), then the changes the task proposed, if any.

    They have ids so they are matched (not duplicated) when added to both
    ``messages`` and ``messages_history``.
    """
    metadata = task.get("metadata", {})
    spec = task.get("spec", {})
    task_status = task.get("status") or {}
    name = metadata.get("name", "")
    definition = spec.get("taskDefinitionRef") or name
    prompt = spec.get("prompt") or record.get("prompt") or ""

    if task_status.get("phase") == "Failed" or record.get("phase") == "Failed":
        output = f"The task failed: {record.get('error') or 'unknown error'}"
    else:
        output = record.get("output") or ""

    request_metadata = {
        "agent": "",
        "user_input": prompt,
        "context": {},
        "tags": [AITASK_CHAT_TAG],
        "labels": {"summary": f"Task {definition}: {name}", "aitask": name},
    }
    start_time = task_status.get("startTime") or record.get("startTime")
    completion_time = task_status.get("completionTime") or record.get("completionTime") or start_time

    def seed_kwargs(created_at):
        return {AITASK_SEED_KWARG: True, "created_at": created_at, "request_metadata": request_metadata}

    return [
        HumanMessage(
            id=str(uuid4()),
            content=prompt,
            additional_kwargs={
                AITASK_SEED_KWARG: True,
                "created_at": start_time,
                "request_metadata": request_metadata,
            },
        ),
        AIMessage(
            id=str(uuid4()),
            content=output,
            additional_kwargs={
                AITASK_SEED_KWARG: True,
                "created_at": completion_time,
                "request_metadata": request_metadata,
            },
        ),
        *([AIMessage(
            id=str(uuid4()),
            content=proposals_text(record["proposals"]),
            additional_kwargs=seed_kwargs(completion_time),
        )] if record.get("proposals") else []),
    ]


def proposal_summary(proposal: dict) -> str:
    """One line naming a proposal: the tool and the resource it changes."""
    preview = proposal.get("preview")
    preview = preview if isinstance(preview, dict) else {}
    resource = preview.get("resource") if isinstance(preview.get("resource"), dict) else {}
    args = proposal.get("args") or {}
    kind = resource.get("kind") or args.get("kind") or args.get("resourceKind") or ""
    target = "/".join(
        str(v) for v in (
            resource.get("namespace") or args.get("namespace") or args.get("resourceNamespace"),
            resource.get("name") or args.get("name") or args.get("resourceName"),
        ) if v
    )
    action = preview.get("type") if preview.get("type") not in (None, "external") else ""
    return " ".join(p for p in (str(proposal.get("tool") or "tool"), str(action), str(kind), target) if p)


def proposals_text(proposals: list[dict]) -> str:
    """The seed message that lists the changes a task proposed and how to apply them."""
    lines = [
        f"This task proposed {len(proposals)} change(s). Nothing was applied. To apply one, send its "
        "apply prompt (from the report above) here: the change is shown and you confirm it before "
        "it runs, as you.",
        "",
    ]
    for i, proposal in enumerate(proposals, 1):
        lines.append(f"{i}. {proposal_summary(proposal)}")
        if proposal.get("args"):
            args = json.dumps(proposal["args"])
            if len(args) > _MAX_ARGS_CHARS:
                args = args[:_MAX_ARGS_CHARS] + " ..."
            lines.append(f"   Arguments: `{args}`")
    return "\n".join(lines)


async def resolve_aitask_chat(token: str, store: BaseStore, name: str) -> AITaskChat:
    """
    Read AITask *name* as the holder of *token* and return what its follow-up
    conversation needs: the seed messages of the finished task.

    Raises:
        AccessDenied / NotFound / RBACError: From the Rancher access check.
        TaskNotFinished: If the task is still running or pending (no output to follow up on).
    """
    task = await accessible_resource(token, AITASK_STEVE_TYPE, NAMESPACE, name)
    phase = (task.get("status") or {}).get("phase")
    uid = task.get("metadata", {}).get("uid", "")
    item = await store.aget(AITASK_STORE_NAMESPACE, uid) if uid else None
    record = dict(item.value) if item else {}

    if phase in _FINISHED_PHASES:
        return AITaskChat(name=name, uid=uid, task=task, record=record, seed_messages=build_seed_messages(task, record))
    raise TaskNotFinished(f"AITask {name} has not finished yet (phase {phase or 'Pending'})")
