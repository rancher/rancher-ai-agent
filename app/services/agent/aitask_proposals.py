"""
Proposed changes of AITask runs.

An AITask run never executes a tool that needs human validation: the human validation
middleware records the change as a *proposal* here instead, and the run goes on. The runner
collects the proposals of the run when it finishes (``pop``) and stores them with the task
outcome. A user then applies them from the follow-up chat, where the change is confirmed
interactively and runs as that user.

Proposals are keyed by the task id (``configurable["aitask_id"]``, shared by the supervisor
and its child agents) and, within a task, by their target (tool, kind, namespace, name), so a
retried call for the same target replaces the earlier proposal instead of adding one.
"""

import os
import threading
from dataclasses import dataclass, field
from enum import Enum

DEFAULT_MAX_PROPOSALS = 10


class RecordOutcome(str, Enum):
    NEW = "new"
    REPLACED = "replaced"
    LIMIT = "limit"


@dataclass
class _TaskProposals:
    by_target: dict[tuple, dict] = field(default_factory=dict)
    calls: int = 0


_tasks: dict[str, _TaskProposals] = {}
_lock = threading.Lock()


def max_proposals() -> int:
    try:
        return max(int(os.environ.get("AITASK_MAX_PROPOSALS", DEFAULT_MAX_PROPOSALS)), 1)
    except ValueError:
        return DEFAULT_MAX_PROPOSALS


def proposal_target(proposal: dict) -> tuple:
    """The (tool, kind, namespace, name) a proposal changes, from its preview or its args."""
    preview = proposal.get("preview") or {}
    resource = preview.get("resource") if isinstance(preview, dict) else None
    if not isinstance(resource, dict) or not resource:
        resource = proposal.get("args") or {}
    kind = resource.get("kind") or resource.get("resourceKind") or ""
    return (
        proposal.get("tool", ""),
        str(kind),
        str(resource.get("namespace") or resource.get("resourceNamespace") or ""),
        str(resource.get("name") or resource.get("resourceName") or ""),
    )


def record(task_id: str, proposal: dict) -> RecordOutcome:
    """
    Record *proposal* for task *task_id*.

    Returns ``REPLACED`` if a proposal for the same target was already recorded (it is
    replaced, the latest wins), ``LIMIT`` if the task already made the maximum number of
    proposal calls (nothing is recorded), otherwise ``NEW``.
    """
    target = proposal_target(proposal)
    with _lock:
        task = _tasks.setdefault(task_id, _TaskProposals())
        if task.calls >= max_proposals():
            return RecordOutcome.LIMIT
        task.calls += 1
        outcome = RecordOutcome.REPLACED if target in task.by_target else RecordOutcome.NEW
        task.by_target[target] = proposal
        return outcome


def pop(task_id: str) -> list[dict]:
    """The proposals of task *task_id*, in the order their targets were first proposed. Forgets them."""
    with _lock:
        task = _tasks.pop(task_id, None)
    return list(task.by_target.values()) if task else []
