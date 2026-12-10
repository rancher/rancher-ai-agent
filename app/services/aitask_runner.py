"""
Running AITask graphs (used by the AITask controller).

A run never pauses. A tool that needs human validation is not executed: the human validation
middleware records the change as a proposal (``agent/aitask_proposals.py``) and the run goes
on. When the run ends, its proposals are stored with the outcome (``record["proposals"]``) and
counted in ``status.proposedChanges``. A user applies them later from the follow-up chat,
where the change is confirmed interactively and runs as that user.

Credentials: every task runs with an agent token of its definition's CIBA grant
(``spec.ciba``, see ``aitask_grant.py``).
"""

import logging
import re
from datetime import datetime, timezone

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore

from ..constants import AITASK_STORE_NAMESPACE
from .agent import aitask_proposals
from .agent.factory import build_agent_from_configs
from .agent.loader import AgentConfig, AuthenticationType, load_agent_configs
from .agent.system_prompts import AITASK_RESULT_VALUES
from .rbac import RBACError, accessible_agent_configs, rbac_enabled

WAITING_RUN_ERROR = "The run stopped waiting for input, but AITasks run unattended."

class TaskCredentialsError(Exception):
    """The Rancher token of an AITask can't be resolved. The message is shown in the task error."""
    pass

_RESULT_PATTERN = re.compile(r"^\s*\**RESULT:\**\s*\**(" + "|".join(AITASK_RESULT_VALUES) + r")\b", re.IGNORECASE)

checkpointer = InMemorySaver()


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_record(name: str, spec: dict) -> dict:
    """The store record of an AITask run that starts now."""
    return {
        "name": name,
        "taskDefinitionRef": spec.get("taskDefinitionRef"),
        "prompt": spec["prompt"],
        "agents": list(spec.get("agents") or []),
        "phase": "Running",
        "result": None,
        "output": None,
        "error": None,
        "startTime": now(),
        "completionTime": None,
        "proposals": [],
    }


async def task_token(namespace: str, spec: dict) -> str:
    """
    The Rancher token of the AITask with *spec*: an agent token of its definition's CIBA grant.

    Raises:
        TaskCredentialsError: If the task has no ``spec.ciba`` or the grant gives no token.
    """
    if not spec.get("ciba"):
        raise TaskCredentialsError("The task has no spec.ciba: AITasks run with a CIBA authorization")
    from .aitask_grant import GrantError, run_token
    try:
        return await run_token(namespace, spec.get("taskDefinitionRef", ""), dict(spec["ciba"]))
    except GrantError as e:
        raise TaskCredentialsError(str(e))


async def resolve_agent_configs(agent_names: list[str], token: str) -> list[AgentConfig]:
    """
    Select the enabled AIAgentConfigs named by the task (all of them if the list is empty).

    With RBAC enabled, only the agents the holder of *token* may access are used.
    """
    if rbac_enabled():
        try:
            configs = await accessible_agent_configs(token)
        except RBACError as e:
            raise RuntimeError(f"Unable to verify the task's agents with Rancher: {e}")
    else:
        configs = load_agent_configs()
    if agent_names:
        known = {c.name for c in configs}
        for name in agent_names:
            if name not in known:
                logging.warning(f"AITask references unknown, disabled or inaccessible agent '{name}'")
        configs = [c for c in configs if c.name in agent_names]

    usable = []
    for cfg in configs:
        if cfg.authentication == AuthenticationType.OAUTH2:
            logging.warning(f"Agent '{cfg.name}' requires interactive OAuth2 login, skipping for AITask")
            continue
        usable.append(cfg)
    return usable


def task_id(uid: str) -> str:
    """The id of the run of the AITask with uid *uid*: its thread id and the key of its proposals."""
    return f"aitask-{uid}"


async def build_task_graph(llm, agent_names: list[str], uid: str, token: str) -> tuple[object, dict, list[dict]]:
    """
    Build the graph of the AITask with uid *uid* and its run config. The agents
    call their MCP servers with the task's Rancher *token*.

    One agent gives a single agent, several give a supervisor. The thread id is
    derived from the uid, so building it again resumes the same run.
    """
    configs = await resolve_agent_configs(agent_names, token)
    if not configs:
        raise RuntimeError("No usable agents available for this task")

    graph, agents_metadata = await build_agent_from_configs(
        llm, configs, checkpointer, allow_planner=False, rancher_token=token,
    )

    configurable = {"thread_id": task_id(uid), "user_id": "aitask", "aitask": True, "aitask_id": task_id(uid)}
    if len(configs) == 1:
        # Direct child call: identity_preamble_middleware adds the Liz identity.
        configurable["agent"] = configs[0].name
    return graph, {"configurable": configurable}, agents_metadata


def parse_result(output: str) -> str | None:
    """Return the Healthy/Warning/Critical verdict from the last RESULT line of *output*, if any."""
    for line in reversed(output.strip().splitlines()):
        match = _RESULT_PATTERN.match(line)
        if match:
            return match.group(1).capitalize()
        if line.strip():
            return None
    return None


def fail_record(record: dict, error: str) -> dict:
    record["phase"] = "Failed"
    record["error"] = error
    record["completionTime"] = now()
    return record


async def finish_run(graph, config: dict, record: dict, result: dict | None = None) -> dict:
    """
    Update *record* after the run of *graph* with *config*.

    The output, the verdict of the last message and the proposals of the run are stored and
    the phase is ``Succeeded``. A run that stopped on an interrupt (nobody can answer it) is
    failed. *result* is the return value of ``ainvoke``. Without it, the messages are read
    from the checkpointed state.
    """
    record["proposals"] = aitask_proposals.pop(config["configurable"]["aitask_id"])
    state = await graph.aget_state(config)
    if state and state.interrupts:
        return fail_record(record, WAITING_RUN_ERROR)

    if result is not None:
        messages = result.get("messages") or []
    else:
        messages = (getattr(state, "values", None) or {}).get("messages") or []
    output = str(messages[-1].text) if messages else ""
    record["output"] = output
    record["result"] = parse_result(output)
    record["phase"] = "Succeeded"
    record["completionTime"] = now()
    return record


def status_patch(record: dict) -> dict:
    """The AITask status matching *record*."""
    status = {
        "phase": record["phase"],
        "proposedChanges": len(record.get("proposals") or []),
    }
    if record.get("startTime"):
        status["startTime"] = record["startTime"]
    if record.get("completionTime"):
        status["completionTime"] = record["completionTime"]
    if record.get("result"):
        status["result"] = record["result"]
    return status


async def load_record(store: BaseStore, uid: str) -> dict | None:
    item = await store.aget(AITASK_STORE_NAMESPACE, uid)
    return dict(item.value) if item else None


async def save_record(store: BaseStore | None, uid: str, record: dict) -> None:
    if store is None:
        logging.error("AITask store is not initialized, result not stored")
        return
    try:
        await store.aput(AITASK_STORE_NAMESPACE, uid, record)
    except Exception:
        logging.exception(f"Failed to store result of AITask {record.get('name')}")
