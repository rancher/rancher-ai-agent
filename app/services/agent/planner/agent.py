
"""
Planner agent implementation.

The planner first builds a plan: a list of subtasks, each assigned to one of the
available child agents. The subtasks are then executed sequentially, each child
agent notifying when it has finished. Once every subtask is completed, a reducer
node synthesizes the individual results into a single final answer for the user.
"""

import functools
import json
import logging
import os
import langgraph.types

from datetime import datetime
from typing import Annotated, Literal, TypedDict, cast
from uuid import uuid4
from pydantic import BaseModel, Field, ValidationError
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.callbacks.manager import dispatch_custom_event
from langgraph.config import get_config
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph, Checkpointer

from ....constants import CONTEXT_PARAMETERS_SUFFIX
from ..supervisor import ChildAgent, _AgentCallCounter, describe_child_agent
from ..skills import Skill, format_skill_list
from ..middleware.skills import _dispatch_skill_loaded_event
from ..middleware import (
    _dispatch_ui_tools_event,
    UsageTrackingSummarizationMiddleware,
    collect_usage,
    merge_usage,
    record_usage,
)
from .prompts import (
    CANCEL_PLAN_REQUEST,
    PLAN_CANCELLED_PREFIX,
    PLAN_CANCELLED_REPLY,
    PLAN_FAILED_PREFIX,
    PLAN_FAILED_REPLY,
    PLANNER_CANCEL_SUFFIX,
    PLANNER_FEEDBACK_SUFFIX,
    PLANNER_SKILL_SECTION,
    PLANNER_SKILLS_CATALOG,
    PLANNER_PROMPT,
    PLANNER_RETRY_SUFFIX,
    REDUCER_PROMPT,
    REDUCER_SYSTEM_PROMPT,
    REQUEST_FAILURE_DETAILS,
    RESTART_PLAN_REQUEST,
    RETRY_SUBTASK_REQUEST,
)
from .subtasks import (
    _extract_text,
    _format_plan,
    _format_plan_event,
    _is_direct_handoff,
    _run_pending_subtask,
)


class SubTask(BaseModel):
    """A single unit of work assigned to a child agent."""

    task: str = Field(description="A short, one-sentence description of the task.")
    additional_info: str = Field(
        default="",
        description="Optional extra details the agent needs (parameters, constraints). "
        "Must not repeat the information already in 'task'. Empty when not needed.",
    )
    status: Literal["pending", "in_progress", "completed", "cancelled", "failed"] = Field(
        default="pending", description="The current status of the subtask."
    )
    agent: str = Field(description="The name of the child agent chosen to run this task.")


class Plan(BaseModel):
    """The full plan produced by the planner: an ordered list of subtasks."""

    subtasks: list[SubTask] = Field(
        default_factory=list, description="Ordered list of subtasks to execute."
    )
    reply: str | None = Field(
        default=None, description="Direct answer to the user when no subtasks are needed."
    )
    changes: str | None = Field(
        default=None,
        description="Only when revising a previous plan from user feedback: a brief explanation "
        "for the user of what was modified compared to the previous plan.",
    )
    cancel: bool = Field(
        default=False,
        description="Only when revising a previous plan from user feedback: true if the user "
        "asked to stop or cancel the plan instead of changing it.",
    )
    skill: str | None = Field(
        default=None,
        description="Only when the request matches one of the listed procedures: its name. "
        "Leave the subtasks empty, the procedure's steps are sent back to build the plan.",
    )


class PlannerState(TypedDict):
    """State shared across the planner graph nodes."""

    messages: Annotated[list, add_messages]
    messages_history: Annotated[list, add_messages]
    subtasks: list[dict]
    results: list[str]
    cancelled: bool
    feedback: list[str]
    retry: bool
    awaiting_input: bool
    # Supervisor skill the current plan follows, reused when the plan is revised or retried.
    skill: str | None
    token_usage: Annotated[dict, merge_usage]


def _tracking_usage(node):
    """Add the usage recorded (via ``record_usage``) while the node runs to its state update."""

    @functools.wraps(node)
    async def wrapper(state):
        with collect_usage() as usage:
            update = await node(state)
        if usage:
            update = {**(update or {}), "token_usage": usage}
        return update

    return wrapper


def create_planner_agent(
    llm: BaseChatModel,
    child_agents: list[ChildAgent],
    checkpointer: Checkpointer,
    skills: list[Skill] | None = None,
) -> CompiledStateGraph:
    """Create a planner agent that plans, delegates, and reduces child agent work.

    Args:
        llm: The language model to use for planning and reducing.
        child_agents: A list of child agents that the planner can delegate tasks to.
        checkpointer: A checkpointer to manage state persistence.
        skills: Supervisor-scoped (orchestration) skills. Only their names and descriptions
            are in the planning prompt; a skill's instructions are sent when the request matches it.

    Returns:
        A compiled state graph representing the planner agent.
    """
    agents_by_name = {child.config.name: child for child in child_agents}
    agents_description = "\n".join(
        f"- {child.config.name}: {describe_child_agent(child)}" for child in child_agents
    )
    skills_by_name = {skill.name: skill for skill in skills or []}
    call_counter = _AgentCallCounter()

    # Summarizes the planner's own ``messages`` channel, which holds every turn (direct
    # handoffs, reduced answers, failures and cancellations), not only reducer runs.
    summarizer = UsageTrackingSummarizationMiddleware(
        model=llm, trigger=[("messages", 30), ("tokens", 30000)], keep=("messages", 15)
    )

    @_tracking_usage
    async def plan_node(state: PlannerState) -> dict:
        """Generate the list of subtasks from the user's request.

        The generated plan is written to state so that, when the plan needs user
        approval, the separate approval node can interrupt and later resume without
        re-running this node. Re-running the node would call the LLM again and produce a
        different plan, so the plan shown to the user (``<plan-approval>``) would not
        match the plan that gets executed (``<plan>``). Any accumulated feedback from
        rejected plans is read from state so successive rounds of feedback all apply.
        """
        feedback = list(state.get("feedback") or [])

        request = _last_user_request(state)

        # A subtask asked the user for more information: the new message is the user's
        # answer, so keep the current plan and let execute_node forward it to the child.
        if state.get("awaiting_input") and any(
            st["status"] == "in_progress" for st in state.get("subtasks") or []
        ):
            return {}

        previous_plan_failure_message = _last_plan_failure_details(state)

        if previous_plan_failure_message:
            failure_action_result = await _handle_failure_actions(request, previous_plan_failure_message, llm)
            if failure_action_result is not None:
                return failure_action_result

        previous_plan_cancellation_message = _last_plan_cancellation_details(state)

        plan, retry = await _create_plan(
            llm,
            agents_description,
            state,
            feedback,
            previous_plan_failure_message,
            previous_plan_cancellation_message,
            skills_by_name,
        )

        # While revising a plan, an empty answer (e.g. the user said "stop" and the LLM
        # omitted the cancel flag) means there is no plan left to run: cancel it.
        if feedback and (plan is None or plan.cancel or not (plan.subtasks or plan.reply)):
            logging.debug("Planner plan was cancelled by the user while giving feedback.")
            return _reject_plan(state.get("subtasks") or [], "Plan has been canceled.")

        additional_kwargs = {"created_at": datetime.now().isoformat()}
        messages = state.get("messages", [])
        last_message = messages[-1] if messages else None
        request_metadata = getattr(last_message, "additional_kwargs", {}).get("request_metadata")
        if request_metadata is not None:
            additional_kwargs["request_metadata"] = request_metadata
        # Reuse the input message (same id) so other graphs on this thread, which match
        # history entries by id, don't append it again.
        request_message = (
            last_message
            if isinstance(last_message, HumanMessage)
            else HumanMessage(content=request, additional_kwargs=additional_kwargs)
        )

        # No child agent is needed (e.g. a greeting): answer with the planner's own reply.
        if plan is not None and not plan.subtasks and plan.reply:
            # The planner call is tagged no-stream, so send the reply to the client explicitly.
            dispatch_custom_event("planner-direct-reply", plan.reply)
            reply = AIMessage(
                content=plan.reply,
                id=str(uuid4()),
                additional_kwargs={"created_at": datetime.now().isoformat()},
            )
            return {
                "subtasks": [],
                "results": [],
                "cancelled": False,
                "feedback": [],
                "skill": None,
                "messages": [reply],
                "messages_history": [request_message, reply],
            }

        if plan is not None and plan.cancel:
            logging.debug("Planner plan was cancelled.")
            if plan.changes:
                dispatch_custom_event("planner-plan-changes", plan.changes)
            return _reject_plan(state.get("subtasks") or [], "Plan has been canceled.")

        if plan is None or plan.subtasks is None or not plan.subtasks:
            logging.error("Planner failed to produce a valid plan.")
            dispatch_custom_event(
                "planner-error", f'<error>{json.dumps({"message": PLAN_FAILED_REPLY})}</error>'
            )
            return {
                "subtasks": [],
                "results": [],
                "cancelled": False,
                "feedback": [],
                "messages": [AIMessage(content=PLAN_FAILED_REPLY)],
                "messages_history": [HumanMessage(
                    content=PLAN_FAILED_REPLY, 
                    additional_kwargs={"created_at": datetime.now().isoformat()})]
            }

        subtasks = [subtask.model_dump() for subtask in plan.subtasks]

        # Sent to the client only: the explanation is not stored in the conversation.
        if feedback and plan.changes:
            dispatch_custom_event("planner-plan-changes", plan.changes)

        # Retrying only the failed step resumes the existing plan, so the results of the
        # subtasks that already completed must survive to feed the retried step and the
        # reducer. A restart or a brand-new plan starts over with no results.
        resume_results = retry and _is_quick_action(request, RETRY_SUBTASK_REQUEST)

        return {
            "subtasks": subtasks,
            "results": list(state.get("results") or []) if resume_results else [],
            "cancelled": False, 
            "feedback": feedback, 
            "retry": retry, 
            "skill": plan.skill,
            "messages_history": [request_message],
        }

    async def approval_node(state: PlannerState) -> dict:
        """Ask the user to approve the plan that ``plan_node`` produced.

        This node only interrupts and interprets the user's response; it never
        regenerates the plan. On resume LangGraph re-runs the node from the top, but the
        plan already lives in state, so the approved plan (``<plan-approval>``) is exactly
        the one that gets executed. A "yes" proceeds to execution, a "no" cancels, and any
        other response is accumulated as feedback and routed back to ``plan_node`` for a
        fresh plan that the user reviews again.
        """
        subtasks = state["subtasks"]
        response = langgraph.types.interrupt(
            _format_plan_event(subtasks, approval=True)
        )
        normalized = response.strip().lower() if isinstance(response, str) else response

        if normalized == "yes":
            return {"feedback": []}

        if normalized == "no":
            logging.debug("Planner plan was rejected by the user.")
            return _reject_plan(subtasks, "Plan was not approved.")

        # Any other response is treated as feedback: accumulate it so successive rounds of
        # feedback all apply, then route back to plan_node to regenerate the plan.
        logging.debug("Planner regenerating plan from user feedback.")
        return {"feedback": [*(state.get("feedback") or []), response]}

    @_tracking_usage
    async def execute_node(state: PlannerState) -> dict:
        """Run the next pending subtask in its assigned child agent."""
        subtasks = state["subtasks"]
        results = list(state.get("results", []))
        # When the child asked for more information, the latest user message is its answer.
        user_reply = _last_user_request(state) if state.get("awaiting_input") else None

        # A single-subtask plan is handed off directly to the child agent: run it with no
        # plan-progress events and return its answer as-is; _route_next then sends the
        # result to UI-tools selection, skipping the reducer.
        if _is_direct_handoff(subtasks):
            outcome = await _run_pending_subtask(
                llm, agents_by_name, subtasks, results, call_counter, emit_plan=False, user_reply=user_reply
            )
            if isinstance(outcome, dict):
                return {"awaiting_input": False, **outcome}
            reply = AIMessage(
                content=outcome, 
                id=str(uuid4()),  
                additional_kwargs = {"created_at": datetime.now().isoformat()
            }
)
            return {
                "subtasks": subtasks,
                "results": results,
                "awaiting_input": False,
                "messages": [reply],
                "messages_history": [reply],
            }

        outcome = await _run_pending_subtask(
            llm, agents_by_name, subtasks, results, call_counter, emit_plan=True, user_reply=user_reply
        )
        if isinstance(outcome, dict):
            return {"awaiting_input": False, **outcome}

        # The child agent notifies that it has finished its subtask.
        dispatch_custom_event(
            "planner-plan-finished",
            _format_plan_event(subtasks, approval=False),
        )
        # The next step (another subtask or the reducer's answer) streams in its own message.
        dispatch_custom_event("planner-message-end", "</message>")
        dispatch_custom_event("planner-message-start", "<message>")
        return {"subtasks": subtasks, "results": results, "awaiting_input": False}

    @_tracking_usage
    async def reduce_node(state: PlannerState) -> dict:
        """Combine all subtask results into a single final answer."""
        request = _last_user_request(state)
        joined = "\n\n".join(state.get("results", [])) or "No subtasks were executed."
        prompt = REDUCER_PROMPT.format(request=request, results=joined)
        # The reducer is stateless: it gets the (summarized) planner conversation as
        # context, without the current request which is already part of the prompt.
        # It inherits the planner's config, so its answer is streamed to the client.
        reply = await llm.ainvoke([
            SystemMessage(content=REDUCER_SYSTEM_PROMPT),
            *state.get("messages", [])[:-1],
            HumanMessage(content=prompt),
        ])
        # One message (one id) in both channels so ui_tools_node can update it in each.
        reply.id = reply.id or str(uuid4())
        record_usage(reply, "planner")
        reply.additional_kwargs = {"created_at": datetime.now().isoformat()}

        return {
            "messages": [reply],
            "subtasks": [],
            "results": [],
            "messages_history": [reply],
        }

    async def ui_tools_node(state: PlannerState) -> dict:
        """Select UI tools for the turn's final answer and attach them to it.

        Only reached for a single-subtask handoff or a reduced plan, never for failures,
        cancellations or rejected plans. Runs before ``summarize`` so the stored reply in
        ``messages`` and ``messages_history`` already carries its ``ui_tools``.
        """
        messages = state.get("messages", [])
        last_message = messages[-1] if messages else None
        if not isinstance(last_message, AIMessage):
            return {}

        config = get_config()
        ui_tools_list, usage = await _dispatch_ui_tools_event(llm, state, config)
        update = {"token_usage": usage} if usage else {}
        if not ui_tools_list or not config.get("configurable", {}).get("request_id"):
            return update

        # Same id as the stored reply, so add_messages replaces it in both channels.
        updated = last_message.model_copy(
            update={"additional_kwargs": {**last_message.additional_kwargs, "ui_tools": ui_tools_list}}
        )
        return {**update, "messages": [updated], "messages_history": [updated]}

    async def summarize_node(state: PlannerState) -> dict:
        """Summarize older planner messages once the conversation grows too long.

        Runs at the end of every turn, after the reply has been produced, so summarizing
        never delays the response. Turns paused on an interrupt skip it until they finish.
        The latest request and reply are always kept verbatim; ``messages_history`` is
        left untouched so the full conversation is still available to the UI.
        """
        return await summarizer.abefore_model(state, None) or {}


    graph = StateGraph(PlannerState)
    # "plan" node: Analyzes the user's request and generates a list of sequential subtasks,
    # mapping each subtask to the most suitable child agent.
    graph.add_node("plan", plan_node)
    # "approval" node: Blocks execution to show the generated plan to the user,
    # waiting for approval ("yes"), rejection ("no"), or refinement feedback.
    graph.add_node("approval", approval_node)
    # "execute" node: Sequentially triggers child agents to complete pending subtasks
    # and logs their respective execution results.
    graph.add_node("execute", execute_node)
    # "reduce" node: Synthesizes the results of all executed subtasks
    # into a final summarized answer for the user.
    graph.add_node("reduce", reduce_node)
    # "ui_tools" node: Selects UI tools for the final answer of a direct handoff or a
    # reduced plan and attaches them to the reply.
    graph.add_node("ui_tools", ui_tools_node)
    # "summarize" node: Runs once the turn's reply is ready and compresses older planner
    # messages into a summary when the conversation exceeds the summarization trigger.
    graph.add_node("summarize", summarize_node)

    graph.add_edge(START, "plan")
    graph.add_conditional_edges(
        "plan", _route_after_plan, {"approval": "approval", "execute": "execute", "end": "summarize"}
    )
    graph.add_conditional_edges(
        "approval", _route_after_approval, {"plan": "plan", "execute": "execute", "end": "summarize"}
    )
    graph.add_conditional_edges(
        "execute",
        _route_next,
        {"execute": "execute", "reduce": "reduce", "ui_tools": "ui_tools", "end": "summarize"},
    )
    graph.add_edge("reduce", "ui_tools")
    graph.add_edge("ui_tools", "summarize")
    graph.add_edge("summarize", END)

    return graph.compile(checkpointer=checkpointer)


# Upper bound of the procedures listed in the planning prompt.
MAX_CATALOG_SKILLS = 50


def _format_skills_catalog(skills: list[Skill]) -> str:
    """Return the planning prompt section listing the supervisor skills, or "" when there are none."""
    if not skills:
        return ""
    if len(skills) > MAX_CATALOG_SKILLS:
        logging.warning(f"{len(skills)} supervisor skills available, only the first {MAX_CATALOG_SKILLS} are listed")
    return PLANNER_SKILLS_CATALOG.format(skills=format_skill_list(skills[:MAX_CATALOG_SKILLS]))


def _reject_plan(subtasks: list[dict], history_message: str) -> dict:
    """Cancel a plan the user did not approve and notify the client."""
    # Dispatch cancelled plan event so client receives <plan> update with status='cancelled'
    dispatch_custom_event(
        "planner-plan-created",
        _format_plan_event(subtasks, approval=False, status="cancelled"),
    )
    return {
        "subtasks": [],
        "results": [],
        "cancelled": True,
        "feedback": [],
        "messages": [AIMessage(content="Plan was not approved by the user.")],
        "messages_history": [AIMessage(content=history_message, additional_kwargs={"created_at": datetime.now().isoformat()})],
    }


async def _create_plan(
    llm: BaseChatModel,
    agents_description: str,
    state: PlannerState,
    feedback: list[str] | None = None,
    previous_plan_failure_message: str | None = None,
    previous_plan_cancellation_message: str | None = None,
    skills_by_name: dict[str, Skill] | None = None,
) -> tuple[Plan | None, bool]:
    """Generate a plan from the user's request using the LLM.

    When ``feedback`` is provided, the user rejected one or more previous plans and
    asked for changes; every round of feedback is appended to the prompt, in order,
    so the new plan reflects all of their requests.

    When the user's latest message immediately follows a failed plan, the retry
    suffix is appended instead, instructing the LLM to build a brand-new, complete
    plan for the whole request rather than resuming from where the previous attempt
    stopped.

    Supervisor skills are loaded on demand: the prompt only lists their names and
    descriptions, and when the LLM answers with a skill name, the plan is built again
    with that skill's instructions. A skill followed by the previous plan is kept when
    revising or retrying it.
    """
    skills_by_name = skills_by_name or {}
    request = _last_user_request(state)
    revising = bool(previous_plan_failure_message or previous_plan_cancellation_message or feedback)
    current_skill = skills_by_name.get(state.get("skill") or "") if revising else None

    # Check harcoded messages from quick actions
    if previous_plan_failure_message or previous_plan_cancellation_message:
        if _is_quick_action(request, RETRY_SUBTASK_REQUEST):
            # Re-run the plan that just stopped: keep the existing subtasks and only
            # reset the failed/cancelled ones to pending so execution resumes from where
            # it stopped, instead of asking the LLM for a brand-new plan.
            return _with_skill(_retry_failed_subtasks(state), current_skill), True
        if _is_quick_action(request, RESTART_PLAN_REQUEST):
            # Restart the whole plan from the beginning: reset every subtask to
            # pending instead of asking the LLM for a brand-new plan.
            return _with_skill(_retry_all_subtasks(state), current_skill), True

    if revising:
        # Label the request so it is not confused with the appended failure/cancellation/
        # feedback context that follows it.
        human_content = f"New user message:\n{request}"
        if previous_plan_failure_message:
            human_content += PLANNER_RETRY_SUFFIX.format(details=previous_plan_failure_message)
        if previous_plan_cancellation_message:
            human_content += PLANNER_CANCEL_SUFFIX.format(details=previous_plan_cancellation_message)
        if feedback:
            joined = "\n".join(f"- {item}" for item in feedback)
            human_content += PLANNER_FEEDBACK_SUFFIX.format(
                plan=_format_plan(state.get("subtasks") or []), feedback=joined
            )
    else:
        human_content = request

    # Earlier (summarized) conversation as context; the current request is the last
    # message and is sent below, possibly with failure/cancellation/feedback context.
    def planner_messages(system_suffix: str) -> list:
        return [
            # Appended after the rules: the skill catalog and the skill's procedure refine them.
            SystemMessage(content=PLANNER_PROMPT.format(agents=agents_description) + system_suffix),
            *state.get("messages", [])[:-1],
            HumanMessage(content=human_content),
        ]

    if current_skill is not None:
        return _with_skill(await _invoke_planner(llm, planner_messages(_skill_section(current_skill))), current_skill), False

    plan = await _invoke_planner(llm, planner_messages(_format_skills_catalog(list(skills_by_name.values()))))
    if plan is None or not plan.skill:
        return plan, False

    skill = skills_by_name.get(plan.skill)
    if skill is None:
        logging.warning(f"Planner asked for unknown skill '{plan.skill}', planning without it")
        if plan.subtasks or plan.reply or plan.cancel:
            return _with_skill(plan, None), False
        return _with_skill(await _invoke_planner(llm, planner_messages("")), None), False

    logging.debug(f"Planner is following skill '{skill.name}'")
    _dispatch_skill_loaded_event(skill.name)
    return _with_skill(await _invoke_planner(llm, planner_messages(_skill_section(skill))), skill), False


def _skill_section(skill: Skill) -> str:
    """Return the planning prompt section with a skill's instructions."""
    return PLANNER_SKILL_SECTION.format(name=skill.name, body=skill.body)


def _with_skill(plan: Plan | None, skill: Skill | None) -> Plan | None:
    """Record on the plan the skill it follows (``None`` for no skill)."""
    if plan is not None:
        plan.skill = skill.name if skill else None
    return plan


async def _invoke_planner(llm: BaseChatModel, messages: list) -> Plan | None:
    """Ask the LLM for a plan; ``None`` when it returns no usable plan."""
    plan: Plan | None = None
    try:
        response = await llm.with_structured_output(
            Plan, include_raw=True
        ).ainvoke(messages, config={"tags": ["no-stream"]})
    except (OutputParserException, ValidationError):
        # Small models can emit unparsable output. Any other error (e.g. an invalid or
        # expired LLM token) must propagate so the websocket reports it to the user.
        logging.warning("Planner structured output failed", exc_info=True)
        response = None

    if response is not None:
        # include_raw=True returns {"raw": AIMessage, "parsed": Plan|None,
        # "parsing_error": Exception|None}.
        response = cast(dict, response)
        record_usage(response.get("raw"), "planner")
        candidate = response.get("parsed")
        if _is_usable_plan(candidate):
            plan = candidate
        else:
            # Some models (e.g. gpt-oss-20b on bedrock_converse) emit the plan as
            # plain text/JSON instead of a tool call, so tool-call-based structured
            # output yields parsed=None. Recover the JSON from the raw message text.
            candidate = _parse_plan_from_raw(response.get("raw"))
            if _is_usable_plan(candidate):
                logging.debug("Planner recovered plan from raw message text.")
                plan = candidate

    return plan


def _is_usable_plan(candidate: object) -> bool:
    return isinstance(candidate, Plan) and bool(
        candidate.subtasks or candidate.reply or candidate.cancel or candidate.skill
    )


async def _handle_failure_actions(
    request: str,
    previous_plan_failure_message: str,
    llm: BaseChatModel,
) -> dict | None:
    """Handle quick actions like requesting details or cancelling when a plan fails."""
    if _is_quick_action(request, REQUEST_FAILURE_DETAILS):
        response = await llm.ainvoke(input=f"Requesting more details about the failure: {previous_plan_failure_message}")
        record_usage(response, "planner")
        return {
            "subtasks": [],
            "results": [],
            "cancelled": False,
            "feedback": [],
            "messages": [response],
        }
    if _is_quick_action(request, CANCEL_PLAN_REQUEST):
        return {
            "subtasks": [],
            "results": [],
            "cancelled": True,
            "feedback": [],
            "messages": [AIMessage(content=PLAN_CANCELLED_REPLY)],
        }
    return None


def _is_quick_action(request: str, action: str) -> bool:
    """Return True when the request is the given quick action picked by the user.

    The websocket appends the UI context parameters after the prompt, behind
    ``CONTEXT_PARAMETERS_SUFFIX``. That suffix is stripped before comparing the request
    to the action (case-insensitively), so free-form text that merely starts with the
    action is not treated as a quick action.
    """
    prompt = request.split(CONTEXT_PARAMETERS_SUFFIX)[0]
    return prompt.strip().lower() == action.strip().lower()


def _retry_failed_subtasks(state: PlannerState) -> Plan | None:
    """Rebuild the previous plan with its failed or cancelled subtasks reset to pending.

    Used when the user asks to retry the subtask that stopped the plan: the existing plan
    is reused as-is and only the ``failed``/``cancelled`` subtasks are set back to
    ``pending`` so execution resumes from where it stopped, instead of generating a
    brand-new plan. Returns ``None`` when there is no plan to retry.
    """
    subtasks = state.get("subtasks") or []
    if not subtasks:
        return None
    retried = [
        {**st, "status": "pending" if st.get("status") in ("failed", "cancelled") else st.get("status")}
        for st in subtasks
    ]
    return Plan(subtasks=[SubTask(**st) for st in retried])

def _retry_all_subtasks(state: PlannerState) -> Plan | None:
    """Rebuild the previous plan with all subtasks reset to pending.

    Used when the user asks to retry all subtasks: the existing plan is reused as-is
    and all subtasks are set back to ``pending`` so execution resumes from
    where it stopped, instead of generating a brand-new plan. Returns ``None`` when there
    is no plan to retry.
    """
    subtasks = state.get("subtasks") or []
    if not subtasks:
        return None
    retried = [
        {**st, "status": "pending"}
        for st in subtasks
    ]
    return Plan(subtasks=[SubTask(**st) for st in retried])


def _parse_plan_from_raw(raw: object) -> Plan | None:
    """Best-effort recovery of a Plan from a raw message when tool-calling parsing fails.

    Small models sometimes return the plan as JSON text instead of a tool call. Extract
    the first ``{...}`` JSON object from the message text and validate it against Plan.
    """
    text = _extract_text(raw)
    if not text:
        return None

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None

    snippet = text[start : end + 1]
    try:
        data = json.loads(snippet)
    except json.JSONDecodeError:
        logging.warning("Planner could not JSON-decode recovered snippet: %r", snippet)
        return None

    try:
        return Plan.model_validate(data)
    except Exception:  # noqa: BLE001 - validation failure just means no usable plan
        logging.warning("Planner recovered JSON did not match Plan schema: %r", data)
        return None


def _route_next(state: PlannerState) -> str:
    """Route to execute while in-progress or pending subtasks remain, otherwise reduce.

    A finished single-subtask plan goes straight to UI-tools selection. Cancelled or
    failed plans and turns waiting for user input end without selecting UI tools.
    """
    if state.get("cancelled"):
        return "end"
    # The child asked the user for more information: end the run and wait for the answer.
    if state.get("awaiting_input"):
        return "end"
    subtasks = state.get("subtasks", [])
    # An in-progress subtask has a child paused on an interrupt that must be resumed.
    if any(st["status"] in ("in_progress", "pending") for st in subtasks):
        return "execute"
    # A single-subtask plan is handed off directly to the child agent, so skip the
    # reducer and select UI tools for the child's answer.
    if _is_direct_handoff(subtasks):
        return "ui_tools"
    return "reduce"


def _route_after_plan(state: PlannerState) -> str:
    """Route a freshly generated plan to approval, direct execution, or end.

    An empty plan means generation failed: the failure reply is already in state, so end.
    A single-subtask plan is a plain delegation that is never confirmed with or exposed to
    the client, so it goes straight to execution. When plan approval is disabled the plan
    is executed without asking the user. Any larger plan with approval enabled must be
    approved by the user first.
    """
    subtasks = state.get("subtasks", [])
    if not subtasks:
        return "end"
    # The user answered a subtask's question: resume the plan that is already running.
    if state.get("awaiting_input"):
        return "execute"
    if _is_direct_handoff(subtasks) or not _plan_approval_enabled() or state.get("retry"):
        return "execute"
    return "approval"


def _route_after_approval(state: PlannerState) -> str:
    """Route the user's approval decision.

    A rejection cancels the run, pending feedback sends the plan back to ``plan_node`` for
    regeneration, and an approval proceeds to execution of the approved plan.
    """
    if state.get("cancelled"):
        return "end"
    if state.get("feedback"):
        return "plan"
    return "execute"


def _plan_approval_enabled() -> bool:
    """Return True when the user must approve a multi-subtask plan before it runs.

    Controlled by the ``PLAN_APPROVAL_ENABLED`` environment variable (default disabled),
    which is surfaced through the chart's ``planApproval.enabled`` value.
    """
    return os.environ.get("PLAN_APPROVAL_ENABLED", "false").lower() == "true"


def _last_user_request(state: PlannerState) -> str:
    """Return the content of the most recent human message.

    The summary inserted by the summarization middleware is a human message too, so it
    is skipped to never be mistaken for the user's request.
    """
    for msg in reversed(state.get("messages", [])):
        content = getattr(msg, "content", None)
        if getattr(msg, "additional_kwargs", {}).get("lc_source") == "summarization":
            continue
        if content and (isinstance(msg, HumanMessage) or getattr(msg, "type", None) == "human"):
            return content
    return ""


def _last_plan_failure_details(state: PlannerState) -> str | None:
    """Return the failed-plan message content if the latest request follows one.

    After a subtask fails, the planner reports a message beginning with the
    ``PLAN_FAILED_PREFIX`` marker and ends the run. If the message right before the
    user's latest request is such a message, return its content so the planner can be
    instructed to build a brand-new, complete plan instead of assuming stale progress
    from the failed attempt.
    """
    messages = state.get("messages", [])
    if len(messages) < 2:
        return None
    text = _extract_text(messages[-2])
    if text.startswith(PLAN_FAILED_PREFIX):
        return text
    return None


def _last_plan_cancellation_details(state: PlannerState) -> str | None:
    """Return the cancelled-plan message content if the latest request follows one.

    Mirrors ``_last_plan_failure_details``: after the user cancels a subtask, the planner
    reports a message beginning with the ``PLAN_CANCELLED_PREFIX`` marker and ends the run.
    If the message right before the user's latest request is such a message, return its
    content so the planner can be instructed to build a brand-new, complete plan instead of
    assuming stale progress from the cancelled attempt.
    """
    messages = state.get("messages", [])
    if len(messages) < 2:
        return None
    text = _extract_text(messages[-2])
    if text.startswith(PLAN_CANCELLED_PREFIX):
        return text
    return None
