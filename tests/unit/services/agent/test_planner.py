"""Unit tests for the planner agent's models and helper functions."""

import json
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import ValidationError

from app.services.agent._constants import INTERRUPT_CANCEL_MESSAGE
from app.services.agent.planner.agent import (
    Plan,
    PlannerState,
    SubTask,
    _create_plan,
    _handle_failure_actions,
    _last_plan_failure_details,
    _last_user_request,
    _parse_plan_from_raw,
    _plan_approval_enabled,
    _retry_all_subtasks,
    _retry_failed_subtasks,
    _route_after_approval,
    _route_after_plan,
    _route_next,
    create_planner_agent,
)
from app.services.agent.planner import format_stopped_plan_event
from app.services.agent.planner.prompts import (
    CANCEL_PLAN_REQUEST,
    PLAN_CANCELLED_REPLY,
    PLAN_CANCELLED_PREFIX,
    PLAN_FAILED_PREFIX,
    PLAN_FAILED_REPLY,
    REQUEST_FAILURE_DETAILS,
    RESTART_PLAN_REQUEST,
    RETRY_SUBTASK_REQUEST,
)
from app.services.agent.planner.subtasks import (
    _build_child_config,
    _build_task_message,
    _evaluate_subtask,
    _extract_text,
    _fail_plan,
    _format_plan,
    _subtask_instructions,
    _cancelled_tool_message,
    _is_direct_handoff,
    _next_subtask_index,
    _plan_status,
    _run_pending_subtask,
)
from app.services.agent.supervisor import ChildAgent, _AgentCallCounter

PARENT_CONFIG = {"configurable": {"thread_id": "parent"}}
FAILURE_ACTIONS = [
    RETRY_SUBTASK_REQUEST,
    RESTART_PLAN_REQUEST,
    REQUEST_FAILURE_DETAILS,
]


def _mock_llm(response=None, structured_response=None) -> MagicMock:
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=response)
    structured = MagicMock()
    structured.ainvoke = AsyncMock(return_value=structured_response)
    llm.with_structured_output = MagicMock(return_value=structured)
    return llm


def _mock_child(name: str, result=None, interrupts_after=()) -> ChildAgent:
    """Build a ChildAgent whose graph returns ``result`` and reports the given interrupts.

    ``interrupts_after`` is the interrupts reported by the state check that follows the
    child's invocation; the state check before invocation reports none.
    """
    config = MagicMock()
    config.name = name
    agent = MagicMock()
    agent.ainvoke = AsyncMock(return_value=result)
    agent.aget_state = AsyncMock(
        side_effect=[
            SimpleNamespace(interrupts=[]),
            SimpleNamespace(interrupts=list(interrupts_after)),
        ]
    )
    return ChildAgent(config=config, agent=agent)


class TestTaskMessages:
    def test_returns_task_unchanged_without_previous_results(self):
        assert _build_task_message("do the thing", []) == "do the thing"

    def test_includes_previous_results_before_task(self):
        message = _build_task_message("do the thing", ["first result", "second result"])

        assert message.index("first result") < message.index("second result")
        assert message.index("second result") < message.index("Your task:\ndo the thing")


    def test_subtask_instructions_without_additional_info(self):
        assert _subtask_instructions({"task": "List clusters.", "additional_info": ""}) == "List clusters."
        assert _subtask_instructions({"task": "List clusters."}) == "List clusters."

    def test_subtask_instructions_with_additional_info(self):
        instructions = _subtask_instructions(
            {"task": "Deploy nginx.", "additional_info": "Use image 'nginx:1.27'."}
        )

        assert instructions == "Deploy nginx.\n\nAdditional information:\nUse image 'nginx:1.27'."


class TestPlanParsing:
    def test_extract_text_from_string_and_message(self):
        assert _extract_text("plain text") == "plain text"
        assert _extract_text(AIMessage(content="message text")) == "message text"

    def test_extract_text_keeps_only_text_blocks(self):
        content = [
            {"type": "reasoning_content", "reasoning_content": {"text": "hidden"}},
            {"type": "text", "text": "visible "},
            "suffix",
            {"type": "text", "text": "answer"},
        ]

        assert _extract_text(content) == "visible suffixanswer"

    def test_parse_plan_recovers_json_surrounded_by_markdown(self):
        raw = AIMessage(
            content='```json\n{"subtasks":[{"task":"List clusters","agent":"rancher"}]}\n```'
        )

        plan = _parse_plan_from_raw(raw)

        assert plan == Plan(subtasks=[SubTask(task="List clusters", agent="rancher")])

    def test_parse_plan_defaults_missing_additional_info_to_empty(self):
        raw = AIMessage(content='{"subtasks":[{"task":"List clusters","agent":"rancher"}]}')

        plan = _parse_plan_from_raw(raw)

        assert plan == Plan(subtasks=[SubTask(task="List clusters", agent="rancher")])

    @pytest.mark.parametrize(
        "raw",
        [
            AIMessage(content="not json"),
            AIMessage(content="{invalid json}"),
            AIMessage(content='{"subtasks": [{"task": "missing agent"}]}'),
        ],
    )
    def test_parse_plan_returns_none_for_unusable_content(self, raw):
        assert _parse_plan_from_raw(raw) is None

    def test_format_plan_returns_json(self):
        subtasks = [{"task": "List clusters", "agent": "rancher", "status": "pending"}]

        assert json.loads(_format_plan(subtasks)) == subtasks


class TestFailureReporting:
    def test_fail_plan_marks_task_failed_and_returns_user_message(self):
        subtasks = [
            {"task": "step one", "agent": "a", "status": "in_progress"},
            {"task": "step two", "agent": "b", "status": "pending"},
        ]
        results = ["an earlier result"]

        with patch("app.services.agent.planner.subtasks.dispatch_custom_event") as dispatch:
            update = _fail_plan(
                subtasks,
                results,
                index=0,
                task="step one",
                error=ValueError("boom"),
                emit_plan=False,
            )

        assert subtasks[0]["status"] == "failed"
        assert subtasks[0]["actions"] == FAILURE_ACTIONS
        assert subtasks[1]["status"] == "pending"
        assert "actions" not in subtasks[1]
        assert update["subtasks"] is subtasks
        assert update["results"] is results
        assert update["cancelled"] is True
        assert update["messages"][0].content.startswith(PLAN_FAILED_PREFIX)
        assert "step one" in update["messages"][0].content
        assert "boom" in update["messages"][0].content
        dispatch.assert_not_called()

    def test_fail_plan_emits_updated_plan_when_requested(self):
        subtasks = [{"task": "Step", "additional_info": "step with a long description", "agent": "a", "status": "in_progress"}]

        with patch("app.services.agent.planner.subtasks.dispatch_custom_event") as dispatch:
            _fail_plan(subtasks, [], 0, "Step", "failed", emit_plan=True)

        event_name, payload = dispatch.call_args.args
        assert event_name == "planner-plan-created"
        plan = json.loads(payload.removeprefix("<plan>").removesuffix("</plan>"))
        assert plan["approval"] is False
        assert plan["status"] == "failed"
        assert len(plan["tasks"]) == 1
        task = plan["tasks"][0]
        # Both the task and its additional info are sent to the client.
        assert task["additionalInfo"] == "step with a long description"
        assert "additional_info" not in task
        assert task["task"] == "Step"
        assert task["agent"] == "a"
        assert task["status"] == "failed"
        assert task["actions"] == FAILURE_ACTIONS
        # Verify tools are generated from actions
        assert "tools" in task
        assert len(task["tools"]) == 1
        assert task["tools"][0]["toolName"] == "select-option"


class TestRouting:
    @pytest.mark.parametrize(
        ("state", "expected"),
        [
            ({"cancelled": True, "subtasks": []}, "end"),
            ({"cancelled": False, "subtasks": [{"status": "pending"}]}, "execute"),
            ({"cancelled": False, "subtasks": [{"status": "completed"}]}, "ui_tools"),
            (
                {
                    "cancelled": False,
                    "subtasks": [{"status": "completed"}, {"status": "completed"}],
                },
                "reduce",
            ),
        ],
    )
    def test_route_next(self, state, expected):
        assert _route_next(cast(PlannerState, state)) == expected

    def test_route_next_resumes_in_progress_subtask(self):
        state = cast(
            PlannerState,
            {"cancelled": False, "subtasks": [{"status": "completed"}, {"status": "in_progress"}]},
        )
        assert _route_next(state) == "execute"

    def test_route_next_ends_while_awaiting_input(self):
        state = cast(
            PlannerState,
            {
                "cancelled": False,
                "awaiting_input": True,
                "subtasks": [{"status": "in_progress"}, {"status": "pending"}],
            },
        )
        assert _route_next(state) == "end"

    def test_route_after_plan_ends_on_empty_plan(self):
        assert _route_after_plan(cast(PlannerState, {"subtasks": []})) == "end"

    def test_route_after_plan_executes_direct_handoff(self, monkeypatch):
        monkeypatch.setenv("PLAN_APPROVAL_ENABLED", "true")
        state = cast(PlannerState, {"subtasks": [{"status": "pending"}]})
        assert _route_after_plan(state) == "execute"

    def test_route_after_plan_skips_approval_on_retry(self, monkeypatch):
        monkeypatch.setenv("PLAN_APPROVAL_ENABLED", "true")
        state = cast(
            PlannerState,
            {"subtasks": [{"status": "pending"}, {"status": "pending"}], "retry": True},
        )
        assert _route_after_plan(state) == "execute"

    def test_route_after_plan_skips_approval_when_awaiting_input(self, monkeypatch):
        monkeypatch.setenv("PLAN_APPROVAL_ENABLED", "true")
        state = cast(
            PlannerState,
            {"subtasks": [{"status": "in_progress"}, {"status": "pending"}], "awaiting_input": True},
        )
        assert _route_after_plan(state) == "execute"

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(None, False), ("false", False), ("true", True), ("TRUE", True)],
    )
    def test_plan_approval_enabled(self, monkeypatch, value, expected):
        if value is None:
            monkeypatch.delenv("PLAN_APPROVAL_ENABLED", raising=False)
        else:
            monkeypatch.setenv("PLAN_APPROVAL_ENABLED", value)
        assert _plan_approval_enabled() is expected

    @pytest.mark.parametrize(
        ("state", "expected"),
        [
            ({"cancelled": True, "feedback": []}, "end"),
            ({"cancelled": False, "feedback": ["split the second step"]}, "plan"),
            ({"cancelled": False, "feedback": []}, "execute"),
        ],
    )
    def test_route_after_approval(self, state, expected):
        assert _route_after_approval(cast(PlannerState, state)) == expected

    def test_direct_handoff_requires_exactly_one_subtask(self):
        assert not _is_direct_handoff([])
        assert _is_direct_handoff([{"status": "pending"}])
        assert not _is_direct_handoff([{"status": "pending"}, {"status": "pending"}])

    def test_next_subtask_index_prefers_in_progress_over_pending(self):
        subtasks = [{"status": "completed"}, {"status": "pending"}, {"status": "in_progress"}]
        assert _next_subtask_index(subtasks) == 2

    def test_next_subtask_index_returns_first_pending(self):
        subtasks = [{"status": "completed"}, {"status": "pending"}, {"status": "pending"}]
        assert _next_subtask_index(subtasks) == 1

    def test_next_subtask_index_raises_when_nothing_to_run(self):
        with pytest.raises(ValueError):
            _next_subtask_index([{"status": "completed"}, {"status": "failed"}])

    @pytest.mark.parametrize(
        ("statuses", "expected"),
        [
            (["pending", "pending"], "pending"),
            (["completed", "in_progress"], "in_progress"),
            (["completed", "pending"], "in_progress"),
            (["completed", "completed"], "completed"),
            (["completed", "failed", "pending"], "failed"),
            (["completed", "cancelled", "pending"], "cancelled"),
        ],
    )
    def test_plan_status_is_derived_from_subtasks(self, statuses, expected):
        assert _plan_status([{"status": s} for s in statuses]) == expected


class TestRetryHelpers:
    SUBTASKS = [
        {"task": "one", "agent": "a", "status": "completed"},
        {"task": "two", "agent": "b", "status": "failed", "actions": FAILURE_ACTIONS},
        {"task": "three", "agent": "a", "status": "pending"},
    ]

    @pytest.mark.parametrize("helper", [_retry_failed_subtasks, _retry_all_subtasks])
    def test_returns_none_without_previous_plan(self, helper):
        assert helper(cast(PlannerState, {"subtasks": []})) is None
        assert helper(cast(PlannerState, {})) is None

    def test_retry_failed_subtasks_resets_only_failed(self):
        plan = _retry_failed_subtasks(cast(PlannerState, {"subtasks": self.SUBTASKS}))

        assert plan is not None
        assert [st.status for st in plan.subtasks] == ["completed", "pending", "pending"]
        assert [st.task for st in plan.subtasks] == ["one", "two", "three"]

    def test_retry_all_subtasks_resets_every_subtask(self):
        plan = _retry_all_subtasks(cast(PlannerState, {"subtasks": self.SUBTASKS}))

        assert plan is not None
        assert [st.status for st in plan.subtasks] == ["pending", "pending", "pending"]
        assert [st.agent for st in plan.subtasks] == ["a", "b", "a"]


class TestMessageStateHelpers:
    def test_cancelled_tool_message_checks_most_recent_tool_message(self):
        cancelled = ToolMessage(content=INTERRUPT_CANCEL_MESSAGE, tool_call_id="cancel")

        assert _cancelled_tool_message({"messages": [AIMessage(content="ignored"), cancelled]}) is cancelled
        assert _cancelled_tool_message({"messages": [AIMessage(content=INTERRUPT_CANCEL_MESSAGE)]}) is None

    def test_last_user_request_skips_non_human_messages(self):
        state = cast(
            PlannerState,
            {
                "messages": [
                    HumanMessage(content="first request"),
                    AIMessage(content="answer"),
                    HumanMessage(content="latest request"),
                    AIMessage(content="later answer"),
                ]
            },
        )

        assert _last_user_request(state) == "latest request"

    def test_last_plan_failure_details_requires_adjacent_failure(self):
        failure = AIMessage(content=f"{PLAN_FAILED_PREFIX} could not run a step")
        request = HumanMessage(content="try again")

        adjacent = cast(PlannerState, {"messages": [failure, request]})
        non_adjacent = cast(
            PlannerState,
            {"messages": [failure, AIMessage(content="other"), request]},
        )

        assert _last_plan_failure_details(adjacent) == failure.content
        assert _last_plan_failure_details(non_adjacent) is None
        assert _last_plan_failure_details(cast(PlannerState, {"messages": [request]})) is None


class TestChildConfiguration:
    def test_build_child_config_namespaces_thread_and_drops_parent_callbacks(self):
        with patch(
            "app.services.agent.planner.subtasks.ensure_config",
            return_value={
                "configurable": {"thread_id": "parent", "request_id": "request", "unrelated": "dropped"},
                "callbacks": ["parent callback"],
            },
        ):
            config = _build_child_config("rancher")

        # Only the thread id (namespaced) and the request-scoped keys are propagated.
        assert config.get("configurable") == {
            "thread_id": "parent::planner::rancher",
            "request_id": "request",
        }
        assert config.get("callbacks") == []

    def test_build_child_config_flags_planner_subtask(self):
        with patch("app.services.agent.planner.subtasks.ensure_config", return_value=PARENT_CONFIG):
            config = _build_child_config("rancher", planner_subtask=True)

        assert config.get("configurable") == {
            "thread_id": "parent::planner::rancher",
            "planner_subtask": True,
        }

    def test_build_child_config_requires_parent_thread_id(self):
        with patch("app.services.agent.planner.subtasks.ensure_config", return_value={"configurable": {}}):
            with pytest.raises(ValueError, match="thread_id is required"):
                _build_child_config("rancher")


class TestHandleFailureActions:
    @pytest.mark.asyncio
    async def test_request_details_asks_llm_about_failure(self):
        reply = AIMessage(content="more details")
        llm = _mock_llm(response=reply)

        update = await _handle_failure_actions(REQUEST_FAILURE_DETAILS.upper(), "PLAN FAILED: boom", llm)

        assert update is not None
        assert update["messages"] == [reply]
        assert update["cancelled"] is False
        assert update["subtasks"] == []
        assert "PLAN FAILED: boom" in llm.ainvoke.call_args.kwargs["input"]

    @pytest.mark.asyncio
    async def test_cancel_ends_plan(self):
        llm = _mock_llm()

        update = await _handle_failure_actions(CANCEL_PLAN_REQUEST, "PLAN FAILED: boom", llm)

        assert update is not None
        assert update["cancelled"] is True
        assert update["subtasks"] == []
        assert update["messages"][0].content == PLAN_CANCELLED_REPLY
        llm.ainvoke.assert_not_called()

    @pytest.mark.asyncio
    async def test_other_requests_are_not_handled(self):
        llm = _mock_llm()

        assert await _handle_failure_actions("do something else", "PLAN FAILED: boom", llm) is None
        llm.ainvoke.assert_not_called()


class TestCreatePlan:
    FAILED_STATE_SUBTASKS = [
        {"task": "one", "agent": "a", "status": "completed"},
        {"task": "two", "agent": "b", "status": "failed"},
    ]

    @staticmethod
    def _state(request: str, subtasks: list[dict] | None = None) -> PlannerState:
        return cast(
            PlannerState,
            {"messages": [HumanMessage(content=request)], "subtasks": subtasks or []},
        )

    @staticmethod
    def _human_prompt(llm: MagicMock) -> str:
        messages = llm.with_structured_output.return_value.ainvoke.call_args.args[0]
        return messages[1].content

    @pytest.mark.asyncio
    async def test_returns_parsed_plan(self):
        expected = Plan(subtasks=[SubTask(task="List clusters", agent="rancher")])
        llm = _mock_llm(structured_response={"raw": None, "parsed": expected})

        plan, retry = await _create_plan(llm, "- rancher: desc", self._state("list clusters"))

        assert plan == expected
        assert retry is False
        assert self._human_prompt(llm) == "list clusters"
        system = llm.with_structured_output.return_value.ainvoke.call_args.args[0][0]
        assert "- rancher: desc" in system.content

    @pytest.mark.asyncio
    async def test_recovers_plan_from_raw_message(self):
        raw = AIMessage(content='{"subtasks":[{"task":"List clusters","agent":"rancher"}]}')
        llm = _mock_llm(structured_response={"raw": raw, "parsed": None})

        plan, retry = await _create_plan(llm, "", self._state("list clusters"))

        assert plan == Plan(subtasks=[SubTask(task="List clusters", agent="rancher")])
        assert retry is False

    @pytest.mark.asyncio
    async def test_returns_none_when_llm_output_is_unparsable(self):
        llm = _mock_llm()
        llm.with_structured_output.return_value.ainvoke.side_effect = OutputParserException("bad output")

        assert await _create_plan(llm, "", self._state("list clusters")) == (None, False)

    @pytest.mark.asyncio
    async def test_propagates_llm_errors(self):
        llm = _mock_llm()
        llm.with_structured_output.return_value.ainvoke.side_effect = RuntimeError("invalid token")

        with pytest.raises(RuntimeError, match="invalid token"):
            await _create_plan(llm, "", self._state("list clusters"))

    @pytest.mark.asyncio
    async def test_returns_none_when_nothing_is_parseable(self):
        llm = _mock_llm(structured_response={"raw": AIMessage(content="no plan"), "parsed": None})

        assert await _create_plan(llm, "", self._state("list clusters")) == (None, False)

    @pytest.mark.asyncio
    async def test_includes_feedback_in_prompt(self):
        expected = Plan(subtasks=[SubTask(task="t", agent="a")])
        llm = _mock_llm(structured_response={"raw": None, "parsed": expected})

        await _create_plan(llm, "", self._state("list clusters"), feedback=["first", "second"])

        prompt = self._human_prompt(llm)
        assert prompt.startswith("New user message:\nlist clusters")
        assert prompt.index("- first") < prompt.index("- second")
        assert "previous plan attempt failed" not in prompt

    @pytest.mark.asyncio
    async def test_includes_previous_plan_with_feedback(self):
        llm = _mock_llm(structured_response={"raw": None, "parsed": Plan(subtasks=[], cancel=True)})
        state = self._state("list clusters", [{"task": "old step", "agent": "a", "status": "pending"}])

        plan, _ = await _create_plan(llm, "", state, feedback=["stop"])

        assert plan is not None and plan.cancel is True
        assert "old step" in self._human_prompt(llm)

    @pytest.mark.asyncio
    async def test_includes_previous_failure_in_prompt(self):
        expected = Plan(subtasks=[SubTask(task="t", agent="a")])
        llm = _mock_llm(structured_response={"raw": None, "parsed": expected})

        await _create_plan(
            llm, "", self._state("use namespace foo"), previous_plan_failure_message="PLAN FAILED: boom"
        )

        prompt = self._human_prompt(llm)
        assert prompt.startswith("New user message:\nuse namespace foo")
        assert "PLAN FAILED: boom" in prompt

    @pytest.mark.asyncio
    async def test_retry_quick_action_reuses_plan_without_llm(self):
        llm = _mock_llm()
        state = self._state(RETRY_SUBTASK_REQUEST.lower(), self.FAILED_STATE_SUBTASKS)

        plan, retry = await _create_plan(llm, "", state, previous_plan_failure_message="PLAN FAILED: x")

        assert retry is True
        assert plan is not None
        assert [st.status for st in plan.subtasks] == ["completed", "pending"]
        llm.with_structured_output.assert_not_called()

    @pytest.mark.asyncio
    async def test_restart_quick_action_resets_plan_without_llm(self):
        llm = _mock_llm()
        state = self._state(RESTART_PLAN_REQUEST, self.FAILED_STATE_SUBTASKS)

        plan, retry = await _create_plan(llm, "", state, previous_plan_failure_message="PLAN FAILED: x")

        assert retry is True
        assert plan is not None
        assert [st.status for st in plan.subtasks] == ["pending", "pending"]
        llm.with_structured_output.assert_not_called()

    @pytest.mark.asyncio
    async def test_retry_quick_action_matches_with_appended_parameters(self):
        llm = _mock_llm()
        request = (
            RETRY_SUBTASK_REQUEST
            + "\n\n  Use the following parameters to populate tool calls when appropriate. \n"
            "Only include parameters relevant to the user's request (e.g., omit namespace for "
            "cluster-wide operations). \nParameters (separated by ;): \n cluster:local;"
        )
        state = self._state(request, self.FAILED_STATE_SUBTASKS)

        plan, retry = await _create_plan(llm, "", state, previous_plan_failure_message="PLAN FAILED: x")

        assert retry is True
        assert plan is not None
        assert [st.status for st in plan.subtasks] == ["completed", "pending"]
        llm.with_structured_output.assert_not_called()

    @pytest.mark.asyncio
    async def test_free_form_request_starting_with_quick_action_is_not_a_quick_action(self):
        expected = Plan(subtasks=[SubTask(task="t", agent="a")])
        llm = _mock_llm(expected)
        request = RETRY_SUBTASK_REQUEST + " for namespace foo"
        state = self._state(request, self.FAILED_STATE_SUBTASKS)

        plan, retry = await _create_plan(llm, "", state, previous_plan_failure_message="PLAN FAILED: x")

        assert retry is False
        llm.with_structured_output.assert_called_once()

    @pytest.mark.asyncio
    async def test_quick_actions_are_ignored_without_previous_failure(self):
        expected = Plan(subtasks=[SubTask(task="t", agent="a")])
        llm = _mock_llm(structured_response={"raw": None, "parsed": expected})
        state = self._state(RETRY_SUBTASK_REQUEST, self.FAILED_STATE_SUBTASKS)

        plan, retry = await _create_plan(llm, "", state)

        assert plan == expected
        assert retry is False


class TestEvaluateSubtask:
    @pytest.mark.asyncio
    async def test_empty_response_fails_without_llm_call(self):
        llm = _mock_llm()

        assert await _evaluate_subtask(llm, "task", "   ") == "failed"
        llm.ainvoke.assert_not_called()

    @pytest.mark.parametrize(
        ("answer", "expected"),
        [
            ("yes", "completed"),
            ("Yes.", "completed"),
            ("no", "failed"),
            ("No, it did not.", "failed"),
            ("input", "needs_input"),
            ("Input.", "needs_input"),
        ],
    )
    @pytest.mark.asyncio
    async def test_interprets_llm_answer(self, answer, expected):
        llm = _mock_llm(response=AIMessage(content=answer))

        assert await _evaluate_subtask(llm, "list clusters", "Here are the clusters") == expected
        prompt = llm.ainvoke.call_args.args[0][1].content
        assert "list clusters" in prompt
        assert "Here are the clusters" in prompt

    @pytest.mark.asyncio
    async def test_previous_results_are_context_not_task(self):
        llm = _mock_llm(response=AIMessage(content="yes"))
        previous = ["Task: list pods\nAgent: rancher\nResult: pod-a, pod-b"]

        assert await _evaluate_subtask(llm, "describe pod-a", "pod-a is running", previous) == "completed"
        prompt = llm.ainvoke.call_args.args[0][1].content
        context, task_section = prompt.split("Subtask to evaluate:")
        assert "Context: results of previous subtasks" in context
        assert "pod-a, pod-b" in context
        assert "pod-a, pod-b" not in task_section
        assert "describe pod-a" in task_section

    @pytest.mark.asyncio
    async def test_assumes_completed_when_evaluation_fails(self):
        llm = _mock_llm()
        llm.ainvoke.side_effect = RuntimeError("unavailable")

        assert await _evaluate_subtask(llm, "task", "response") == "completed"


class TestRunPendingSubtask:
    @pytest.fixture(autouse=True)
    def parent_config(self):
        with patch("app.services.agent.planner.subtasks.ensure_config", return_value=PARENT_CONFIG):
            yield

    @pytest.fixture
    def dispatch(self):
        with patch("app.services.agent.planner.subtasks.dispatch_custom_event") as dispatch:
            yield dispatch

    @staticmethod
    def _plan(*agents: str) -> list[dict]:
        return [{"task": f"task {i}", "agent": agent, "status": "pending"} for i, agent in enumerate(agents)]

    @pytest.mark.asyncio
    async def test_completes_subtask_and_records_result(self, dispatch):
        child = _mock_child("rancher", {"messages": [AIMessage(content="done")]})
        subtasks = self._plan("rancher", "rancher")
        results = ["Task: earlier"]
        llm = _mock_llm(response=AIMessage(content="yes"))

        outcome = await _run_pending_subtask(
            llm, {"rancher": child}, subtasks, results, _AgentCallCounter(), emit_plan=True
        )

        assert outcome == "done"
        assert subtasks[0]["status"] == "completed"
        assert subtasks[1]["status"] == "pending"
        assert results[-1] == "Task: task 0\nAgent: rancher\nResult: done"
        sent = child.agent.ainvoke.call_args.args[0]["messages"][0].content
        assert "Task: earlier" in sent and "task 0" in sent
        config = child.agent.ainvoke.call_args.kwargs["config"]
        assert config["configurable"]["planner_subtask"] is True
        # The in-progress plan is emitted before the child runs.
        assert dispatch.call_args_list[0].args[0] == "planner-plan-created"

    @pytest.mark.asyncio
    async def test_direct_handoff_does_not_flag_subtask_or_emit_plan(self, dispatch):
        child = _mock_child("rancher", {"messages": [AIMessage(content="done")]})
        llm = _mock_llm(response=AIMessage(content="yes"))

        outcome = await _run_pending_subtask(
            llm, {"rancher": child}, self._plan("rancher"), [], _AgentCallCounter(), emit_plan=False
        )

        assert outcome == "done"
        config = child.agent.ainvoke.call_args.kwargs["config"]
        assert "planner_subtask" not in config["configurable"]
        dispatch.assert_not_called()

    @pytest.mark.asyncio
    async def test_unknown_agent_fails_plan(self, dispatch):
        subtasks = self._plan("missing", "rancher")

        outcome = await _run_pending_subtask(
            _mock_llm(), {}, subtasks, [], _AgentCallCounter(), emit_plan=True
        )

        assert isinstance(outcome, dict)
        assert outcome["cancelled"] is True
        assert subtasks[0]["status"] == "failed"
        assert "No agent named 'missing'" in outcome["messages"][0].content

    @pytest.mark.asyncio
    async def test_child_error_fails_multi_subtask_plan(self, dispatch):
        child = _mock_child("rancher")
        child.agent.ainvoke.side_effect = RuntimeError("boom")
        subtasks = self._plan("rancher", "rancher")

        outcome = await _run_pending_subtask(
            _mock_llm(), {"rancher": child}, subtasks, [], _AgentCallCounter(), emit_plan=True
        )

        assert isinstance(outcome, dict)
        assert outcome["cancelled"] is True
        assert subtasks[0]["status"] == "failed"
        assert "boom" in outcome["messages"][0].content

    @pytest.mark.asyncio
    async def test_child_error_propagates_on_direct_handoff(self, dispatch):
        child = _mock_child("rancher")
        child.agent.ainvoke.side_effect = RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            await _run_pending_subtask(
                _mock_llm(), {"rancher": child}, self._plan("rancher"), [], _AgentCallCounter(), emit_plan=False
            )

    @pytest.mark.asyncio
    async def test_new_child_interrupt_leaves_subtask_in_progress(self, dispatch):
        child = _mock_child("rancher", {"messages": []}, interrupts_after=[SimpleNamespace(value="confirm?")])
        subtasks = self._plan("rancher", "rancher")
        llm = _mock_llm()

        outcome = await _run_pending_subtask(
            llm, {"rancher": child}, subtasks, [], _AgentCallCounter(), emit_plan=True
        )

        assert outcome == {"subtasks": subtasks, "results": []}
        assert subtasks[0]["status"] == "in_progress"
        llm.ainvoke.assert_not_called()

    @pytest.mark.asyncio
    async def test_resumes_paused_child_with_user_response(self, dispatch):
        child = _mock_child("rancher", {"messages": [AIMessage(content="done")]})
        child.agent.aget_state.side_effect = [
            SimpleNamespace(interrupts=[SimpleNamespace(value="confirm?")]),
            SimpleNamespace(interrupts=[]),
        ]
        subtasks = self._plan("rancher", "rancher")
        subtasks[0]["status"] = "in_progress"
        llm = _mock_llm(response=AIMessage(content="yes"))

        with patch("langgraph.types.interrupt", return_value="yes") as interrupt:
            outcome = await _run_pending_subtask(
                llm, {"rancher": child}, subtasks, [], _AgentCallCounter(), emit_plan=True
            )

        interrupt.assert_called_once_with("confirm?")
        assert child.agent.ainvoke.call_args.args[0].resume == "yes"
        assert outcome == "done"
        assert subtasks[0]["status"] == "completed"

    @pytest.mark.asyncio
    async def test_declined_confirmation_cancels_plan(self, dispatch):
        cancelled = {"messages": [ToolMessage(content=INTERRUPT_CANCEL_MESSAGE, tool_call_id="c")]}
        child = _mock_child("rancher", cancelled)
        child.agent.aget_state.side_effect = [SimpleNamespace(interrupts=[SimpleNamespace(value="confirm?")])]
        subtasks = self._plan("rancher", "rancher")
        subtasks[0]["status"] = "in_progress"

        with patch("langgraph.types.interrupt", return_value="no"):
            outcome = await _run_pending_subtask(
                _mock_llm(), {"rancher": child}, subtasks, [], _AgentCallCounter(), emit_plan=True
            )

        assert isinstance(outcome, dict)
        assert outcome["cancelled"] is True
        assert outcome["messages"][0].content.startswith(PLAN_CANCELLED_PREFIX)
        assert "task 0" in outcome["messages"][0].content
        assert subtasks[0]["status"] == "cancelled"
        assert subtasks[0]["actions"] == [RETRY_SUBTASK_REQUEST, RESTART_PLAN_REQUEST]
        dispatch.assert_called_once()
        assert outcome["messages_history"][0].content == "Plan was canceled."

    @pytest.mark.asyncio
    async def test_declined_confirmation_in_direct_handoff_records_confirmation(self, dispatch):
        """A single-subtask plan stores the declined confirmation in the history, not a plan cancellation."""
        cancel_message = ToolMessage(
            content=INTERRUPT_CANCEL_MESSAGE,
            tool_call_id="c",
            additional_kwargs={"interrupt_message": "<confirmation-response>{}</confirmation-response>", "confirmation": False},
        )
        child = _mock_child("rancher", {"messages": [cancel_message]})
        child.agent.aget_state.side_effect = [SimpleNamespace(interrupts=[SimpleNamespace(value="confirm?")])]
        subtasks = self._plan("rancher")
        subtasks[0]["status"] = "in_progress"

        with patch("langgraph.types.interrupt", return_value="no"):
            outcome = await _run_pending_subtask(
                _mock_llm(), {"rancher": child}, subtasks, [], _AgentCallCounter(), emit_plan=False
            )

        assert outcome["cancelled"] is True
        [history_message] = outcome["messages_history"]
        assert isinstance(history_message, ToolMessage)
        assert history_message.additional_kwargs["interrupt_message"] == "<confirmation-response>{}</confirmation-response>"
        assert history_message.additional_kwargs["confirmation"] is False
        dispatch.assert_not_called()

    @pytest.mark.asyncio
    async def test_child_error_during_resume_fails_plan(self, dispatch):
        child = _mock_child("rancher")
        child.agent.ainvoke.side_effect = RuntimeError("resume failed")
        child.agent.aget_state.side_effect = [SimpleNamespace(interrupts=[SimpleNamespace(value="confirm?")])]
        subtasks = self._plan("rancher", "rancher")
        subtasks[0]["status"] = "in_progress"

        with patch("langgraph.types.interrupt", return_value="yes"):
            outcome = await _run_pending_subtask(
                _mock_llm(), {"rancher": child}, subtasks, [], _AgentCallCounter(), emit_plan=True
            )

        assert isinstance(outcome, dict)
        assert subtasks[0]["status"] == "failed"
        assert "resume failed" in outcome["messages"][0].content

    @pytest.mark.asyncio
    async def test_incomplete_subtask_fails_plan(self, dispatch):
        child = _mock_child("rancher", {"messages": [AIMessage(content="I need a cluster name")]})
        subtasks = self._plan("rancher", "rancher")
        results: list[str] = []

        outcome = await _run_pending_subtask(
            _mock_llm(response=AIMessage(content="no")),
            {"rancher": child}, subtasks, results, _AgentCallCounter(), emit_plan=True,
        )

        assert isinstance(outcome, dict)
        assert outcome["cancelled"] is True
        assert subtasks[0]["status"] == "failed"
        assert results == []
        assert "did not complete the task" in outcome["messages"][0].content
        assert "I need a cluster name" in outcome["messages"][0].content

    @pytest.mark.asyncio
    async def test_child_asking_for_input_pauses_plan(self, dispatch):
        question = "What is the name of the namespace?"
        child = _mock_child("rancher", {"messages": [AIMessage(content=question)]})
        subtasks = self._plan("rancher", "rancher")
        results: list[str] = []

        outcome = await _run_pending_subtask(
            _mock_llm(response=AIMessage(content="input")),
            {"rancher": child}, subtasks, results, _AgentCallCounter(), emit_plan=True,
        )

        assert isinstance(outcome, dict)
        assert outcome["awaiting_input"] is True
        assert "cancelled" not in outcome
        assert outcome["messages"][0].content == question
        assert subtasks[0]["status"] == "in_progress"
        assert "actions" not in subtasks[0]
        assert results == []
        # The in-progress plan, then the same plan flagged as waiting for the user.
        assert dispatch.call_count == 2
        name, payload = dispatch.call_args.args
        assert name == "planner-plan-awaiting-input"
        plan = json.loads(payload.removeprefix("<plan>").removesuffix("</plan>"))
        assert plan["awaitingInput"] is True
        assert plan["tasks"][0]["status"] == "in_progress"

    @pytest.mark.asyncio
    async def test_forwards_user_reply_to_waiting_child(self, dispatch):
        child = _mock_child("rancher", {"messages": [AIMessage(content="Namespace test-ns created")]})
        subtasks = self._plan("rancher", "rancher")
        subtasks[0]["status"] = "in_progress"
        results: list[str] = []

        outcome = await _run_pending_subtask(
            _mock_llm(response=AIMessage(content="yes")),
            {"rancher": child}, subtasks, results, _AgentCallCounter(), emit_plan=True,
            user_reply="test-ns",
        )

        assert outcome == "Namespace test-ns created"
        sent = child.agent.ainvoke.call_args.args[0]["messages"]
        assert len(sent) == 1 and sent[0].content == "test-ns"
        assert subtasks[0]["status"] == "completed"
        assert results == ["Task: task 0\nAgent: rancher\nResult: Namespace test-ns created"]
        # The subtask was already shown as in progress, so it is not emitted again.
        dispatch.assert_not_called()

    @pytest.mark.asyncio
    async def test_direct_handoff_child_asking_for_input_pauses(self, dispatch):
        child = _mock_child("rancher", {"messages": [AIMessage(content="Which cluster?")]})
        subtasks = self._plan("rancher")

        outcome = await _run_pending_subtask(
            _mock_llm(response=AIMessage(content="input")),
            {"rancher": child}, subtasks, [], _AgentCallCounter(), emit_plan=False,
        )

        assert isinstance(outcome, dict)
        assert outcome["awaiting_input"] is True
        assert subtasks[0]["status"] == "in_progress"
        dispatch.assert_not_called()

    @pytest.mark.asyncio
    async def test_recommends_agent_after_five_consecutive_subtasks(self, dispatch):
        counter = _AgentCallCounter()
        counter.record("rancher")
        counter.count = 4
        child = _mock_child("rancher", {"messages": [AIMessage(content="done")]})

        await _run_pending_subtask(
            _mock_llm(response=AIMessage(content="yes")),
            {"rancher": child}, self._plan("rancher", "rancher"), [], counter, emit_plan=False,
        )

        dispatch.assert_called_once()
        event_name, payload = dispatch.call_args.args
        assert event_name == "subagent_choice_event"
        assert '"recommended": "rancher"' in payload
        assert counter.count == 0


class TestAwaitingUserInput:
    """End-to-end planner graph runs where a child asks the user for more information."""

    @staticmethod
    def _graph(plan: Plan, evaluations: list[str], child_replies: list[str]):
        llm = _mock_llm(
            structured_response={"raw": None, "parsed": plan, "parsing_error": None},
        )
        llm.ainvoke.side_effect = [AIMessage(content=answer) for answer in evaluations]
        config = MagicMock()
        config.name = "rancher"
        config.description = "Rancher agent"
        agent = MagicMock()
        agent.ainvoke = AsyncMock(
            side_effect=[{"messages": [AIMessage(content=reply)]} for reply in child_replies]
        )
        agent.aget_state = AsyncMock(return_value=SimpleNamespace(interrupts=[]))
        graph = create_planner_agent(llm, [ChildAgent(config=config, agent=agent)], InMemorySaver())
        return graph, llm, agent

    @pytest.mark.asyncio
    async def test_direct_handoff_resumes_child_with_user_answer(self):
        plan = Plan(subtasks=[SubTask(task="Create a namespace.", agent="rancher")])
        graph, llm, agent = self._graph(
            plan, evaluations=["input", "yes"], child_replies=["What is the name?", "Namespace test-ns created"]
        )
        config = {"configurable": {"thread_id": "t"}}

        state = await graph.ainvoke({"messages": [HumanMessage(content="create a namespace")]}, config)

        assert state["awaiting_input"] is True
        assert state["subtasks"][0]["status"] == "in_progress"
        assert state["messages"][-1].content == "What is the name?"

        state = await graph.ainvoke({"messages": [HumanMessage(content="test-ns")]}, config)

        assert state["awaiting_input"] is False
        assert state["subtasks"][0]["status"] == "completed"
        assert state["messages"][-1].content == "Namespace test-ns created"
        # The answer is forwarded to the child instead of generating a new plan.
        llm.with_structured_output.return_value.ainvoke.assert_awaited_once()
        assert agent.ainvoke.call_args.args[0]["messages"][0].content == "test-ns"

    @pytest.mark.asyncio
    async def test_plan_continues_with_next_subtask_after_user_answer(self, monkeypatch):
        monkeypatch.setenv("PLAN_APPROVAL_ENABLED", "false")
        plan = Plan(
            subtasks=[
                SubTask(task="Create a namespace.", agent="rancher"),
                SubTask(task="Create a pod in the namespace.", agent="rancher"),
            ]
        )
        graph, llm, agent = self._graph(
            plan,
            evaluations=["input", "yes", "input"],
            child_replies=["What is the name?", "Namespace test-ns created", "Which image?"],
        )
        config = {"configurable": {"thread_id": "t"}}

        with patch("app.services.agent.planner.subtasks.dispatch_custom_event"):
            state = await graph.ainvoke(
                {"messages": [HumanMessage(content="create a namespace and a pod")]}, config
            )

            assert state["awaiting_input"] is True
            assert [st["status"] for st in state["subtasks"]] == ["in_progress", "pending"]
            assert state["results"] == []

            state = await graph.ainvoke({"messages": [HumanMessage(content="test-ns")]}, config)

        # The first subtask completes with the user's answer, then the second one runs
        # and pauses on its own question.
        assert state["awaiting_input"] is True
        assert [st["status"] for st in state["subtasks"]] == ["completed", "in_progress"]
        assert state["results"] == [
            "Task: Create a namespace.\nAgent: rancher\nResult: Namespace test-ns created"
        ]
        sent = [call.args[0]["messages"][0].content for call in agent.ainvoke.call_args_list]
        assert sent[1] == "test-ns"
        assert "Namespace test-ns created" in sent[2]
        assert "Create a pod in the namespace." in sent[2]
        llm.with_structured_output.return_value.ainvoke.assert_awaited_once()


class TestPlanFeedback:
    """End-to-end planner graph runs where the user gives feedback on the plan."""

    INITIAL = Plan(subtasks=[SubTask(task="one", agent="rancher"), SubTask(task="two", agent="rancher")])

    @staticmethod
    def _graph(*plans: Plan):
        llm = _mock_llm()
        llm.with_structured_output.return_value.ainvoke.side_effect = [
            {"raw": None, "parsed": plan, "parsing_error": None} for plan in plans
        ]
        config = MagicMock()
        config.name = "rancher"
        config.description = "Rancher agent"
        child = ChildAgent(config=config, agent=MagicMock())
        return create_planner_agent(llm, [child], InMemorySaver())

    @pytest.mark.asyncio
    async def test_sends_changes_without_storing_them(self, monkeypatch):
        monkeypatch.setenv("PLAN_APPROVAL_ENABLED", "true")
        revised = Plan(
            subtasks=[SubTask(task="one", agent="rancher"), SubTask(task="three", agent="rancher")],
            changes="Replaced step two with step three.",
        )
        graph = self._graph(self.INITIAL, revised)
        config = {"configurable": {"thread_id": "t"}}

        with patch("app.services.agent.planner.agent.dispatch_custom_event") as dispatch:
            await graph.ainvoke({"messages": [HumanMessage(content="do it")]}, config)
            await graph.ainvoke(Command(resume="use step three"), config)

        dispatch.assert_called_once_with("planner-plan-changes", "Replaced step two with step three.")
        state = (await graph.aget_state(config)).values
        assert [st["task"] for st in state["subtasks"]] == ["one", "three"]
        stored = [m.content for m in state["messages"] + state["messages_history"]]
        assert revised.changes not in stored

    @pytest.mark.asyncio
    async def test_cancel_request_in_feedback_cancels_plan(self, monkeypatch):
        monkeypatch.setenv("PLAN_APPROVAL_ENABLED", "true")
        graph = self._graph(self.INITIAL, Plan(subtasks=[], cancel=True))
        config = {"configurable": {"thread_id": "t"}}

        with patch("app.services.agent.planner.agent.dispatch_custom_event") as dispatch:
            await graph.ainvoke({"messages": [HumanMessage(content="do it")]}, config)
            state = await graph.ainvoke(Command(resume="stop the plan"), config)

        assert state["cancelled"] is True
        assert state["subtasks"] == []
        event_name, payload = dispatch.call_args.args
        assert event_name == "planner-plan-created"
        assert json.loads(payload.removeprefix("<plan>").removesuffix("</plan>"))["status"] == "cancelled"
        assert (await graph.aget_state(config)).interrupts == ()

    @pytest.mark.asyncio
    async def test_empty_plan_in_feedback_cancels_plan(self, monkeypatch):
        monkeypatch.setenv("PLAN_APPROVAL_ENABLED", "true")
        graph = self._graph(self.INITIAL, Plan(subtasks=[]))
        config = {"configurable": {"thread_id": "t"}}

        with patch("app.services.agent.planner.agent.dispatch_custom_event") as dispatch:
            await graph.ainvoke({"messages": [HumanMessage(content="do it")]}, config)
            state = await graph.ainvoke(Command(resume="stop"), config)

        assert state["cancelled"] is True
        assert state["subtasks"] == []
        event_name, payload = dispatch.call_args.args
        assert event_name == "planner-plan-created"
        assert json.loads(payload.removeprefix("<plan>").removesuffix("</plan>"))["status"] == "cancelled"
        assert PLAN_FAILED_REPLY not in [m.content for m in state["messages"]]


class TestStoppedPlanEvent:
    def _payload(self, event):
        return json.loads(event[len("<plan>"):-len("</plan>")])

    def test_unfinished_subtasks_are_cancelled(self):
        subtasks = [
            {"task": "a", "status": "completed", "agent": "rancher"},
            {"task": "b", "status": "in_progress", "agent": "fleet"},
            {"task": "c", "status": "pending", "agent": "rancher"},
        ]

        payload = self._payload(format_stopped_plan_event(subtasks))

        assert payload["status"] == "cancelled"
        assert payload["approval"] is False
        # Subtasks keep their original status when plan is cancelled
        assert [t["status"] for t in payload["tasks"]] == ["completed", "in_progress", "pending"]
        # The planner state is not mutated.
        assert subtasks[1]["status"] == "in_progress"

    def test_global_status_is_cancelled_even_with_a_failed_subtask(self):
        subtasks = [
            {"task": "a", "status": "failed", "agent": "rancher"},
            {"task": "b", "status": "pending", "agent": "fleet"},
        ]

        payload = self._payload(format_stopped_plan_event(subtasks))

        assert payload["status"] == "cancelled"
        # Subtasks keep their original status when plan is cancelled
        assert [t["status"] for t in payload["tasks"]] == ["failed", "pending"]

    @pytest.mark.parametrize("subtasks", [
        None,
        [],
        [{"task": "a", "status": "in_progress", "agent": "rancher"}],
        [
            {"task": "a", "status": "completed", "agent": "rancher"},
            {"task": "b", "status": "completed", "agent": "fleet"},
        ],
    ])
    def test_nothing_to_report(self, subtasks):
        assert format_stopped_plan_event(subtasks) is None


# ============================================================================
# Skills
# ============================================================================

class TestPlannerSkills:
    @staticmethod
    def _skill(name, scope="supervisor", body="1) ask rancher\n2) ask fleet"):
        from app.services.agent.skills import Skill
        return Skill(name=name, description=f"{name} description", body=body, scope=scope)

    @staticmethod
    def _state(request, **extra):
        return cast(PlannerState, {"messages": [HumanMessage(content=request)], "subtasks": [], **extra})

    @staticmethod
    def _systems(llm):
        """System prompts of every planning call, in order."""
        return [c.args[0][0].content for c in llm.with_structured_output.return_value.ainvoke.call_args_list]

    def test_format_skills_catalog_empty_without_skills(self):
        from app.services.agent.planner.agent import _format_skills_catalog

        assert _format_skills_catalog([]) == ""

    def test_format_skills_catalog_lists_names_and_descriptions_only(self):
        from app.services.agent.planner.agent import _format_skills_catalog

        text = _format_skills_catalog([self._skill("fix-cves")])

        assert "- fix-cves: fix-cves description" in text
        assert "ask rancher" not in text

    @pytest.mark.asyncio
    async def test_create_plan_without_skill_uses_a_single_call(self):
        expected = Plan(subtasks=[SubTask(task="List clusters", agent="rancher")])
        llm = _mock_llm(structured_response={"raw": None, "parsed": expected})

        plan, _ = await _create_plan(llm, "- rancher: d", self._state("list clusters"), skills_by_name={"fix-cves": self._skill("fix-cves")})

        assert plan == expected
        assert plan.skill is None
        assert llm.with_structured_output.return_value.ainvoke.await_count == 1
        assert "- fix-cves: fix-cves description" in self._systems(llm)[0]

    @pytest.mark.asyncio
    @patch("app.services.agent.planner.agent._dispatch_skill_loaded_event")
    async def test_create_plan_loads_requested_skill_and_plans_again(self, mock_event):
        expected = Plan(subtasks=[SubTask(task="Scan CVEs", agent="security")])
        llm = _mock_llm()
        llm.with_structured_output.return_value.ainvoke.side_effect = [
            {"raw": None, "parsed": Plan(skill="fix-cves")},
            {"raw": None, "parsed": expected},
        ]

        plan, _ = await _create_plan(llm, "- security: d", self._state("fix the CVEs"), skills_by_name={"fix-cves": self._skill("fix-cves")})

        assert plan.subtasks == expected.subtasks
        assert plan.skill == "fix-cves"
        mock_event.assert_called_once_with("fix-cves")
        first, second = self._systems(llm)
        assert "1) ask rancher" not in first
        assert "Procedure to follow (written by your administrators): fix-cves" in second
        assert "1) ask rancher\n2) ask fleet" in second
        # The catalog is not offered again once a skill is loaded.
        assert "- fix-cves: fix-cves description" not in second

    @pytest.mark.asyncio
    @patch("app.services.agent.planner.agent._dispatch_skill_loaded_event")
    async def test_create_plan_puts_skill_after_the_rules(self, _mock_event):
        llm = _mock_llm()
        llm.with_structured_output.return_value.ainvoke.side_effect = [
            {"raw": None, "parsed": Plan(skill="fix-cves")},
            {"raw": None, "parsed": Plan(subtasks=[SubTask(task="Scan CVEs", agent="security")])},
        ]

        await _create_plan(llm, "- security: d", self._state("fix the CVEs"), skills_by_name={"fix-cves": self._skill("fix-cves")})

        first, second = self._systems(llm)
        # The procedure must override the "simple request -> one subtask" rule, so it comes after it.
        assert second.index("Rules you MUST follow") < second.index("Procedure to follow")
        assert "Create one subtask per step of the procedure" in second
        assert first.index("Rules you MUST follow") < first.index("- fix-cves: fix-cves description")

    @pytest.mark.asyncio
    async def test_create_plan_plans_without_unknown_skill(self):
        expected = Plan(subtasks=[SubTask(task="Scan CVEs", agent="security")])
        llm = _mock_llm()
        llm.with_structured_output.return_value.ainvoke.side_effect = [
            {"raw": None, "parsed": Plan(skill="made-up")},
            {"raw": None, "parsed": expected},
        ]

        plan, _ = await _create_plan(llm, "", self._state("fix the CVEs"), skills_by_name={"fix-cves": self._skill("fix-cves")})

        assert plan.subtasks == expected.subtasks
        assert plan.skill is None
        assert "Procedures (written by your administrators)" not in self._systems(llm)[1]

    @pytest.mark.asyncio
    async def test_create_plan_reuses_skill_when_revising(self):
        expected = Plan(subtasks=[SubTask(task="Scan CVEs", agent="security")])
        llm = _mock_llm(structured_response={"raw": None, "parsed": expected})
        state = self._state("only critical ones", skill="fix-cves")

        plan, _ = await _create_plan(llm, "", state, feedback=["only critical ones"], skills_by_name={"fix-cves": self._skill("fix-cves")})

        assert plan.skill == "fix-cves"
        assert llm.with_structured_output.return_value.ainvoke.await_count == 1
        assert "1) ask rancher" in self._systems(llm)[0]

    @pytest.mark.asyncio
    async def test_create_plan_ignores_previous_skill_for_new_request(self):
        llm = _mock_llm(structured_response={"raw": None, "parsed": Plan(reply="Hi!")})

        plan, _ = await _create_plan(llm, "", self._state("hello", skill="fix-cves"), skills_by_name={"fix-cves": self._skill("fix-cves")})

        assert plan.skill is None
        assert "1) ask rancher" not in self._systems(llm)[0]

    @pytest.mark.asyncio
    async def test_retry_quick_action_keeps_skill(self):
        llm = _mock_llm()
        state = self._state(RETRY_SUBTASK_REQUEST, skill="fix-cves")
        state["subtasks"] = [{"task": "a", "agent": "security", "status": "failed"}]

        plan, retry = await _create_plan(llm, "", state, previous_plan_failure_message="PLAN FAILED: x", skills_by_name={"fix-cves": self._skill("fix-cves")})

        assert retry is True
        assert plan.skill == "fix-cves"
        llm.with_structured_output.assert_not_called()

    @pytest.mark.asyncio
    async def test_planner_prompt_lists_child_skills_and_procedures(self):
        llm = _mock_llm(structured_response={"raw": None, "parsed": Plan(reply="Hi!"), "parsing_error": None})
        config = MagicMock()
        config.name = "rancher"
        config.description = "Rancher agent"
        child = ChildAgent(config=config, agent=MagicMock(), skills=[self._skill("troubleshoot-crashloop", scope="agent")])
        graph = create_planner_agent(llm, [child], InMemorySaver(), [self._skill("upgrade-readiness")])

        await graph.ainvoke({"messages": [HumanMessage(content="hello")]}, {"configurable": {"thread_id": "t"}})

        system = llm.with_structured_output.return_value.ainvoke.call_args.args[0][0].content
        assert "- rancher: Rancher agent\n\nSkills:\n- troubleshoot-crashloop: troubleshoot-crashloop description" in system
        assert "- upgrade-readiness: upgrade-readiness description" in system
        # Skill bodies are only sent once the planner asks for a skill.
        assert "1) ask rancher" not in system
