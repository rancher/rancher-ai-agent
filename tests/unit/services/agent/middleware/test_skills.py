"""Unit tests for the skills middleware (SkillsMiddleware)."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.services.agent.middleware.skills import (
    LOAD_SKILL_TOOL_NAME,
    MAX_CATALOG_SKILLS,
    SkillsMiddleware,
    build_skills_catalog,
)
from app.services.agent.skills import Skill


def _skill(name="request-new-cluster", body="1. Open a PLAT ticket."):
    return Skill(name=name, description=f"{name} description", body=body)


def _request(system_message):
    return ModelRequest(model=MagicMock(), messages=[HumanMessage("hi")], system_message=system_message)


def _load_skill(middleware, name, state=None):
    tool = middleware.tools[0]
    runtime = SimpleNamespace(state=state or {}, tool_call_id="call-1")
    return tool.func(name=name, runtime=runtime)


# ============================================================================
# Catalog
# ============================================================================

def test_catalog_lists_skills_and_instruction():
    catalog = build_skills_catalog([_skill("a"), _skill("b")])

    assert "## Available skills" in catalog
    assert "- a: a description\n- b: b description" in catalog
    assert "call `load_skill`" in catalog


def test_catalog_is_capped():
    catalog = build_skills_catalog([_skill(f"s{i}") for i in range(MAX_CATALOG_SKILLS + 5)])

    assert f"- s{MAX_CATALOG_SKILLS - 1}:" in catalog
    assert f"- s{MAX_CATALOG_SKILLS}:" not in catalog


def test_wrap_model_call_appends_catalog_to_string_system_prompt():
    middleware = SkillsMiddleware([_skill()])
    handler = MagicMock(return_value="response")

    result = middleware.wrap_model_call(_request(SystemMessage("You are Liz.")), handler)

    assert result == "response"
    sent = handler.call_args.args[0].system_message.content
    assert sent.startswith("You are Liz.")
    assert "- request-new-cluster: request-new-cluster description" in sent


def test_wrap_model_call_appends_catalog_block_to_list_system_prompt():
    middleware = SkillsMiddleware([_skill()])
    handler = MagicMock()

    middleware.wrap_model_call(_request(SystemMessage([{"type": "text", "text": "You are Liz."}])), handler)

    blocks = handler.call_args.args[0].system_message.content
    assert blocks[0] == {"type": "text", "text": "You are Liz."}
    assert "## Available skills" in blocks[1]["text"]


def test_wrap_model_call_without_system_prompt():
    middleware = SkillsMiddleware([_skill()])
    handler = MagicMock()

    middleware.wrap_model_call(_request(None), handler)

    assert handler.call_args.args[0].system_message.content.startswith("## Available skills")


@pytest.mark.asyncio
async def test_awrap_model_call_appends_catalog():
    middleware = SkillsMiddleware([_skill()])

    async def handler(request):
        return request.system_message.content

    sent = await middleware.awrap_model_call(_request(SystemMessage("base")), handler)

    assert "## Available skills" in sent


# ============================================================================
# load_skill tool
# ============================================================================

@patch("app.services.agent.middleware.skills.dispatch_custom_event")
def test_load_skill_returns_body_and_tracks_loaded_skills(mock_dispatch):
    middleware = SkillsMiddleware([_skill("a"), _skill("b", body="B body")])

    result = _load_skill(middleware, "b", state={"loaded_skills": ["a"]})

    assert isinstance(result, Command)
    assert result.update["loaded_skills"] == ["a", "b"]
    message = result.update["messages"][0]
    assert isinstance(message, ToolMessage)
    assert message.tool_call_id == "call-1"
    assert message.content == "# Skill: b\n\nB body"
    mock_dispatch.assert_called_once_with("skill_loaded", '<skill-loaded>{"name": "b"}</skill-loaded>')


@patch("app.services.agent.middleware.skills.dispatch_custom_event")
def test_load_skill_does_not_duplicate_loaded_skills(mock_dispatch):
    middleware = SkillsMiddleware([_skill("a")])

    result = _load_skill(middleware, "a", state={"loaded_skills": ["a"]})

    assert result.update["loaded_skills"] == ["a"]


@patch("app.services.agent.middleware.skills.dispatch_custom_event")
def test_load_skill_unknown_name_lists_available_skills(mock_dispatch):
    middleware = SkillsMiddleware([_skill("a"), _skill("b")])

    result = _load_skill(middleware, "missing")

    assert result == "Unknown skill 'missing'. Available skills: a, b"
    mock_dispatch.assert_not_called()


def test_load_skill_tool_schema_only_exposes_name():
    tool = SkillsMiddleware([_skill()]).tools[0]

    assert tool.name == LOAD_SKILL_TOOL_NAME
    assert list(tool.args) == ["name"]


# ============================================================================
# End to end through create_agent
# ============================================================================

class _ToolCallingFakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.mark.asyncio
async def test_agent_loads_skill_and_records_it_in_state():
    model = _ToolCallingFakeModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "load_skill", "args": {"name": "request-new-cluster"}, "id": "c1"}]),
        AIMessage(content="Open a PLAT ticket."),
    ])
    graph = create_agent(
        model,
        tools=[],
        system_prompt="You are Liz.",
        checkpointer=InMemorySaver(),
        middleware=[SkillsMiddleware([_skill()])],
    )
    config = {"configurable": {"thread_id": "t1"}}

    result = await graph.ainvoke({"messages": [HumanMessage("I need a cluster")]}, config=config)

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages[0].content == "# Skill: request-new-cluster\n\n1. Open a PLAT ticket."
    assert result["messages"][-1].content == "Open a PLAT ticket."
    state = await graph.aget_state(config)
    assert state.values["loaded_skills"] == ["request-new-cluster"]
