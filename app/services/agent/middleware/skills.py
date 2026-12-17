"""
Skills middleware: progressive disclosure of Agent Skills (``SKILL.md``).

Adds the skill catalog (name + description) to the system prompt and registers a
``load_skill`` tool that returns a skill's full instructions when the model needs them.
"""

import json
import logging
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, NotRequired

from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain.agents.middleware.types import AgentMiddleware, AgentState, OmitFromSchema
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime
from langchain_core.callbacks.manager import dispatch_custom_event
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.types import Command
from typing_extensions import override

from ..skills import Skill, MAX_SKILL_DESCRIPTION_LENGTH

LOAD_SKILL_TOOL_NAME = "load_skill"

# Upper bound of skills listed in the catalog, to keep the system prompt small.
MAX_CATALOG_SKILLS = 50

SKILLS_CATALOG_HEADER = """

## Available skills
Skills are instructions written by your administrators for specific tasks.
When a request matches a skill's description, call `load_skill` with the skill name BEFORE acting, and follow its instructions.
Load a skill only once per conversation unless its instructions are no longer in the conversation.

"""


class _SkillsState(AgentState):
    """State tracking which skills were loaded in this conversation."""
    loaded_skills: NotRequired[Annotated[list[str], OmitFromSchema()]]


def build_skills_catalog(skills: list[Skill]) -> str:
    """Return the system prompt section listing the available skills."""
    listed = skills[:MAX_CATALOG_SKILLS]
    if len(skills) > MAX_CATALOG_SKILLS:
        logging.warning(f"{len(skills)} skills available, only the first {MAX_CATALOG_SKILLS} are listed")
    lines = "\n".join(f"- {s.name}: {s.description[:MAX_SKILL_DESCRIPTION_LENGTH]}" for s in listed)
    return SKILLS_CATALOG_HEADER + lines


def _dispatch_skill_loaded_event(name: str) -> None:
    """Tell the UI a skill is in use."""
    try:
        dispatch_custom_event("skill_loaded", f"<skill-loaded>{json.dumps({'name': name})}</skill-loaded>")
    except RuntimeError:
        # No parent run (e.g. tool invoked outside a graph); nothing to notify.
        pass


def _create_load_skill_tool(skills: list[Skill]) -> BaseTool:
    skills_by_name = {s.name: s for s in skills}

    def load_skill(name: str, runtime: ToolRuntime) -> Command | str:
        skill = skills_by_name.get(name)
        if skill is None:
            return f"Unknown skill '{name}'. Available skills: {', '.join(skills_by_name)}"

        _dispatch_skill_loaded_event(name)

        # Middleware state channels keep the last written value, so write the full list.
        loaded = list(runtime.state.get("loaded_skills") or [])
        if name not in loaded:
            loaded.append(name)

        return Command(update={
            "loaded_skills": loaded,
            "messages": [ToolMessage(
                content=f"# Skill: {skill.name}\n\n{skill.body}",
                name=LOAD_SKILL_TOOL_NAME,
                tool_call_id=runtime.tool_call_id,
            )],
        })

    return StructuredTool.from_function(
        func=load_skill,
        name=LOAD_SKILL_TOOL_NAME,
        description=(
            "Load the full instructions of a skill from the 'Available skills' list. "
            "Call it before acting on a request that matches a skill."
        ),
    )


def _append_to_system_message(request: ModelRequest, text: str) -> ModelRequest:
    system = request.system_message
    if system is None:
        return request.override(system_message=SystemMessage(content=text.lstrip()))
    if isinstance(system.content, str):
        content: Any = system.content + text
    else:
        content = [*system.content, {"type": "text", "text": text}]
    return request.override(system_message=SystemMessage(content=content))


class SkillsMiddleware(AgentMiddleware):
    """Expose skills to the model: catalog in the system prompt plus a ``load_skill`` tool."""

    state_schema = _SkillsState

    def __init__(self, skills: list[Skill]):
        super().__init__()
        self.skills = skills
        self.catalog = build_skills_catalog(skills)
        self.tools = [_create_load_skill_tool(skills)]

    @override
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(_append_to_system_message(request, self.catalog))

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(_append_to_system_message(request, self.catalog))
