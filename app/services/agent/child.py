"""
Agent builder for creating LangGraph agents with tool execution and human-in-the-loop validation.

Provides create_child_agent which constructs agents for use under a supervisor (multi-agent)
or standalone (single-agent) setups using the langchain create_agent factory with middleware.
Each agent has an LLM-driven reasoning loop with tool execution, human validation gates,
and automatic retry on malformed tool calls.
"""

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph.state import Checkpointer, CompiledStateGraph

from .loader import AgentConfig
from .middleware import (
    MessagesHistoryMiddleware,
    UsageTrackingSummarizationMiddleware,
    ui_tools_middleware,
    inject_additional_kwargs_middleware,
    identity_preamble_middleware,
    planner_subtask_middleware,
    human_validation_middleware,
    cancel_human_validation_middleware,
    tool_response_overflow_middleware,
    SkillsMiddleware,
)
from .skills import Skill
from .system_prompts import SEQUENTIAL_TOOL_CALLS
from .tool_meta import requires_human_validation
from ..llm import get_llm_with_model

INTERRUPT_PREVIOUS_TOOL_FAILED_MESSAGE = "tool execution cancelled because previous tool call failed"

CHILD_TOOL_USE_INSTRUCTIONS = """

## CRITICAL — TOOL EXECUTION BEHAVIOR
* You MUST call tools immediately to fulfill requests. NEVER respond with only a text message acknowledging or describing what you intend to do.
* A text-only response (without a tool call) is treated as your FINAL answer. If you respond with "I will proceed to create X" without calling a tool, the task ends incomplete.
* When asked to create, update, delete, or inspect a resource: call the appropriate tool in your FIRST response. Do NOT announce your intent — just do it.
"""

SKILLS_ONLY_INSTRUCTIONS = """

## CRITICAL — NO CLUSTER ACCESS
* You have no tools to read or change clusters. Answer using your skills and general knowledge only.
* When a request matches one of your skills, load it and follow its instructions.
* NEVER claim to have checked, created, or changed any resource, and never invent cluster state.
* If the user needs something done on a cluster, tell them so and explain how, based on your skills.
"""


def create_child_agent(
    llm: BaseChatModel,
    tools: list[BaseTool],
    checkpointer: Checkpointer,
    agent_config: AgentConfig,
    skills: list[Skill] | None = None,
) -> CompiledStateGraph:
    """Create and compile a child agent graph using langchain create_agent with middleware.

    The agent uses the same create_agent factory as the supervisor, with middleware
    implementing: human-in-the-loop validation, metadata injection, UI tools dispatch,
    and tool execution error handling.
    """
    planning_tools = [t for t in tools if t.name.endswith("Plan")]
    execution_tools = [t for t in tools if not t.name.endswith("Plan")]
    planning_tools_by_name = {t.name: t for t in planning_tools}

    # Tools the MCP server marks as changing resources need human validation, in addition to the ones configured
    # on the agent, so that new tools don't have to be added to the agent config.
    marked_tools = [t.name for t in execution_tools if requires_human_validation(t)]
    agent_config = agent_config.model_copy(update={
        "human_validation_tools": list(dict.fromkeys([*agent_config.human_validation_tools, *marked_tools])),
    })

    middleware = [
        MessagesHistoryMiddleware(),
        human_validation_middleware(planning_tools_by_name, agent_config),
        identity_preamble_middleware(),
        planner_subtask_middleware(),
        cancel_human_validation_middleware(),
        inject_additional_kwargs_middleware(),
        ui_tools_middleware(llm, only_when_direct=True),
        UsageTrackingSummarizationMiddleware(model=llm, trigger=[("messages", 30), ("tokens", 30000)], keep=("messages", 15)),
        tool_response_overflow_middleware(),
    ]
    if skills:
        middleware.insert(1, SkillsMiddleware(skills))

    # A skills-only agent has no MCP tools, so the "call tools immediately" rules don't apply.
    tool_instructions = SKILLS_ONLY_INSTRUCTIONS if skills and not execution_tools else CHILD_TOOL_USE_INSTRUCTIONS

    if agent_config.llm_model_enabled and agent_config.llm_model:
        llm = get_llm_with_model(agent_config.llm_model)

    return create_agent(
        llm,
        tools=execution_tools,
        system_prompt=agent_config.system_prompt + tool_instructions + SEQUENTIAL_TOOL_CALLS,
        checkpointer=checkpointer,
        middleware=middleware,
    )
