import json
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from langchain_core.messages import AIMessage

from app.services.agent.supervisor import _convert_tool_message_to_context
from app.services.ui_tools.models import UITool, UIToolSchema
from app.services.ui_tools.selector import UIToolsSelector, find_resource, parse_resources


def deployment(name="web", namespace="shop"):
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": name, "namespace": namespace},
        "spec": {"template": {"spec": {"containers": [{"name": "nginx", "image": "nginx:1.27"}]}}},
    }


def show_yaml_tool():
    prop = {"type": "string", "description": "d", "required": True}
    return UITool(
        name="show-yaml",
        description="Show YAML",
        prompt="For one resource only.\n\nWhen you call this tool: The YAML is: {yaml}. PRESERVE all indentation.",
        category="editor",
        schema=UIToolSchema(
            type="object",
            properties={
                "yaml": prop, "resourceKind": prop, "resourceName": prop,
                "resourceNamespace": {"type": "string", "description": "d"},
            },
            required=[],
        ),
        metadata={},
        enabled=True,
    )


def selector_returning(args):
    llm = MagicMock()
    bound = MagicMock()
    bound.ainvoke = AsyncMock(return_value=AIMessage(content="", tool_calls=[{"name": "show-yaml", "args": args, "id": "1"}]))
    llm.bind_tools.return_value = bound
    return UIToolsSelector(llm, "prompt", [show_yaml_tool()], 5), llm


CALL = {"resourceKind": "Deployment", "resourceName": "web", "resourceNamespace": "shop"}


@pytest.mark.parametrize("to_mcp_data", [json.dumps, _convert_tool_message_to_context], ids=["direct", "supervisor"])
@pytest.mark.asyncio
async def test_yaml_is_filled_from_the_fetched_resource(to_mcp_data):
    selector, llm = selector_returning(dict(CALL))

    result = await selector.select_tools(context="c", mcp_data=to_mcp_data([deployment("other"), deployment()]))

    assert yaml.safe_load(result[0]["input"]["yaml"]) == deployment()
    assert "yaml" not in llm.bind_tools.call_args[0][0][0].args_schema.model_fields
    description = llm.bind_tools.call_args[0][0][0].description
    assert description.startswith("For one resource only.")
    assert "do NOT provide it" in description and "PRESERVE" not in description


@pytest.mark.asyncio
async def test_call_for_a_resource_that_was_not_fetched_is_dropped():
    selector, _ = selector_returning({**CALL, "resourceName": "missing"})

    assert await selector.select_tools(context="c", mcp_data=json.dumps([deployment()])) == []


@pytest.mark.parametrize("mcp_data", [None, "plain text", "[1, 2]", "a: b: c"])
@pytest.mark.asyncio
async def test_llm_still_writes_the_yaml_without_fetched_resources(mcp_data):
    selector, llm = selector_returning({**CALL, "yaml": "kind: Deployment"})

    result = await selector.select_tools(context="c", mcp_data=mcp_data)

    assert result[0]["input"]["yaml"] == "kind: Deployment"
    assert "yaml" in llm.bind_tools.call_args[0][0][0].args_schema.model_fields


def test_ambiguous_match_is_not_guessed():
    resources = parse_resources(json.dumps([deployment(namespace="a"), deployment(namespace="b")]))

    assert find_resource(resources, {"resourceKind": "deployment", "resourceName": "web"}) is None
    assert find_resource(resources, {"resourceKind": "deployment", "resourceName": "web", "resourceNamespace": "b"}) == resources[1]
