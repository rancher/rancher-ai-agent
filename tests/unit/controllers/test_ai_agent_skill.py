"""Unit tests for the AIAgentSkill kopf controller."""
from unittest.mock import MagicMock

import pytest

from app.controllers.ai_agent_skill import skill_fn

VALID = "---\nname: request-new-cluster\ndescription: How to request a cluster.\n---\n1. Open a PLAT ticket."


async def _run(content, name="request-new-cluster", scope="agent"):
    patch = MagicMock(status={})
    await skill_fn(spec={"content": content, "scope": scope}, name=name, namespace="ns", logger=MagicMock(), patch=patch)
    return patch.status


@pytest.mark.asyncio
async def test_valid_skill_sets_valid_status_and_description():
    status = await _run(VALID)

    assert status["phase"] == "Valid"
    assert status["description"] == "How to request a cluster."
    assert status["conditions"][0]["type"] == "Valid"
    assert status["conditions"][0]["status"] == "True"


@pytest.mark.asyncio
async def test_invalid_skill_sets_invalid_status_with_errors():
    status = await _run(VALID, name="other-name")

    assert status["phase"] == "Invalid"
    # The description is still shown even though the name doesn't match.
    assert status["description"] == "How to request a cluster."
    assert "must match the AIAgentSkill name" in status["conditions"][0]["message"]


@pytest.mark.asyncio
async def test_unparsable_skill_has_empty_description():
    status = await _run("no frontmatter")

    assert status["phase"] == "Invalid"
    assert status["description"] == ""
