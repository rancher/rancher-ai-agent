"""Unit tests for skill parsing, validation and loading (app.services.agent.skills)."""
import logging
from unittest.mock import MagicMock, patch

import pytest
from kubernetes.client.rest import ApiException

from app.services.agent.skills import (
    Skill,
    crd_to_skill,
    format_skill_list,
    load_skills,
    parse_skill_md,
    resolve_agent_skills,
    supervisor_skills,
    validate_skill,
    warn_unknown_tools,
)

SKILL_MD = """---
name: request-new-cluster
description: How to request a new downstream cluster.
---
1. Open a ticket in Jira project PLAT.
"""


def _item(name="request-new-cluster", content=SKILL_MD, **spec):
    return {"metadata": {"name": name}, "spec": {"content": content, **spec}}


# ============================================================================
# parse_skill_md
# ============================================================================

def test_parse_skill_md_splits_frontmatter_and_body():
    frontmatter, body = parse_skill_md(SKILL_MD)

    assert frontmatter == {"name": "request-new-cluster", "description": "How to request a new downstream cluster."}
    assert body == "1. Open a ticket in Jira project PLAT."


def test_parse_skill_md_ignores_leading_blank_lines_and_bom():
    frontmatter, _ = parse_skill_md("\ufeff\n\n" + SKILL_MD)

    assert frontmatter["name"] == "request-new-cluster"


@pytest.mark.parametrize("content, error", [
    ("# no frontmatter", "must start with"),
    ("---\nname: x\ndescription: d\n# body", "not closed"),
    ("---\n- a\n- b\n---\nbody", "must be a YAML mapping"),
    ("---\nname: [unclosed\n---\nbody", "not valid YAML"),
])
def test_parse_skill_md_rejects_invalid_frontmatter(content, error):
    with pytest.raises(ValueError, match=error):
        parse_skill_md(content)


# ============================================================================
# validate_skill
# ============================================================================

def test_validate_skill_returns_skill():
    skill, errors = validate_skill("request-new-cluster", SKILL_MD)

    assert errors == []
    assert skill == Skill(
        name="request-new-cluster",
        description="How to request a new downstream cluster.",
        body="1. Open a ticket in Jira project PLAT.",
    )


def test_validate_skill_reads_supervisor_scope_and_agents():
    content = "---\nname: upgrade\ndescription: d\n---\nsteps"

    skill, errors = validate_skill("upgrade", content, "supervisor", ["rancher", " fleet "])

    assert errors == []
    assert skill.scope == "supervisor"
    assert skill.agents == ["rancher", "fleet"]


@pytest.mark.parametrize("agents", [None, [], [" "]])
def test_validate_skill_requires_agents_for_supervisor_skills(agents):
    skill, errors = validate_skill("request-new-cluster", SKILL_MD, "supervisor", agents)

    assert skill is None
    assert any("agents must list" in e for e in errors), errors


def test_validate_skill_rejects_agents_on_agent_skills():
    skill, errors = validate_skill("request-new-cluster", SKILL_MD, "agent", ["rancher"])

    assert skill is None
    assert any("only applies to supervisor skills" in e for e in errors), errors


@pytest.mark.parametrize("crd_name, content, error", [
    ("x", "---\ndescription: d\n---\nbody", "'name' is required"),
    ("Bad_Name", "---\nname: Bad_Name\ndescription: d\n---\nbody", "lowercase"),
    ("other", "---\nname: x\ndescription: d\n---\nbody", "must match the AIAgentSkill name"),
    ("x", "---\nname: x\n---\nbody", "'description' is required"),
    ("x", "---\nname: x\ndescription: " + "a" * 1025 + "\n---\nbody", "at most 1024"),
    ("x", "---\nname: x\ndescription: d\n---\n", "body is empty"),
    ("x", "# no frontmatter", "must start with"),
])
def test_validate_skill_reports_errors(crd_name, content, error):
    skill, errors = validate_skill(crd_name, content)

    assert skill is None
    assert any(error in e for e in errors), errors


def test_validate_skill_rejects_unknown_scope():
    skill, errors = validate_skill("request-new-cluster", SKILL_MD, "everyone")

    assert skill is None
    assert any("scope" in e for e in errors)


# ============================================================================
# crd_to_skill / load_skills
# ============================================================================

def test_crd_to_skill_skips_disabled():
    assert crd_to_skill(_item(enabled=False)) is None


def test_crd_to_skill_reads_supervisor_agents():
    item = _item()
    item["spec"].update(scope="supervisor", agents=["security", "appco"])

    skill = crd_to_skill(item)

    assert skill.scope == "supervisor"
    assert skill.agents == ["security", "appco"]


def test_crd_to_skill_skips_invalid_with_warning(caplog):
    with caplog.at_level(logging.WARNING):
        assert crd_to_skill(_item(name="other")) is None
    assert "Ignoring invalid AIAgentSkill 'other'" in caplog.text


@patch("app.services.agent.skills._init_k8s_client")
def test_load_skills_returns_enabled_valid_skills(mock_client):
    mock_client.return_value.list_namespaced_custom_object.return_value = {"items": [
        _item(enabled=True),
        _item(name="disabled", content=SKILL_MD.replace("request-new-cluster", "disabled"), enabled=False),
        _item(name="invalid", content="no frontmatter"),
    ]}

    skills = load_skills()

    assert list(skills) == ["request-new-cluster"]
    kwargs = mock_client.return_value.list_namespaced_custom_object.call_args.kwargs
    assert kwargs["plural"] == "aiagentskills"


@pytest.mark.parametrize("error", [ApiException(status=404), ApiException(status=500), RuntimeError("no cluster")])
@patch("app.services.agent.skills._init_k8s_client")
def test_load_skills_returns_empty_on_errors(mock_client, error):
    mock_client.return_value.list_namespaced_custom_object.side_effect = error

    assert load_skills() == {}


# ============================================================================
# Helpers
# ============================================================================

def _skill(name, scope="agent", agents=None, body="body"):
    return Skill(name=name, description=f"{name} description", body=body, scope=scope, agents=agents or [])


def test_resolve_agent_skills_keeps_order_and_warns_on_missing_or_supervisor(caplog):
    skills = {"a": _skill("a"), "b": _skill("b"), "s": _skill("s", scope="supervisor")}

    with caplog.at_level(logging.WARNING):
        resolved = resolve_agent_skills(["b", "missing", "s", "a"], skills, "rancher")

    assert [s.name for s in resolved] == ["b", "a"]
    assert "'missing'" in caplog.text
    assert "scope 'supervisor'" in caplog.text


def test_supervisor_skills_filters_by_available_agents():
    skills = {
        # Not possible through validation, but never shown: it names no agents.
        "any": _skill("any", scope="supervisor"),
        "ok": _skill("ok", scope="supervisor", agents=["rancher"]),
        "needs-fleet": _skill("needs-fleet", scope="supervisor", agents=["rancher", "fleet"]),
        "child": _skill("child"),
    }

    result = supervisor_skills(skills, {"rancher", "provisioning"})

    assert [s.name for s in result] == ["ok"]


def test_warn_unknown_tools_only_checks_camel_case_identifiers(caplog):
    skill = _skill("a", body="Call `getResource`, then `listPodsX`. Set `replicas` to `3`.")

    with caplog.at_level(logging.WARNING):
        warn_unknown_tools([skill], {"getResource"}, "rancher")

    assert "mentions unknown tools: listPodsX" in caplog.text
    assert "replicas" not in caplog.text


def test_warn_unknown_tools_skips_agents_without_tools(caplog):
    with caplog.at_level(logging.WARNING):
        warn_unknown_tools([_skill("a", body="`getResource`")], set(), "helpdesk")

    assert caplog.text == ""


def test_format_skill_list():
    assert format_skill_list([_skill("a"), _skill("b")]) == "- a: a description\n- b: b description"
