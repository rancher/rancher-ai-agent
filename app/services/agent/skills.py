"""
Agent Skills (``SKILL.md``) loaded from AIAgentSkill CRDs.

A skill is a single ``SKILL.md``: YAML frontmatter with ``name`` and ``description``,
followed by Markdown instructions. Agents only keep the catalog (name + description)
in their prompt and load a skill's body on demand (see ``middleware/skills.py``).
"""

import logging
import re
from typing import Literal

import yaml
from kubernetes.client.rest import ApiException
from pydantic import BaseModel

from .loader import NAMESPACE, CRD_GROUP, CRD_VERSION, _init_k8s_client

SKILL_CRD_PLURAL = "aiagentskills"

SKILL_NAME_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
MAX_SKILL_NAME_LENGTH = 64
MAX_SKILL_DESCRIPTION_LENGTH = 1024

SkillScope = Literal["agent", "supervisor"]


class Skill(BaseModel):
    """A parsed and validated skill."""
    name: str
    description: str
    body: str
    scope: SkillScope = "agent"
    # Agents a supervisor skill orchestrates (``spec.agents``). The skill is only
    # offered when all of them are available to the user.
    agents: list[str] = []


def parse_skill_md(content: str) -> tuple[dict, str]:
    """Split a ``SKILL.md`` into its frontmatter and body.

    Raises:
        ValueError: If the frontmatter is missing, not closed, or not a YAML mapping.
    """
    lines = content.lstrip("\ufeff").splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines or lines[0].strip() != "---":
        raise ValueError("SKILL.md must start with a '---' frontmatter block")

    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            break
    else:
        raise ValueError("SKILL.md frontmatter is not closed with '---'")

    try:
        frontmatter = yaml.safe_load("\n".join(lines[1:i])) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"SKILL.md frontmatter is not valid YAML: {e}") from e
    if not isinstance(frontmatter, dict):
        raise ValueError("SKILL.md frontmatter must be a YAML mapping")

    body = "\n".join(lines[i + 1:]).strip()
    return frontmatter, body


def validate_skill(
    crd_name: str,
    content: str,
    scope: str = "agent",
    agents: list[str] | None = None,
) -> tuple[Skill | None, list[str]]:
    """Parse and validate a skill.

    Returns:
        The skill (or ``None`` when invalid) and the list of validation errors.
    """
    try:
        frontmatter, body = parse_skill_md(content or "")
    except ValueError as e:
        return None, [str(e)]

    errors = []
    name = frontmatter.get("name")
    description = frontmatter.get("description")

    if not isinstance(name, str) or not name:
        errors.append("frontmatter 'name' is required")
    else:
        if len(name) > MAX_SKILL_NAME_LENGTH or not SKILL_NAME_PATTERN.match(name):
            errors.append(
                f"frontmatter 'name' must be lowercase letters, digits and hyphens, "
                f"at most {MAX_SKILL_NAME_LENGTH} characters"
            )
        if name != crd_name:
            errors.append(f"frontmatter 'name' ({name}) must match the AIAgentSkill name ({crd_name})")

    if not isinstance(description, str) or not description.strip():
        errors.append("frontmatter 'description' is required")
    elif len(description) > MAX_SKILL_DESCRIPTION_LENGTH:
        errors.append(f"frontmatter 'description' must be at most {MAX_SKILL_DESCRIPTION_LENGTH} characters")

    if not body:
        errors.append("SKILL.md body is empty")

    agents = [a.strip() for a in agents or [] if isinstance(a, str) and a.strip()]
    if scope not in ("agent", "supervisor"):
        errors.append(f"scope must be 'agent' or 'supervisor', got '{scope}'")
    elif scope == "supervisor" and not agents:
        errors.append("agents must list the agents a supervisor skill uses")
    elif scope == "agent" and agents:
        errors.append("agents only applies to supervisor skills")

    if errors:
        return None, errors

    return Skill(
        name=name,
        description=description.strip(),
        body=body,
        scope=scope,
        agents=agents,
    ), []


def crd_to_skill(item: dict) -> Skill | None:
    """Convert an AIAgentSkill object to a Skill, or ``None`` when disabled or invalid."""
    name = item.get("metadata", {}).get("name", "")
    spec = item.get("spec", {})
    if not spec.get("enabled", True):
        return None

    skill, errors = validate_skill(
        name, spec.get("content", ""), spec.get("scope", "agent"), spec.get("agents")
    )
    if errors:
        logging.warning(f"Ignoring invalid AIAgentSkill '{name}': {'; '.join(errors)}")
    return skill


def load_skills() -> dict[str, Skill]:
    """Load all enabled, valid AIAgentSkills, keyed by name.

    Skills are read with the agent's service account; users only reach them through
    the agents they can access. Errors are logged and return no skills, so agents keep
    working without them (e.g. when the AIAgentSkill CRD isn't installed).
    """
    try:
        api = _init_k8s_client()
        response = api.list_namespaced_custom_object(
            group=CRD_GROUP,
            version=CRD_VERSION,
            namespace=NAMESPACE,
            plural=SKILL_CRD_PLURAL,
        )
    except ApiException as e:
        if e.status == 404:
            logging.debug("AIAgentSkill CRD not found, no skills loaded")
        else:
            logging.error(f"Failed to list AIAgentSkills: {e}")
        return {}
    except Exception as e:
        logging.error(f"Failed to list AIAgentSkills: {e}")
        return {}

    skills = {}
    for item in response.get("items", []):
        skill = crd_to_skill(item)
        if skill:
            skills[skill.name] = skill
    return skills


def resolve_agent_skills(names: list[str], skills_by_name: dict[str, Skill], agent_name: str) -> list[Skill]:
    """Return the agent-scoped skills listed in an agent's ``spec.skills``, warning on missing ones."""
    resolved = []
    for name in names:
        skill = skills_by_name.get(name)
        if skill is None:
            logging.warning(f"Agent '{agent_name}' references skill '{name}', which doesn't exist, is disabled or is invalid")
        elif skill.scope != "agent":
            logging.warning(f"Agent '{agent_name}' references skill '{name}', which has scope '{skill.scope}'")
        else:
            resolved.append(skill)
    return resolved


def supervisor_skills(skills_by_name: dict[str, Skill], agent_names: set[str]) -> list[Skill]:
    """Return supervisor-scoped skills whose referenced agents are all available."""
    return [
        s for s in skills_by_name.values()
        if s.scope == "supervisor" and s.agents and set(s.agents) <= agent_names
    ]


_BACKTICK_IDENTIFIER = re.compile(r"`([A-Za-z][A-Za-z0-9_]*)`")


def warn_unknown_tools(skills: list[Skill], tool_names: set[str], agent_name: str) -> None:
    """Best-effort check: warn about camelCase identifiers in backticks that aren't agent tools.

    Only camelCase identifiers (like MCP tool names, e.g. ``getResource``) are checked, to
    avoid flagging ordinary code spans.
    """
    if not tool_names:
        return
    for skill in skills:
        referenced = {
            m for m in _BACKTICK_IDENTIFIER.findall(skill.body)
            if re.search(r"[a-z][A-Z]", m)
        }
        unknown = sorted(referenced - tool_names)
        if unknown:
            logging.warning(
                f"Skill '{skill.name}' on agent '{agent_name}' mentions unknown tools: {', '.join(unknown)}"
            )


def format_skill_list(skills: list[Skill]) -> str:
    """Format skills as ``- name: description`` lines."""
    return "\n".join(f"- {s.name}: {s.description}" for s in skills)
