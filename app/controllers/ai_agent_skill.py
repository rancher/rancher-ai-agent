"""
Kopf handlers for AIAgentSkill custom resources.

Validates the SKILL.md of each skill and reports the result in its status, together
with the description parsed from the frontmatter (shown by ``kubectl get aisk`` and the UI).
Handlers are registered on import and run by the operator started in ``ai_agent_config``.
"""

from datetime import datetime, timezone

import kopf

from ..services.agent.skills import parse_skill_md, validate_skill


def set_skill_status(patch, errors: list[str], description: str) -> None:
    """Set the Valid condition, phase and description of an AIAgentSkill."""
    valid = not errors
    patch.status['conditions'] = [{
        'type': 'Valid',
        'status': 'True' if valid else 'False',
        'reason': 'SkillValid' if valid else 'SkillInvalid',
        'message': 'Skill is valid' if valid else '; '.join(errors),
        'lastTransitionTime': datetime.now(timezone.utc).isoformat(),
    }]
    patch.status['phase'] = 'Valid' if valid else 'Invalid'
    patch.status['description'] = description


def _frontmatter_description(content: str) -> str:
    """Best-effort description, also shown when the skill is invalid for other reasons."""
    try:
        frontmatter, _ = parse_skill_md(content)
    except ValueError:
        return ""
    description = frontmatter.get("description")
    return description.strip() if isinstance(description, str) else ""


@kopf.on.resume('ai.cattle.io', 'v1alpha1', 'aiagentskills')
@kopf.on.create('ai.cattle.io', 'v1alpha1', 'aiagentskills')
@kopf.on.update('ai.cattle.io', 'v1alpha1', 'aiagentskills', field='spec')
async def skill_fn(spec, name, namespace, logger, patch, **kwargs):
    """Validate an AIAgentSkill and update its status."""
    content = spec.get('content', '')
    _, errors = validate_skill(name, content, spec.get('scope', 'agent'), spec.get('agents'))
    set_skill_status(patch, errors, _frontmatter_description(content))

    if errors:
        logger.warning(f"AIAgentSkill '{name}' is invalid: {'; '.join(errors)}")
    else:
        logger.debug(f"AIAgentSkill '{name}' is valid")
