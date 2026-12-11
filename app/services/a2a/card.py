"""Builds the A2A Agent Card that describes Liz to other agents."""

from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
    StringList,
)

from ..agent.loader import AgentConfig

A2A_PATH = "/v1/api/a2a"
SECURITY_SCHEME = "rancherToken"
TEXT = "text/plain"

# A card must list at least one skill, so this stands in when there are no agents to list.
GENERIC_SKILL = AgentSkill(
    id="liz",
    name="Rancher assistant",
    description="Ask about, and make changes to, your Rancher environment.",
    tags=["rancher"],
)


def build_agent_card(
    agent_configs: list[AgentConfig], base_url: str, extended_card: bool = False
) -> AgentCard:
    """Describe Liz, with one skill per agent the caller can reach (a generic one if none).

    Pure: callers pass in the (already RBAC-filtered) configs and the externally
    visible base URL. ``extended_card`` advertises that an authenticated caller can
    fetch a fuller card.
    """
    return AgentCard(
        name="Liz",
        description="The Rancher AI agent. Manages Rancher resources through specialised agents.",
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(
                url=f"{base_url.rstrip('/')}{A2A_PATH}",
                protocol_binding="JSONRPC",
                protocol_version="1.0",
            )
        ],
        capabilities=AgentCapabilities(streaming=True, extended_agent_card=extended_card),
        default_input_modes=[TEXT],
        default_output_modes=[TEXT],
        skills=[
            AgentSkill(id=c.name, name=c.displayName, description=c.description, tags=[c.name])
            for c in agent_configs
        ]
        or [GENERIC_SKILL],
        security_schemes={
            SECURITY_SCHEME: SecurityScheme(
                http_auth_security_scheme=HTTPAuthSecurityScheme(
                    scheme="Bearer",
                    description="A Rancher API token (the value of R_SESS).",
                )
            )
        },
        security_requirements=[
            SecurityRequirement(schemes={SECURITY_SCHEME: StringList()})
        ],
    )


def build_public_card(base_url: str) -> AgentCard:
    """The card served to anyone: no agent list, which is only for authenticated callers."""
    return build_agent_card([], base_url, extended_card=True)
