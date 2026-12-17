"""Builds the A2A Agent Card that describes Liz to other agents."""

from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    AuthorizationCodeOAuthFlow,
    HTTPAuthSecurityScheme,
    OAuth2SecurityScheme,
    OAuthFlows,
    SecurityRequirement,
    SecurityScheme,
    StringList,
)

from ..agent.loader import AgentConfig

A2A_PATH = "/v1/api/a2a"
SECURITY_SCHEME = "rancherToken"
OAUTH_SCHEME = "rancherOAuth"
OAUTH_SCOPES = {
    "openid": "Identify the user to Liz.",
    "profile": "Read the user's profile.",
    "offline_access": "Refresh the access token without signing in again.",
}
TEXT = "text/plain"
MARKDOWN = "text/markdown"  # what the agents write: tables, code blocks, lists

# A card must list at least one skill, so this stands in when there are no agents to list.
GENERIC_SKILL = AgentSkill(
    id="liz",
    name="Rancher assistant",
    description="Ask about, and make changes to, your Rancher environment.",
    tags=["rancher"],
)


def build_agent_card(
    agent_configs: list[AgentConfig],
    base_url: str,
    extended_card: bool = False,
    rancher_url: str | None = None,
) -> AgentCard:
    """Describe Liz, with one skill per agent the caller can reach (a generic one if none).

    Callers pass in the (already RBAC-filtered) configs and the externally
    visible base URL; nothing is read from the environment here. ``extended_card``
    advertises that an authenticated caller can fetch a fuller card. With a
    ``rancher_url`` the card also offers Rancher's OAuth2 authorization code flow,
    as an alternative to sending a Rancher token directly.
    """
    security_schemes, security_requirements = _security(rancher_url)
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
        default_output_modes=[MARKDOWN, TEXT],
        skills=[
            AgentSkill(id=c.name, name=c.displayName, description=c.description, tags=[c.name])
            for c in agent_configs
        ]
        or [GENERIC_SKILL],
        security_schemes=security_schemes,
        security_requirements=security_requirements,
    )


def _security(rancher_url: str | None):
    """The ways a caller may authenticate: a Rancher token, or OAuth via Rancher when known."""
    schemes = {
        SECURITY_SCHEME: SecurityScheme(
            http_auth_security_scheme=HTTPAuthSecurityScheme(
                scheme="Bearer",
                description="A Rancher API token (the value of R_SESS).",
            )
        )
    }
    requirements = [SecurityRequirement(schemes={SECURITY_SCHEME: StringList()})]
    if rancher_url:
        issuer = rancher_url.rstrip("/") + "/oidc"
        schemes[OAUTH_SCHEME] = SecurityScheme(
            oauth2_security_scheme=OAuth2SecurityScheme(
                description="Sign in with Rancher. The client must be registered in Rancher (an OIDCClient).",
                flows=OAuthFlows(
                    authorization_code=AuthorizationCodeOAuthFlow(
                        authorization_url=f"{issuer}/authorize",
                        token_url=f"{issuer}/token",
                        scopes=OAUTH_SCOPES,
                    )
                ),
                oauth2_metadata_url=f"{issuer}/.well-known/openid-configuration",
            )
        )
        requirements.insert(0, SecurityRequirement(schemes={OAUTH_SCHEME: StringList(list=["openid"])}))
    return schemes, requirements


def build_public_card(base_url: str, rancher_url: str | None = None) -> AgentCard:
    """The card served to anyone: no agent list, which is only for authenticated callers."""
    return build_agent_card([], base_url, extended_card=True, rancher_url=rancher_url)
