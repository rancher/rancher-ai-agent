from a2a.types.a2a_pb2 import AgentCard

from app.services.a2a.card import build_agent_card, build_public_card
from app.services.agent.loader import AgentConfig


def test_card_describes_liz():
    card = build_agent_card([_agent("rancher")], base_url="https://rancher.example.com")

    assert isinstance(card, AgentCard)
    assert card.name == "Liz"
    assert card.description


def test_card_has_one_skill_per_agent_config():
    card = build_agent_card(
        [_agent("rancher", "Rancher", "Manage clusters"), _agent("fleet", "Fleet", "GitOps")],
        base_url="https://rancher.example.com",
    )

    skills = [(s.id, s.name, s.description) for s in card.skills]
    assert skills == [
        ("rancher", "Rancher", "Manage clusters"),
        ("fleet", "Fleet", "GitOps"),
    ]


def test_card_with_no_agents_has_one_generic_skill():
    card = build_agent_card([], base_url="https://rancher.example.com")

    assert [s.id for s in card.skills] == ["liz"]


def test_card_advertises_jsonrpc_interface_under_base_url():
    card = build_agent_card([_agent("rancher")], base_url="https://rancher.example.com/")

    [interface] = card.supported_interfaces
    assert interface.protocol_binding == "JSONRPC"
    assert interface.url == "https://rancher.example.com/v1/api/a2a"
    assert interface.protocol_version == "1.0"


def test_card_supports_streaming_and_text():
    card = build_agent_card([_agent("rancher")], base_url="https://rancher.example.com")

    assert card.capabilities.streaming is True
    assert list(card.default_input_modes) == ["text/plain"]
    assert list(card.default_output_modes) == ["text/markdown", "text/plain"]


def test_card_requires_bearer_token():
    card = build_agent_card([_agent("rancher")], base_url="https://rancher.example.com")

    scheme = card.security_schemes["rancherToken"].http_auth_security_scheme
    assert scheme.scheme == "Bearer"
    [requirement] = card.security_requirements
    assert "rancherToken" in requirement.schemes


def test_public_card_advertises_an_extended_card_without_listing_agents():
    card = build_public_card(base_url="https://rancher.example.com")

    assert card.capabilities.extended_agent_card is True
    assert [s.id for s in card.skills] == ["liz"]


def test_extended_card_is_not_advertised_as_having_a_further_extension():
    card = build_agent_card([_agent("rancher")], base_url="https://rancher.example.com")

    assert card.capabilities.extended_agent_card is False


def test_card_offers_the_rancher_oauth_authorization_code_flow():
    card = build_agent_card(
        [_agent("rancher")], base_url="https://liz.example.com", rancher_url="https://rancher.example.com"
    )

    oauth = card.security_schemes["rancherOAuth"].oauth2_security_scheme
    flow = oauth.flows.authorization_code
    assert flow.authorization_url == "https://rancher.example.com/oidc/authorize"
    assert flow.token_url == "https://rancher.example.com/oidc/token"
    assert dict(flow.scopes).keys() == {"openid", "profile", "offline_access"}
    assert oauth.oauth2_metadata_url == "https://rancher.example.com/oidc/.well-known/openid-configuration"


def test_card_accepts_either_oauth_or_a_bearer_token():
    card = build_agent_card(
        [_agent("rancher")], base_url="https://liz.example.com", rancher_url="https://rancher.example.com"
    )

    alternatives = [set(r.schemes) for r in card.security_requirements]
    assert alternatives == [{"rancherOAuth"}, {"rancherToken"}]


def test_oauth_urls_ignore_a_trailing_slash_on_the_rancher_url():
    card = build_agent_card([], base_url="https://liz.example.com", rancher_url="https://rancher.example.com/")

    flow = card.security_schemes["rancherOAuth"].oauth2_security_scheme.flows.authorization_code
    assert flow.authorization_url == "https://rancher.example.com/oidc/authorize"


def test_card_without_a_rancher_url_only_offers_the_bearer_token():
    card = build_agent_card([_agent("rancher")], base_url="https://liz.example.com")

    assert set(card.security_schemes) == {"rancherToken"}


def test_public_card_also_offers_oauth():
    card = build_public_card(base_url="https://liz.example.com", rancher_url="https://rancher.example.com")

    assert "rancherOAuth" in card.security_schemes


def _agent(name: str, display: str = "", description: str = "") -> AgentConfig:
    return AgentConfig(
        name=name,
        displayName=display or name,
        description=description or f"{name} agent",
        system_prompt="prompt",
        mcp_url="",
    )
