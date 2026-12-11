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
    assert list(card.default_output_modes) == ["text/plain"]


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


def _agent(name: str, display: str = "", description: str = "") -> AgentConfig:
    return AgentConfig(
        name=name,
        displayName=display or name,
        description=description or f"{name} agent",
        system_prompt="prompt",
        mcp_url="",
    )
