import os
import logging
from datetime import datetime, timezone

import httpx2
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_REQUEST
from kubernetes import client

from .loader import (
    AuthenticationType,
    load_agent_configs,
    AgentConfig,
    get_basic_auth_credentials,
    get_header_auth_headers,
    get_ca_cert_from_secret,
    build_ca_ssl_context,
    _load_k8s_config,
)
from .planner import create_planner_agent
from ..rbac import accessible_agent_configs, rbac_enabled, RBACError
from ..oauth2 import get_oauth_cookie_names
from .supervisor import create_supervisor_agent, ChildAgent, SupervisorGraph
from .child import create_child_agent
from .tool_meta import get_tool_meta
from ._constants import NoAgentAvailableError, NeedsOauth2
from fastapi import  WebSocket
from langchain_core._api import suppress_langchain_beta_warning
from langchain_core.language_models.llms import BaseLanguageModel
from langchain_core.tools import BaseTool, ToolException
with suppress_langchain_beta_warning():
    from langchain.mcp import MCPAdapter
from langgraph.graph.state import Checkpointer, CompiledStateGraph

NAMESPACE = "cattle-ai-agent-system"


class _OAuth2BearerAuth(httpx2.Auth):
    """
    Sends the OAuth2 access token (if any) and records whether the MCP server
    answered 401. MCP SDK 2 turns HTTP errors into a generic JSON-RPC error
    without the status code, so this is how a rejected/missing token is detected.
    """

    def __init__(self, token: str | None):
        self.token = token
        self.unauthorized = False

    def auth_flow(self, request: httpx2.Request):
        if self.token:
            request.headers["Authorization"] = f"Bearer {self.token}"
        response = yield request
        if response.status_code == 401:
            self.unauthorized = True


async def build_agent(llm: BaseLanguageModel, websocket: WebSocket) -> tuple[CompiledStateGraph | SupervisorGraph, list[dict]]:
    """
    Build an agent graph from AIAgentConfig CRDs.

    Loads agent configurations and creates either a supervisor (multi-agent) or a
    single child agent depending on how many configs are available and successfully
    connect to their MCP servers.

    Args:
        llm: The language model to use for agent reasoning.
        websocket: WebSocket connection for authentication context.

    Returns:
        A tuple of (compiled agent graph, agent metadata list).

    Raises:
        NoAgentAvailableError: If no agent configurations exist or all MCP connections fail.
    """
    checkpointer = websocket.app.memory_manager.get_checkpointer()

    # Fetch only the agents the requesting user is allowed to access. On the RBAC
    # path this is a single scoped call to Rancher (no full CRD listing).
    agent_configs = await _load_agents_for_user(websocket)

    if not agent_configs:
        raise NoAgentAvailableError(
            "No AI agents are available for your role. "
            "If you believe this is an error, contact your administrator."
        )

    logging.info(f"Loaded {len(agent_configs)} accessible agent configuration(s)")

    if len(agent_configs) == 1:
        agent_cfg = agent_configs[0]
        metadata = {"name": agent_cfg.name, "status": "active"}
        try:
            tools = await _load_mcp_tools(agent_cfg, websocket)
        except NeedsOauth2 as e:
            logging.debug(f"OAuth2 authentication required for agent '{agent_cfg.name}': {e}")
            tools = []
            metadata["description"] = "needs_oauth2"
        return create_child_agent(llm, tools, checkpointer, agent_cfg), [metadata]

    # Multi-agent setup
    logging.info(f"Multi-agent setup detected, creating supervisor with {len(agent_configs)} agents.")
    child_agents, agents_metadata = await _build_child_agents(llm, agent_configs, checkpointer, websocket)

    if not child_agents:
        logging.error("Failed to create any child agents due to MCP connection issues")
        raise NoAgentAvailableError(
            "No agents could be created. Please check the MCP server connections and configurations for each agent."
        )

    if len(child_agents) == 1:
        logging.warning("Only one child agent connected successfully. Using it directly instead of a supervisor.")
        return child_agents[0].agent, agents_metadata

    graph = (
        create_planner_agent(llm, child_agents, checkpointer)
        if os.environ.get("PLAN_ENABLED", "false").lower() == "true"
        else create_supervisor_agent(llm, child_agents, checkpointer)
    )
    supervisor = SupervisorGraph(
        graph=graph,
        child_agents={ca.config.name: ca for ca in child_agents},
    )
    return supervisor, agents_metadata


async def _build_child_agents(
    llm: BaseLanguageModel,
    agent_configs: list[AgentConfig],
    checkpointer: Checkpointer,
    websocket: WebSocket,
) -> tuple[list[ChildAgent], list[dict]]:
    """
    Attempt to build a child agent for each config, collecting successes and failures.

    Returns:
        A tuple of (successfully created ChildAgents, metadata for all agents).
    """
    child_agents: list[ChildAgent] = []
    agents_metadata: list[dict] = []

    for agent_cfg in agent_configs:
        try:
            tools = await _load_mcp_tools(agent_cfg, websocket)
            child_agents.append(ChildAgent(
                config=agent_cfg,
                agent=create_child_agent(llm, tools, checkpointer, agent_cfg),
            ))
            agents_metadata.append({"name": agent_cfg.name, "status": "active"})
        except NeedsOauth2 as e:
            logging.debug(f"OAuth2 authentication required for agent '{agent_cfg.name}': {e}")
            child_agents.append(ChildAgent(
                config=agent_cfg,
                agent=create_child_agent(llm, [], checkpointer, agent_cfg),
                needs_oauth2=True
            ))
            agents_metadata.append({"name": agent_cfg.name, "status": "active", "description": "needs_oauth2"})
        except (NoAgentAvailableError, Exception) as e:
            logging.error(f"Failed to load MCP tools for agent '{agent_cfg.name}': {e}")
            agents_metadata.append({"name": agent_cfg.name, "status": "error", "description": str(e)})

    return child_agents, agents_metadata


async def reload_agent_tools(
    llm: BaseLanguageModel,
    agent_cfg: AgentConfig,
    websocket: WebSocket,
) -> CompiledStateGraph:
    """
    Reload MCP tools for an agent and rebuild its child agent graph.

    Used after successful OAuth2 authentication to reconnect to the MCP server
    with valid credentials and rebuild the agent with the new tools.

    Args:
        llm: The language model for the agent.
        agent_cfg: The agent configuration.
        websocket: The WebSocket connection (now with OAuth cookies set).

    Returns:
        The compiled child agent graph.

    Raises:
        NoAgentAvailableError: If MCP connection fails.
    """
    checkpointer = websocket.app.memory_manager.get_checkpointer()
    tools = await _load_mcp_tools(agent_cfg, websocket)
    return create_child_agent(llm, tools, checkpointer, agent_cfg)


async def _load_mcp_tools(agent_cfg: AgentConfig, websocket: WebSocket) -> list:
    """
    Connect to the MCP server for an agent config, load tools, filter by toolset,
    and update the CRD status accordingly.

    Raises:
        NoAgentAvailableError: If the MCP connection fails.
    """

    mcp_client = await create_mcp_client(agent_cfg, websocket)

    try:
        tools = await _list_tools_on_held_session(mcp_client, websocket, agent_cfg.name)
    except* Exception as eg:
        error_message = " ".join(str(e) for e in eg.exceptions)

        if needs_oauth2_login(agent_cfg, mcp_client, error_message):
            raise NeedsOauth2(agent_cfg)
        else:
            _update_agent_status(agent_cfg, False, 'MCPConnectionFailed', f"Failed to load MCP tools: {error_message}")
            raise NoAgentAvailableError(
                f"Failed to load MCP tools for agent '{agent_cfg.name}': {error_message}\n"
                f"Please check the AI Agents configuration and ensure the MCP server is accessible."
            ) from eg

    if agent_cfg.toolset:
        tools = [
            t for t in tools
            if agent_cfg.toolset in [
                ts.strip() 
                for ts in (get_tool_meta(t).get("toolset") or "").split(",")
            ]
        ]                
        logging.debug(f"Filtered {len(tools)} tools for toolset '{agent_cfg.toolset}'")

    _update_agent_status(agent_cfg, True, 'MCPConnectionSucceeded', 'MCP tools loaded successfully')
    return tools



def _is_expired_session_error(error: ToolException) -> bool:
    """Whether a tool call failed because the MCP server no longer knows the session.

    A server that restarted answers the old session with HTTP 404, which the MCP SDK
    reports as INVALID_REQUEST, either "Session terminated" or the server's own error.
    """
    cause = error.__cause__
    return isinstance(cause, MCPError) and cause.code == INVALID_REQUEST


def _is_unknown_session_error(error: ToolException) -> bool:
    """Whether the MCP server rejected the call because it doesn't know the session (HTTP 404).

    The server rejects such a call before running it, so it is safe to call it again on a new session.
    The MCP SDK reports it as "Session terminated", unless the server's 404 has its own JSON-RPC error,
    e.g. "Session not found" (the Python MCP SDK, after the session was idle too long).
    """
    if not _is_expired_session_error(error):
        return False
    message = error.__cause__.message.lower()
    return "session" in message and any(word in message for word in ("terminated", "not found", "expired"))


def _reopen_session_when_lost(tools: list[BaseTool], mcp_client: MCPAdapter) -> None:
    """Make the tools reopen the agent's MCP session when it was lost.

    A session is lost when its connection dropped (e.g. the MCP server was down) or when the
    server no longer knows it (e.g. it restarted quickly, without the connection dropping).
    A call the server rejected because it doesn't know the session (e.g. it expired after being
    idle) is retried once on the new session: the server never ran it. Other calls that hit an
    expired session aren't retried, as the server may have run them: they tell the model to call
    the tool again, on the new session.
    """
    async def close() -> None:
        try:
            await mcp_client.client.close()
        except Exception as e:
            logging.debug(f"Error closing the MCP session: {e}")

    async def reopen() -> bool:
        logging.warning("MCP session was lost, opening a new one")
        await close()
        try:
            await mcp_client.__aenter__()
            # List the tools on the new session so it has the x-mcp-header map.
            await mcp_client.client.list_tools(cache_mode="bypass")
            return True
        # Don't keep a session without the header map: closing it makes the next call try again.
        except Exception as e:
            logging.warning(f"Could not reopen the MCP session, the MCP server may be unavailable: {e}")
            await close()
            return False
        except BaseException:
            # Not an error but e.g. a cancellation (CancelledError, raised when the user stops the run)
            # or shutdown: close the session too, then let it propagate.
            await close()
            raise

    def reopen_on_lost_session(call):
        async def call_tool(**arguments):
            # FastMCP won't open a new session while the lost one is held, so reopen it first.
            # If that fails, the call reports that the MCP server is unavailable.
            if not mcp_client.client.is_connected():
                await reopen()
            try:
                return await call(**arguments)
            except ToolException as e:
                if _is_expired_session_error(e) and await reopen():
                    logging.warning("Reopened the MCP session after it was lost")
                    if _is_unknown_session_error(e):
                        # Only once: if the new session fails too, the error goes to the model.
                        return await call(**arguments)
                    # In the first block: the tool result middleware only passes that one to the model.
                    # tool_content is langchain.mcp's internal; skip the hint if it isn't the expected shape.
                    content = getattr(e, "tool_content", None)
                    if content and isinstance(content[0], dict) and isinstance(content[0].get("text"), str):
                        content[0]["text"] += (
                            " The connection to the MCP server was lost and has been reopened. Call the tool again."
                        )
                raise
        return call_tool

    for tool in tools:
        # `coroutine` is the async function LangChain awaits when the agent calls the tool (here, the MCP call).
        # Wrap it so a lost session is reopened.
        tool.coroutine = reopen_on_lost_session(tool.coroutine)


def _mcp_sessions(websocket: WebSocket) -> dict[str, MCPAdapter]:
    """Return the WebSocket's held MCP sessions, keyed by agent name, creating the map on first use."""
    sessions = getattr(websocket.state, "mcp_sessions", None)
    if sessions is None:
        sessions = {}
        websocket.state.mcp_sessions = sessions
    return sessions


async def _close_mcp_session(agent_name: str, mcp_client: MCPAdapter) -> None:
    """Close one held MCP session, logging instead of raising so other cleanup still runs.

    Force-closes the client instead of exiting the adapter's context: a reopened session was
    entered from a tool call's task, and FastMCP only lets a context exit from the task that
    entered it.
    """
    try:
        await mcp_client.client.close()
    except Exception as e:
        logging.warning(f"Failed to close MCP session for agent '{agent_name}': {e}")


async def close_mcp_sessions(websocket: WebSocket) -> None:
    """Close every MCP session held open for this WebSocket."""
    sessions = getattr(websocket.state, "mcp_sessions", None)
    while sessions:
        agent_name, session = sessions.popitem()
        await _close_mcp_session(agent_name, session)


async def _list_tools_on_held_session(mcp_client: MCPAdapter, websocket: WebSocket, agent_name: str) -> list:
    """
    Open the MCP adapter until the WebSocket closes, and load the tools on it.

    Tool calls then reuse the session that listed the tools, which is where the MCP SDK keeps
    the map it uses to send x-mcp-header arguments as Mcp-Param-* headers.

    One session is held per agent. When the tools are reloaded (e.g. after an OAuth2 login),
    the new session replaces the agent's previous one, which is closed so stale sessions
    don't pile up until the WebSocket disconnects.
    """
    try:
        await mcp_client.__aenter__()
        tools = await mcp_client.list_tools()
    except BaseException:
        await mcp_client.client.close()
        raise
    _reopen_session_when_lost(tools, mcp_client)

    sessions = _mcp_sessions(websocket)
    previous = sessions.pop(agent_name, None)
    sessions[agent_name] = mcp_client
    if previous is not None:
        await _close_mcp_session(agent_name, previous)
    return tools


def needs_oauth2_login(agent_cfg: AgentConfig, mcp_client: MCPAdapter, error_message: str) -> bool:
    """
    Return True if an OAuth2 agent's MCP server rejected the (missing or expired) token.

    The 401 is read from the client's ``_OAuth2BearerAuth`` because MCP SDK 2 errors
    no longer carry the HTTP status; the message checks are kept as a fallback.
    """
    if agent_cfg.authentication != AuthenticationType.OAUTH2:
        return False
    oauth2_auth = getattr(mcp_client, "oauth2_auth", None)
    error_lower = error_message.lower()
    return (
        (isinstance(oauth2_auth, _OAuth2BearerAuth) and oauth2_auth.unauthorized)
        or "401" in error_message
        or "unauthorized" in error_lower
        or "not authorized" in error_lower
        or "access denied" in error_lower
    )


async def create_mcp_client(agent_config: AgentConfig, websocket: WebSocket | None = None) -> MCPAdapter:
    """
    Create an MCP client for the agent based on the agent configuration.
    
    This function checks the authentication type specified in the agent configuration and
    constructs the appropriate MCP client with the correct URL and headers for connecting 
    to the MCP server.
    
    Args:
        agent_config: The configuration object for the agent, containing authentication details.
        websocket: Optional WebSocket connection used to extract cookies and URL information for Rancher authentication.
                   If not provided, falls back to environment variables only.
    
    Returns:
        MCPAdapter: A configured MCP adapter ready to connect to the server and load its tools.
    
    Note:
        - For Rancher authentication, extracts R_SESS cookie and uses RANCHER_URL
        - Respects INSECURE_SKIP_TLS environment variable to disable TLS certificate verification
        - For BASIC authentication, encodes credentials in the Authorization header
        - For NONE authentication, creates client with no additional headers
    """
    headers = {}
    oauth2_auth = None

    if agent_config.authentication == AuthenticationType.RANCHER:
        if websocket:
            cookies = websocket.cookies
            token = os.environ.get("RANCHER_API_TOKEN", cookies.get("R_SESS", ""))
        else:
            token = os.environ.get("RANCHER_API_TOKEN", "")
        
        mcp_url = os.environ.get("MCP_URL", agent_config.mcp_url)
        if not mcp_url.startswith(("http://", "https://")):
            if os.environ.get('INSECURE_SKIP_TLS', 'false').lower() == 'true':
                mcp_url = "http://" + mcp_url
            else:
                mcp_url = "https://" + mcp_url
        headers = {
            "R_token": token,
        }
    elif agent_config.authentication == AuthenticationType.BASIC:
        mcp_url = agent_config.mcp_url
        try:
            credentials = get_basic_auth_credentials(agent_config.authentication_secret)
            headers = {
                "Authorization": f"Basic {credentials}"
            }
        except Exception as e:
            logging.error(f"Failed to get basic auth credentials: {str(e)}")

    elif agent_config.authentication == AuthenticationType.HEADER:
        mcp_url = agent_config.mcp_url
        try:
            headers = get_header_auth_headers(agent_config.authentication_secret)
        except Exception as e:
            logging.error(f"Failed to get header auth headers: {str(e)}")

    elif agent_config.authentication == AuthenticationType.OAUTH2:
        mcp_url = agent_config.mcp_url

        cookie_name = get_oauth_cookie_names(agent_config.name)["access_token"]
        oauth_token = websocket.cookies.get(cookie_name) if websocket else None

        mcp_url = agent_config.mcp_url
        oauth2_auth = _OAuth2BearerAuth(oauth_token)

    else:
        mcp_url = agent_config.mcp_url

    verify = None
    if os.environ.get('INSECURE_SKIP_TLS', 'false').lower() == "true":
        verify = False

    elif agent_config.ca_bundle_ref:
        try:
            ca_pem = get_ca_cert_from_secret(
                agent_config.ca_bundle_ref.name,
                agent_config.ca_bundle_ref.key,
            )
            verify = build_ca_ssl_context(ca_pem)
        except Exception as e:
            logging.error(f"Failed to load CA cert from secret '{agent_config.ca_bundle_ref.name}': {e}")

    transport = StreamableHttpTransport(mcp_url, headers=headers, auth=oauth2_auth, verify=verify)
    adapter = MCPAdapter(Client(transport))
    # Kept on the adapter so _load_mcp_tools can tell a 401 apart from other connection errors.
    adapter.oauth2_auth = oauth2_auth
    return adapter


def _update_agent_status(agent_cfg: AgentConfig, is_ready: bool, reason: str, message: str):
    """
    Update the status of an AIAgentConfig CRD in Kubernetes.
    
    Args:
        agent_cfg: The agent configuration object
        is_ready: Whether the agent is ready
        reason: Short reason for the status
        message: Detailed message about the status
    """
    # Only update if status has changed
    if agent_cfg.ready == is_ready:
        return
    
    try:
        _load_k8s_config()
        api = client.CustomObjectsApi()
        
        status = {
            'conditions': [{
                'type': 'Ready',
                'status': 'True' if is_ready else 'False',
                'reason': reason,
                'message': message,
                'lastTransitionTime': datetime.now(timezone.utc).isoformat()
            }],
            'phase': 'Ready' if is_ready else 'Failed'
        }
        
        api.patch_namespaced_custom_object_status(
            group='ai.cattle.io',
            version='v1alpha1',
            namespace=NAMESPACE,
            plural='aiagentconfigs',
            name=agent_cfg.name,
            body={'status': status}
        )
        logging.info(f"Updated status for AIAgentConfig '{agent_cfg.name}' to {status['phase']}")
    except Exception as e:
        logging.error(f"Failed to update status for AIAgentConfig '{agent_cfg.name}': {str(e)}")


async def _load_agents_for_user(websocket: WebSocket) -> list[AgentConfig]:
    """
    Load the agent configs the requesting user is allowed to access.

    With RBAC enabled, the scoped list is fetched directly from Rancher (which
    resolves the user's roles and group memberships), so cluster admins see all
    agents and others see only what they're granted. With RBAC disabled, the full
    enabled roster is loaded from the CRDs.

    Fails closed: if the user's identity/permissions cannot be resolved, a
    ``NoAgentAvailableError`` is raised so nothing is exposed.
    """
    if not rbac_enabled():
        return load_agent_configs()

    token = os.environ.get("RANCHER_API_TOKEN", websocket.cookies.get("R_SESS", ""))
    if not token:
        raise NoAgentAvailableError(
            "Unable to determine your identity from the Rancher session. "
            "Please sign in to Rancher again and retry."
        )

    try:
        return await accessible_agent_configs(token)
    except RBACError as e:
        logging.error(f"RBAC resolution failed: {e}")
        raise NoAgentAvailableError(
            "Unable to verify your permissions with Rancher right now. "
            "Please try again shortly or contact your administrator."
        ) from e