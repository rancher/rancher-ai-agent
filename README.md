# AI Assistant for Rancher
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/rancher/rancher-ai-agent/badge)](https://scorecard.dev/viewer/?uri=github.com/rancher/rancher-ai-agent)

## Architecture

The system is composed of a **UI Extension** for user interaction, an **Agent** service for intelligent decision-making, and one or more **MCP Servers** that act as the intermediary between the agent and the Rancher API (or other backends). 

### [Agent](https://github.com/rancher/rancher-ai-agent)

The **Agent** is the orchestrator of the system’s intelligence. It is built on LangGraph and leverages a **Large Language Model (LLM)** as its **reasoning engine**, while the agent itself provides the structure, coordination, and secure execution of actions.

Specialized **child agents** are defined through `AIAgentConfig` CRDs, each backed by its own MCP server. Depending on the agents available to the user, the Agent runs in one of three modes:

- **Single agent** — only one agent is available, so it talks to the user directly.
- **Supervisor** (default for multiple agents) — a ReAct supervisor exposes each child agent as a tool and lets the LLM decide which agent(s) to call and how to combine their answers.
- **Planner** — the request is first broken down into a plan of subtasks, each assigned to a child agent. The plan can optionally be approved by the user, its subtasks are executed sequentially with progress streamed to the UI, and the results are reduced into a single final answer.

#### Enabling Planner Mode

Planner mode and plan approval are disabled by default and can be enabled through the Helm chart values:

```yaml
plan:
  enabled: true        # use the planner instead of the supervisor
planApproval:
  enabled: true        # ask the user to approve multi-step plans before running them
```

#### 🧠 LLM (Reasoning Engine)
- Interprets user inputs expressed in natural language.  
- Performs the **reasoning**: breaks down complex requests into smaller steps.  
- Decides what should happen next (keep reasoning vs. take action).  
- Synthesizes outputs from tools into clear, human-readable responses.  

#### ⚙️ Agent (Orchestrator)
- Wraps the LLM with the **ReAct (Reason + Act)** loop in single-agent and supervisor modes, or with an explicit plan → execute → reduce flow in planner mode.
- Decides when to let the LLM keep reasoning or when to **act** on its instructions, delegating work to the appropriate child agents.  
- Calls external tools (via the MCP Server) as directed by the LLM.  
- Ensures secure interactions by passing the user’s Rancher token to the MCP server for authentication and authorization.  

#### [MCP Server](https://github.com/rancher/rancher-ai-mcp)

The **MCP Server** acts as a secure, controlled gateway between the Agent and the Rancher and Kubernetes APIs. Its functions include:

  * **Exposing Tools**: It provides a set of well-defined, safe tools (API endpoints) that the Agent can call. These tools abstract away the complexity of direct Rancher/Kubernetes API interactions.
  * **Interaction with Rancher**: It translates tool calls from the agent into the appropriate API requests to the Rancher management server, retrieving or modifying resources as needed.

### UI Extension

The **UI Extension** provides the user-facing chat interface within the Rancher dashboard. It is designed to be a seamless part of the Rancher experience and is responsible for:

  * **User Input**: It captures user queries and sends them to the Agent.
  * **Displaying Responses**: It receives responses from the Agent and presents them in a chat-like format.

### UI Tools

The **UI Tools** system allows the AI agent to intelligently select and dispatch specialized UI components (viewers, editors, comparators, etc.) to enhance responses. This is a generic mechanism that can be integrated into any user interface.

For comprehensive documentation on defining, configuring, and using UI tools, see [UI Tools Configuration Guide](app/services/ui_tools/README.md). This covers:
- How to define custom UI tools
- Publishing tools via ConfigMaps
- Filtering tools via WebSocket requests
- Tool validation and schema properties
- Prompt keywords and best practices

## Architecture Documentation

For detailed documentation on the supervisor/child-agents architecture, planner mode, middleware system, and human validation flow, see [ARCHITECTURE.md](ARCHITECTURE.md).

## How It Works (Flow)

1. **User Request → Agent → LLM**  
   The user submits a natural language query through the UI Extension.  
2. **LLM Reasoning**  
   The LLM interprets the request, reasons about the problem, and proposes a plan.  
3. **Agent Acting**  
   If the plan requires external operations, the agent calls the appropriate MCP Server tools.  
4. **LLM Response Formulation**  
   The LLM takes the tool outputs and crafts a coherent, human-readable response.  
5. **Response → User**  
   The answer is returned to the user through the UI Extension.

```mermaid
graph TD
    subgraph "A. User Interaction"
        User[User / Analyst / DevOps]
    end
    subgraph "B. Rancher AI Assistant (Processing)"
        Agent(Agent)
        LLM(LLM local or online)
        MCPServer(MCP Server)
    end
    subgraph "C. Infrastructure"
        Kubernetes(Clusters)
    end
    %% Step 1: User sends intent
    User -- "1. Query " --> Agent
    %% Step 2 & 3: Initial Reasoning Loop
    Agent -- "2. Tool Planning Request" --> LLM
    LLM -- "3. Action Plan (e.g., list_pods tool)" --> Agent
    %% Step 4: Action Execution
    Agent -- "4. Execute Tool via MCP" --> MCPServer
    %% Step 5 & 6: Cluster Interaction
    MCPServer -- "5. Secure Action " --> Kubernetes
    Kubernetes -- "6. Raw Results / Status" --> MCPServer
    %% Step 7: Raw results back to Agent
    MCPServer -- "7. Raw Tool Output" --> Agent
    %% Step 8 & 9: Final Interpretation Loop (Crucial step)
    Agent -- "8. Interpret Raw Output" --> LLM
    LLM -- "9. Formatted Final Answer" --> Agent
    %% Step 10: Final Response to User
    Agent -- "10. Final Conversational Response" --> User
    %% Styles
    style User fill:#e0f2f7,stroke:#1e88e5,stroke-width:2px
    style Agent fill:#d4edda,stroke:#28a745,stroke-width:2px
    style LLM fill:#fff3cd,stroke:#ffc107,stroke-width:2px
    style MCPServer fill:#cce5ff,stroke:#007bff,stroke-width:2px
    style Kubernetes fill:#f8d7da,stroke:#dc3545,stroke-width:2px
```
## Installation

See the [Quick Start guide](https://documentation.suse.com/cloudnative/rancher-ai/1.1.0/en/quick-start.html) for installation instructions.

## A2A (Agent2Agent) endpoint

Liz can be called by other agents over the [A2A protocol](https://a2a-protocol.org). It is off by default; set `A2A_ENABLED=true` to enable it.

| Setting | Purpose |
|---------|---------|
| `A2A_ENABLED` | Mounts the A2A routes when `true`. Needs a Rancher URL (see below); without one A2A stays off and a warning is logged. Helm: `a2a.enabled`. |
| `A2A_BASE_URL` | Externally reachable URL advertised in the Agent Card (falls back to the Rancher URL). Helm: `a2a.baseUrl`. |

* The public Agent Card is at `/.well-known/agent-card.json`. It needs no credentials and doesn't reveal which agents are configured: it has a single generic "Rancher assistant" skill.
* The card offers two ways to authenticate: the OAuth 2 authorization code flow with Rancher (`<rancher>/oidc/authorize` and `<rancher>/oidc/token`), or a Rancher token sent as a Bearer token. The OAuth option needs Rancher's `oidc-provider` feature enabled and an `OIDCClient` registered for the calling client. Liz takes the Rancher URL from `RANCHER_URL`, or else the `internal-server-url` setting, as it does for authentication and RBAC. A2A is not enabled if neither gives a URL.
* Liz checks every token by asking Rancher whether it is a valid session (`/v3/users?me=true`). Rancher accepts the access tokens its OIDC provider issues there, so the OAuth flow needs no extra handling in Liz.
* JSON-RPC is served at `/v1/api/a2a` and needs `Authorization: Bearer <Rancher token>` (or the `R_SESS` cookie). The token is checked against Rancher, and agent access follows the same RBAC rules as the chat.
* Replies are Markdown, as in the chat (tables, code blocks, lists). Text parts from the agents carry `mediaType: text/markdown`, and the card lists `text/markdown` before `text/plain` as an output mode. Liz's own notices, such as errors, are plain text.
* `GetExtendedAgentCard` (authenticated) returns the card with one skill per agent the caller may use, following the same RBAC rules as the chat.
* A2A `contextId` is the chat thread ID. A turn that needs confirmation ends in `input-required`; the caller's next message on the task answers it. Agents that need OAuth2 sign-in end in `auth-required`, which has to be completed in the Rancher UI.
* A2A tasks are stored with the chat history: in PostgreSQL when `storage.enabled` is `true` (using `storage.connectionString`, which must be a `postgresql://` URL), otherwise in memory, where they are lost on restart.

## Chat History
The AI Assistant maintains persistent chat history with REST API endpoints for accessing and managing conversations:
- `GET /api/chats` - List all chat sessions
- `GET /api/chats/{id}/messages` - Retrieve all messages for a specific chat session
- `DELETE /api/chats/{id}` - Delete a specific chat session

See the [OpenAPI spec](openapi.yaml) for full API details.

## Agent Access Control

Users only see the agents they are allowed to access. This is enabled by default and can be turned off with the `aiAgent.rbac.enabled` chart value.

The bundled `liz-user` GlobalRole gives access to all agents. To limit a user to specific agents, bind them to a GlobalRole that lists the allowed agents instead of `liz-user`. Copy the other rules from `liz-user` and replace the `aiagentconfigs` rule with:

```yaml
    - apiGroups:
        - ai.cattle.io
      resources:
        - aiagentconfigs
      verbs:
        - get
        - watch
      resourceNames:
        - rancher
        - fleet
```

Access granted through user and group bindings is combined. Administrators see all agents.

## MCP Authentication Types

The AI Agent supports multiple authentication methods for connecting to MCP servers. The authentication type is configured per agent via the `AIAgentConfig` CRD's `authenticationType` field.

### NONE

No authentication is applied. The agent connects to the MCP server without any credentials. Suitable for MCP servers running locally or behind a network-level security boundary.

```yaml
authenticationType: NONE
```

### RANCHER

Uses the current user's Rancher session token to authenticate with the MCP server. The token is passed in the request headers, allowing the MCP server to enforce Rancher RBAC on behalf of the user.

```yaml
authenticationType: RANCHER
```

### BASIC

HTTP Basic authentication using credentials stored in a Kubernetes secret. The secret must contain `username` and `password` keys.

```yaml
authenticationType: BASIC
authenticationSecret: my-basic-auth-secret
```

### HEADER

Custom header-based authentication. The agent sends a static token (e.g., API key) stored in a Kubernetes secret as a request header to the MCP server.

```yaml
authenticationType: HEADER
authenticationSecret: my-header-auth-secret
```

### OAUTH2

OAuth 2.0 with PKCE (Proof Key for Code Exchange) for MCP servers that implement the OAuth 2.0 authorization framework. It supports:

- **OAuth Discovery**: Automatically discovers authorization and token endpoints from the MCP server's `/.well-known/oauth-authorization-server` metadata.
- **Dynamic Client Registration** (RFC 7591): If no client credentials are provided and the server supports it, the agent registers itself dynamically.
- **Token Refresh**: Before initiating a new authorization flow, the agent attempts to use a stored refresh token to silently obtain a new access token.
- **PKCE Flow**: Uses `S256` code challenge for secure authorization code exchange.

```yaml
authenticationType: OAUTH2
authenticationSecret: my-oauth-secret 

```

**OAuth Secret Format** (when using static credentials):

The Kubernetes secret referenced by `authenticationSecret` should contain:

| Key                | Required | Description                                            |

|--------------------|----------|--------------------------------------------------------|

| `clientID`         | Yes      | The OAuth2 client identifier                           |

| `clientSecret`     | No       | The OAuth2 client secret (for confidential clients)    |

| `scope`            | No       | Space-separated list of OAuth scopes                   |

| `metadata_endpoint`| Yes      | Authorization server metadata endpoint (RFC 8414/OIDC) |


**Flow:**
1. The agent detects a `401 Unauthorized` response from the MCP server.
2. It checks for an existing refresh token and attempts a silent token refresh.
3. If no refresh token is available (or the refresh fails), it initiates the full OAuth flow by sending an authorization URL to the client.
4. The user authenticates in a browser popup.
5. The callback exchanges the authorization code for access and refresh tokens.
6. The agent resumes the original request with the new access token.



