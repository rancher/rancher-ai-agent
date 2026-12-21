# liz-mcp: use Liz from MCP clients

`liz_mcp.py` is a stdio [MCP](https://modelcontextprotocol.io) server that lets MCP clients, such as agent CLIs and IDE assistants, talk to Liz from outside the Rancher UI (see #440).

It connects to the WebSocket the UI uses, through the Rancher API proxy, and logs in with a Rancher API token (no browser login). Liz keeps working as it does in the UI:

- Liz acts with the token owner's Rancher permissions.
- Human validation of changes (`<confirmation-response>`) and plan approval (`<plan>`) still apply. The MCP client must pass the user's answer back with `confirm_liz`.
- Raw tool output (`<mcp-response>`) and UI tags are removed. The client gets Liz's text answer and a short summary of any pending change or plan.

## Tools

| Tool | Description |
|---|---|
| `list_liz_agents` | Lists the Liz agents available to the user and their status. |
| `ask_liz(prompt, chat_id?, agent?)` | Sends a request and returns the `chat_id` and Liz's answer. Pass `chat_id` to continue a chat, including to answer a question Liz asked. Pass `agent` to send the request to one agent. |
| `confirm_liz(chat_id, approve, feedback?)` | Answers a pending confirmation or plan approval: `approve=true` sends `yes`, `approve=false` sends `no`. For plans, `feedback` asks Liz for a new plan. |

## Requirements

- Python 3.11 or later with the `websockets` package (version 13 or later), or [uv](https://docs.astral.sh/uv/), which installs it from the script header.
- A Rancher user with the **Liz (Rancher AI Assistant) User** global role (`liz-user`, created by the chart), plus the Rancher permissions Liz should use.
- An API token for that user (**Account & API Keys → Create API Key**).

| Variable | Description |
|---|---|
| `RANCHER_URL` | Rancher URL, for example `https://rancher.example.com`. |
| `RANCHER_TOKEN` | Rancher API token. |
| `INSECURE_SKIP_TLS` | `true` skips TLS verification (development only). For a private CA, add it to the system trust store or set `SSL_CERT_FILE`. |
| `LIZ_MCP_RAW` | Optional file path; every raw WebSocket frame is appended to it, for debugging. |
| `LIZ_MCP_TIMEOUT` | Longest wait for one Liz turn, in seconds (default 300). After it, the partial answer is returned as a tool error, so the client knows it is incomplete. |
| `LIZ_MCP_PROGRESS_FILE` | Optional file path; progress lines (which agent Liz asked, which resources it read, "still working") are appended to it. Useful with clients that do not show MCP progress notifications: `tail -f` the file. |

## Configure a client

Claude Code:

```console
claude mcp add liz --env RANCHER_URL=https://rancher.example.com --env RANCHER_TOKEN=<token> \
  -- uv run /path/to/clients/mcp/liz_mcp.py
```

Codex CLI (`~/.codex/config.toml`):

```toml
[mcp_servers.liz]
command = "uv"
args = ["run", "/path/to/clients/mcp/liz_mcp.py"]
env = { RANCHER_URL = "https://rancher.example.com", RANCHER_TOKEN = "<token>" }
```

kit (`~/.kit.yml`):

```yaml
mcpServers:
  liz:
    type: local
    command: ["python3", "/path/to/clients/mcp/liz_mcp.py"]
    environment:
      RANCHER_URL: https://rancher.example.com
      RANCHER_TOKEN: "${env://RANCHER_TOKEN}"
```

Add an instruction like this to the client's system prompt, so the model waits for the user before approving changes:

```text
If Liz asks for confirmation or plan approval, show the user exactly what Liz plans
to do and stop. Only call confirm_liz after the user has answered in their own message.
```

## Example

```text
> Ask Liz to scale the deployment web in namespace demo on cluster local to 3 replicas.
  → liz.ask_liz  prompt="Scale the deployment web in namespace demo ..."
  ← chat_id: 13bd...  (answered by Liz agent: rancher)
    Liz is waiting for confirmation of this change:
    - update: Deployment demo/web on cluster local
        replace /spec/replicas = 3

Liz wants to set spec/replicas of demo/web to 3. Apply it? (yes/no)

> yes
  → liz.confirm_liz  chat_id="13bd..." approve=true
  ← Deployment web scaled to 3 replicas; 3/3 pods ready.
```

## Limitations

- liz-mcp cannot complete an OAuth2 login. Agents that need one are marked in `list_liz_agents`.
- With the default `in-memory` chat storage, a pending confirmation is lost when the agent pod restarts. Send the request again.
- Each tool call opens a new WebSocket connection and reconnects to the chat by `chat_id`.
- Progress: when the client sends a `progressToken`, liz-mcp sends `notifications/progress` while Liz works. Not every client sends one, which is why `LIZ_MCP_PROGRESS_FILE` exists.
