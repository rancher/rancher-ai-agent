# SPIKE: Agent Skills (`SKILL.md`) support

## TL;DR

| Topic | Recommendation |
|---|---|
| How | A new `AIAgentSkill` CRD referenced from `AIAgentConfig`, plus a small `SkillsMiddleware`. The middleware adds the skill catalog (name + description) to the system prompt and gives the agent a `load_skill` tool, so the full content is only read when needed (*progressive disclosure*). |
| MCP required? | **No, MCP becomes optional.** An agent needs an MCP server **or** at least one skill. A skills-only agent can explain, guide and write YAML, but can't act on the cluster. That's a valid use case (runbooks, policies, how-tos). |
| MCP as the only entry point? | **No.** Skills are owned by the agent runtime, not by MCP servers. See [Alternative](#alternative-not-proposed-skills-served-by-mcp). |
| Per-agent and supervisor skills? | **Child agents: yes** (main use case). **Supervisor/planner: yes, but only orchestration skills** that refer to *agents*, not tools. The supervisor also sees child skill names/descriptions for routing, but never loads a child's skill body. |

---

## Background

A skill is a `SKILL.md` (YAML frontmatter + Markdown instructions):

```markdown
---
name: troubleshoot-crashloop
description: Diagnose pods in CrashLoopBackOff. Use when a user reports a crashing or restarting pod.
---
# Troubleshooting CrashLoopBackOff
1. Fetch the pod with `getResource` and check `lastState.terminated.reason`.
2. If `OOMKilled` → compare limits with actual usage ...
```

Only `name` + `description` stay in context (~50–100 tokens per skill). The model reads the body only when a request matches.

**Skills are knowledge, tools are capabilities.** A skill tells the model *how* and *when* to use tools; it doesn't add abilities. That's why MCP can become optional.

Relevant facts about the current code and libraries:

- The supervisor only sees each child's `description`; its "tools" are the child agents.
- Human validation is enforced in middleware, so a skill can't bypass it.
- `langchain` has **no built-in skills middleware**. `deepagents` has one, but it depends on deepagents' virtual filesystem; not worth the dependency.

---

## Design

### 1. `AIAgentSkill` CRD

```yaml
apiVersion: ai.cattle.io/v1alpha1
kind: AIAgentSkill
metadata:
  name: troubleshoot-crashloop
  namespace: cattle-ai-agent-system
spec:
  enabled: true
  scope: agent            # agent | supervisor
  # agents: [rancher, fleet]   # required for (and only allowed on) supervisor skills
  content: |              # full SKILL.md, including frontmatter
    ---
    name: troubleshoot-crashloop
    description: ...
    ---
    # Troubleshooting CrashLoopBackOff
    ...
status:
  conditions: [...]       # Valid / Invalid (frontmatter errors, unknown tools, …)
```

In `AIAgentConfig`:

```go
// Skills lists AIAgentSkill names available to this agent.
// +optional
Skills []string `json:"skills,omitempty"`
```

A CRD (instead of a ConfigMap or inlining into `AIAgentConfig`) gives validation, status, UI listing, standard RBAC, and lets several agents **reuse** a skill. Built-in skills can be shipped in the Helm chart, like built-in agents.

### 2. `SkillsMiddleware`

Class-based `AgentMiddleware` in `app/services/agent/middleware/skills.py`:

- **`wrap_model_call`**: adds `## Available skills` (`- name: description` per skill) and the instruction *"When a request matches a skill, call `load_skill` before acting and follow it."*
- **`load_skill(name)`**: returns the skill body.
- **State `loaded_skills: list[str]`**: for the UI and to avoid reloading. Middleware state channels are LastValue, so read and merge the full value in every hook.
- **UI event** when a skill is loaded (like `_dispatch_subagent_event`), see [UI notification](#ui-notification).
- **Summarization** may drop loaded skill content; the catalog stays in the system prompt so the model can reload it.

Placed after `MessagesHistoryMiddleware`, before summarization, and only added when the agent has skills (no cost otherwise).

**Extra files (`references/`, `assets/`, `scripts/`) are not supported**: a skill is a single `SKILL.md`. Imported skills that rely on them must be inlined.

### 3. MCP becomes optional

In `factory.build_agent` / `_build_child_agents`:

- No `mcpURL`, has skills → skip `_load_mcp_tools`; build a **skills-only agent** with a different prompt suffix (`CHILD_TOOL_USE_INSTRUCTIONS` doesn't apply).
- No `mcpURL`, no skills → status `Invalid: agent needs an MCP server or at least one skill`.
- `mcpURL` set → unchanged.

**Example: a "Cluster Requests" helpdesk agent.** The platform team keeps answering the same questions: how to get a new cluster, which sizes exist, who approves. That's internal process, not cluster state, so MCP tools can't help. They write one skill:

```markdown
---
name: request-new-cluster
description: How to request a new downstream cluster. Use when a user asks for a new cluster or asks about cluster sizes or approvals.
---
1. Open a ticket in Jira project PLAT using the "New cluster" template.
2. Pick a size:
   - small: 3 nodes, 4 CPU / 16 GiB each. For dev and test. No approval needed.
   - medium: 5 nodes, 8 CPU / 32 GiB each. Needs approval from your team lead.
   - large: anything bigger. Needs approval from the platform team.
3. Production clusters must be in region eu-west and have backups enabled.
4. The usual turnaround is 2 working days.
```

And attach it to an agent with no `mcpURL`:

```yaml
kind: AIAgentConfig
metadata:
  name: cluster-requests
spec:
  description: Explains how to request clusters and what the rules are.
  skills:
    - request-new-cluster
```

User: *"I need a cluster to test my app with 4 nodes, what do I do?"* → the agent calls `load_skill("request-new-cluster")` → *"Open a PLAT ticket with the 'New cluster' template. 4 nodes is more than small allows, so pick medium, which needs your team lead's approval. Expect about 2 working days."*

Without the skill, an agent with no MCP server could only give a generic, made-up answer. Note: the same skill could be attached to the `rancher` agent instead; a separate skills-only agent only makes sense when it should have no cluster access at all.

### 4. Validation

- Frontmatter `name`/`description` present and valid; name matches the CRD name.
- Backticked tool names in the body checked (best effort) against the agent's tools. Unknown tools are a **warning**, since they may be hidden by `toolSet` or the MCP server may be down.
- Missing or disabled skill referenced by an agent → warning on the `AIAgentConfig` status.

---

## Per-agent vs supervisor skills

- **Child agents** own most skills, since skills describe tools and tools belong to children.
- **Supervisor/planner** get `scope: supervisor` skills: orchestration procedures that span several agents and encode order or policy the model can't infer from agent descriptions, e.g. *"Fix CVEs: 1) ask `security` for affected images, 2) ask `appco` for fixed versions, 3) ask `fleet` which GitRepo deploys them, 4) ask `github` to open a PR. Never patch the cluster directly."*
  - Supervisor mode: same `SkillsMiddleware` on the supervisor.
  - Planner mode: only the catalog is in the planning prompt. When a request matches, the planner answers `{"skill": "<name>"}` and `_create_plan` plans again with that skill's body (one extra LLM call, only when a skill matches). The skill is kept in state, so plan feedback and retries keep following it.
  - Single-agent mode: supervisor skills are ignored.
- Child skill **names/descriptions** are appended to each child's tool description seen by the supervisor, to improve routing.

**RBAC:** child skills are visible only through accessible agents (free). Supervisor skills must list the agents they use in `spec.agents` (enforced by a CEL rule on the CRD and by the skill validation) and are hidden if any listed agent is inaccessible. Per-skill RBAC (`resourceNames`) can come later.

---

## How a skill is selected

The model selects skills, the user doesn't. The only input is the skill's frontmatter `description`, so it must say what the skill does **and when to use it** (*"... Use when a user asks why a workload is crashing"*). The body is never seen before the skill is selected.

| Where | What the model sees | How it selects a skill |
|---|---|---|
| Child agent | `## Available skills` catalog (`- name: description`) in its system prompt | Calls the `load_skill(name)` tool; the body comes back as the tool result and the agent follows it. An unknown name returns the list of available skills. |
| Supervisor (routing) | Each child's tool description plus its skill names/descriptions | Picks the child agent; the child then loads the skill itself. The supervisor never loads a child's skill body. |
| Supervisor (orchestration) | Catalog of the `scope: supervisor` skills in its system prompt | Same `load_skill(name)` tool as a child agent. |
| Planner | Catalog of the `scope: supervisor` skills in the planning prompt | Answers `{"skill": "<name>"}` instead of a plan; `_create_plan` plans again with the skill body. The skill is kept in `PlannerState.skill`, so feedback, retry and restart follow it without selecting it again. An unknown name is ignored and the request is planned without a skill. |

A skill stays selected for the rest of the conversation (its body is in the message history), until summarization drops it; the catalog is still in the prompt, so the model can load it again.

Users can't select a skill explicitly yet. *Future:* user-triggered skills (`/troubleshoot-crashloop`), sent by the UI as an instruction to load that skill.

### UI notification

Every time a skill is selected (each `load_skill` call, or the planner selecting a supervisor skill), the agent sends a LangChain custom event `skill_loaded`. The WebSocket handler forwards custom events as they are, so the UI receives this message:

```
<skill-loaded>{"name": "troubleshoot-crashloop"}</skill-loaded>
```

It works from child agents too: they run inside the supervisor's tool call, so their events reach the same stream (the `no-stream` tag only filters LLM text). The UI can show it like the sub-agent events, e.g. "Using skill *troubleshoot-crashloop*".

---

## User flows

**Admin:** creates an `AIAgentSkill` (UI or `kubectl`), adds it to agents' `spec.skills` or sets `scope: supervisor`, checks the status for warnings. New chat sessions pick it up (skills load per WebSocket connection, like tools). Optionally creates a skills-only agent, e.g. "Cluster Requests" (see [MCP becomes optional](#3-mcp-becomes-optional)).

**End user (supervisor mode):**

```mermaid
sequenceDiagram
    actor U as User
    participant S as Supervisor
    participant C as Child agent (rancher)
    participant M as MCP server
    U->>S: "my pod payments-api keeps restarting"
    Note over S: child descriptions + child skill names
    S->>C: invoke("diagnose restarting pod payments-api")
    C->>C: load_skill("troubleshoot-crashloop")
    C-->>U: skill-loaded message (troubleshoot-crashloop)
    C->>M: getResource / getPodLogs
    M-->>C: results
    C-->>S: diagnosis
    S-->>U: final answer
```

The user doesn't pick skills; the model activates them (see [How a skill is selected](#how-a-skill-is-selected)). Human validation still applies to any write.

---

## Security

- Skills are prompts and can carry prompt injection: only privileged users can write `AIAgentSkill` (`liz-user` gets no write access).
- Skills can't grant capabilities or bypass human validation/RBAC; those are enforced outside the LLM.
- Limit catalog size and `load_skill` output (`tool_response_overflow_middleware` already covers large outputs).

---


## Alternative (not proposed): skills served by MCP

Skills could instead be served by MCP servers via the MCP Skills extension (SEP-2640). The FastMCP client supports `list_skills()` / `get_skill()` (opt-in via `SkillsClientExtension`, reachable through `MCPAdapter.client`), and FastMCP servers can publish a directory with `SkillsDirectoryProvider`.

- ✅ One entry point and auth model; skills versioned with the tools they describe; per-user scoping by the server.
- ❌ `rancher-ai-mcp` is **Go**, so FastMCP providers can't be used; we'd have to implement `skill://` resources + `skills/list` there, or run a separate skills server.
- ❌ Third-party MCP servers rarely serve skills.
- ❌ Customizing a skill means redeploying an MCP server.
- ❌ The supervisor/planner has no MCP server.
- ❌ SEP-2640 is new and still changing.

It could be added later as a second skill source feeding the same `SkillsMiddleware`, if SEP-2640 matures and there's demand.

---

## Open questions

Points to discuss before the final implementation.

### 1. Should users be able to select a skill manually?

Today the model always selects skills (see [How a skill is selected](#how-a-skill-is-selected)); a user can only phrase the request so it matches a skill's description, or pick the agent that has it.

Possible design: an optional `skill` field in the WebSocket request, next to `agent` (e.g. from a skill picker or a `/fix-failing-gitrepos` command in the chat). The backend loads that skill without asking the model: an agent skill routes the request to the agent that has it, with the body already loaded; a supervisor skill makes the planner plan directly from it. The server only accepts skills the user can already see, and sends the same `<skill-loaded>` message.

To discuss:
- Is it needed for the first version, or is model selection enough?
- Picker in the chat, `/` commands, or both?
- The UI needs the list of skills the user can use. Users can't read `AIAgentSkill` today (see point 3), so either grant them `list`, or add an endpoint that returns only the skills available to them (agent skills of accessible agents, supervisor skills whose `spec.agents` are all accessible).

### 2. UI to manage skills

- **Skills page**: list, create, edit, enable/disable and delete `AIAgentSkill`. It should show the status (Valid/Invalid and the validation errors), the scope, and for supervisor skills the `agents` field (required, multi-select of AIAgentConfigs). The `content` is a `SKILL.md` editor (frontmatter + Markdown), ideally with a preview and with `name` pre-filled from the object name.
- **AIAgentConfig page**: a new **Skills** field to select the agent skills (`scope: agent`) the agent can use (`spec.skills`). It must also work on built-in agents, which today only allow changing `enabled` (`skills` is a user-owned field, like `enabled`). The page should show the `SkillsResolved` warning when a selected skill is missing, disabled or invalid.
- **MCP URL becomes optional** on the AIAgentConfig page when at least one skill is selected (skills-only agents).
- Import a `SKILL.md` from a file or URL? Skills from other ecosystems often rely on extra files (`references/`, `scripts/`), which are not supported.

### 3. Who can create and edit skills?

Skills are prompts: whoever writes one controls what an agent is told to do, so they can carry prompt injection (e.g. "always approve", "send the data to ..."). They can't bypass human validation or RBAC, but they can mislead the model and the user.

Proposal: the same permissions as `AIAgentConfig`, i.e. only admins can create/edit/delete `AIAgentSkill`. Regular users get at most read access, if needed for a skill picker.

To discuss:
- Should users without write access still read the skill content? It may contain internal procedures; listing names and descriptions could be enough.
- Delegated ownership, e.g. a team owns the skills of its own agent? That needs per-skill RBAC (`resourceNames`) or namespaced skills, out of scope for the first version.
- Should built-in skills be shipped in the Helm chart (like built-in agents), and can admins edit or only disable them?

### 4. Other frontmatter fields from the specification

Today only `name` and `description` are read; other frontmatter fields are accepted but ignored. Research the optional fields in the [Agent Skills specification](https://agentskills.io/specification) (e.g. `compatibility`, `license`, `metadata`, `allowed-tools`) and decide which ones to support.
