# Architecture

The Rancher AI Agent uses a [subagents](https://docs.langchain.com/oss/python/langchain/multi-agent/subagents) architecture built on LangGraph. Specialized **child agents** are loaded from AIAgentConfig CRDs, each connected to its own MCP server. Depending on how many agents are available to the user and on the deployment configuration, one of three runtime modes is used (see `app/services/agent/factory.py`):

| Mode | When | How it works |
|------|------|--------------|
| **Single agent** | Only one agent is accessible (or only one connects successfully) | The child agent talks to the user directly. |
| **Supervisor** | Two or more agents, planner mode disabled (default) | A ReAct **supervisor agent** wraps each child agent as a LangChain tool; its LLM decides which agent(s) to invoke, coordinates their results, and synthesizes a final response. |
| **Planner** | Two or more agents and `PLAN_ENABLED=true` (Helm value `plan.enabled`) | A **planner agent** first builds an explicit plan of subtasks, each assigned to a child agent, executes them sequentially and then reduces the results into a single answer. See [Planner Mode](#planner-mode). |

Child agents and the supervisor are constructed with the same `create_agent` factory and share a middleware-based extension model for cross-cutting concerns. The planner is a custom LangGraph `StateGraph` that orchestrates the same child agents.

---

## Planner Mode

Planner mode (`app/services/agent/planner/`) trades the supervisor's free-form tool-calling loop for an explicit, user-visible plan. It is useful for multi-step requests that span several agents, where the user benefits from seeing (and optionally approving) what will be done before it runs.

### Graph

```mermaid
graph LR
    START((start)) --> plan
    plan -->|multi-step plan, approval enabled| approval
    plan -->|single subtask or approval disabled| execute
    plan -->|direct reply / failure| summarize
    approval -->|yes| execute
    approval -->|feedback| plan
    approval -->|no| summarize
    execute -->|pending subtasks| execute
    execute -->|all subtasks done| reduce
    execute -->|single subtask done| ui_tools
    execute -->|failed / cancelled / waiting for user| summarize
    reduce --> ui_tools
    ui_tools --> summarize
    summarize --> END((end))
```

| Node | Responsibility |
|------|----------------|
| `plan` | Breaks the user request into an ordered list of subtasks, each assigned to the most suitable child agent. Answers directly when no agent is needed (e.g. a greeting). |
| `approval` | Optionally shows the plan to the user and waits for approval, rejection, or feedback. |
| `execute` | Runs the next pending subtask in its child agent; loops until every subtask is done. |
| `reduce` | Synthesizes the results of all subtasks into a single final answer. |
| `ui_tools` | Selects UI tools for the final answer and attaches them to the reply. |
| `summarize` | Compresses older planner messages once the conversation grows too long. |

### Key Behaviours

- **Agent assignment** — The planner LLM assigns each subtask to exactly one agent, picked from the agents available to the user based on their descriptions. When several agents could handle a subtask, the LLM chooses the one it considers best suited. A subtask assigned to an unknown agent fails.
- **Direct handoff** — A plan with a single subtask is treated as a plain delegation: it skips approval, emits no plan events and returns the child's answer as-is, without the reducer.
- **Sequential execution** — Subtasks run one after another, and each one receives the results of the previous subtasks as context.
- **Subtask evaluation** — After each subtask, an LLM judges whether the child completed it, needs more information from the user (the plan pauses and the user's next message is forwarded to the child), or failed.
- **Plan approval** — When `PLAN_APPROVAL_ENABLED=true` (Helm value `planApproval.enabled`), multi-step plans must be approved by the user first. Answering "yes" runs the plan, "no" cancels it, and any other answer is treated as feedback to regenerate the plan.
- **Failure recovery** — When a subtask fails or is cancelled, the plan stops and the remaining subtasks are not run, since they may depend on it. There is no automatic retry: the user is offered quick actions instead:
  - *Retry the failed step* — resumes the same plan from the failed subtask, keeping the results of the subtasks that already completed.
  - *Restart the whole plan* — re-runs every subtask of the same plan from the beginning.
  - *Request more details about the failure* or *cancel* the plan.
  - Any other message is treated as new information, and a new plan is generated taking the failure into account.
- **Human validation** — Confirmation prompts raised inside a child agent are relayed to the user, just like in supervisor mode (see [Human Validation](#human-validation-human-in-the-loop)).
- **Progress streaming** — The plan and the status of each subtask are streamed to the UI as `<plan>` events, so the user can follow its execution.

---

## Middleware

Middleware intercepts the agent execution lifecycle at specific points — before/after the LLM call, after the full agent turn, or around individual tool calls. They are passed to `create_agent()` via the `middleware=` parameter and execute in order.

This project uses [LangChain's agent middleware system](https://python.langchain.com/docs/how_to/agent_middleware/) (`langchain.agents.middleware`).

### Middleware Types

There are two ways to define middleware: **decorator-based** (factory functions) and **class-based**.

#### Decorator-Based (Factory Functions)

Use decorators from `langchain.agents.middleware` to create middleware as factory functions. Each decorator corresponds to a lifecycle hook:

| Decorator | When it runs | Use case |
|-----------|-------------|----------|
| `@before_model` | Before the LLM is called | Inject system messages, short-circuit the LLM call |
| `@after_model` | After the LLM responds | Enrich or modify the AIMessage |
| `@after_agent` | After the full agent turn (model + tools) completes | Post-processing, dispatching events |
| `@wrap_tool_call` | Wraps each individual tool execution | Validation gates, error handling, artifact processing |

#### Class-Based

Subclass `AgentMiddleware` when your middleware needs custom state fields or multiple hooks in one unit.

### Adding a New Middleware

1. Create a new file in `app/services/agent/middleware/`.
2. Implement the middleware using the appropriate hook type. Import shared constants from `._constants` if needed.
3. Export the middleware from `__init__.py`.
4. Register the middleware in the agent's middleware list (`supervisor.py` or `child.py`) inside the `create_agent()` call.

---

## Chat Events

A Chat Event tells the UI about one step of the work on a request. It is a `<processing-subagent-start>` and a `<processing-subagent-end>` with the same `id`; the end adds the duration and, when known, the tokens. Both are built in `app/services/agent/chat_events.py`.

| `type` | Step | Sent from |
|--------|------|-----------|
| `agent` | An agent runs | `_run_child` (supervisor and planner), `_call_agent` in `app/routers/websocket.py` (an agent that answers without supervisor) |
| `tool` | An MCP tool is called | `human_validation_middleware`, around the real call only |
| `ui-tools` | The UI tools are chosen | `_dispatch_ui_tools_event` |

- A run that pauses for a confirmation is over: the run after the user's answer is a new Event.
- A step that is cancelled (a stop, a new request) sends no end, nor does an agent that fails when it answers without supervisor.
- Events are only streamed, never stored, and never contain the arguments or the result of a tool.
- Thinking has no frame of its own: the model's thoughts are streamed as it writes them, as text between `<think>` and `</think>`, and the UI builds the thinking Event from that text. They stay in the stored messages, but `MemoryManager.fetch_messages` leaves them out of the chat history.

---

## Human Validation (Human-in-the-Loop)

Human validation is the mechanism that pauses tool execution to ask the user for confirmation before performing a sensitive action (e.g. creating or modifying a Kubernetes resource).

### Child Agent Side

The `child_human_validation_middleware` (a `@wrap_tool_call` middleware in `app/services/agent/middleware/human_validation.py`) handles the gate at the child level:

1. Before executing a tool call, it checks if the tool requires human validation. A tool does if it is listed in the agent's `human_validation_tools` configuration, or if the MCP server marks it with `requiresHumanValidation: true` in the tool's `_meta`. `create_child_agent` merges the tools marked by the MCP server into the configured list, so a new tool of the Rancher MCP server doesn't need to be added to the agent configuration.
2. If it is, the middleware invokes the corresponding **planning tool** (`<tool_name>Plan`) to produce a preview of the intended changes (e.g. a diff or resource manifest).
3. It then calls `langgraph.types.interrupt()` with the plan response, pausing the child graph and surfacing the confirmation prompt to the client.
4. When the graph is resumed:
   - If the user responds `"yes"`, the middleware proceeds to execute the real tool and dispatches any associated UI tools (e.g. YAML diff viewers).
   - Otherwise, it returns a cancellation `ToolMessage` (`INTERRUPT_CANCEL_MESSAGE`) and the tool call is skipped.

#### Planning tool contract

A planning tool (`<tool_name>Plan`) must return one of:

- **A plan** — the JSON plan describing the resources to create/update/delete (e.g. a list of `{"type", "resource", "payload"}` entries). This is shown to the user in the confirmation interrupt.
- **An error** — the MCP tool call fails. The middleware returns a `ToolMessage` describing the failure; no interrupt is raised and the real tool is not executed. A result that is not valid JSON is also treated as an error.
- **No changes** — when the requested state already exists, the planning tool returns a JSON object (not a list):

  ```json
  {"type": "no_changes", "message": "role 'project-member' is already granted in project 'p-abc12', no changes needed"}
  ```

  The middleware skips the confirmation interrupt, does **not** execute the real tool, and returns a `ToolMessage` whose content is `message` (falling back to a generic text if `message` is missing), so the model can tell the user that nothing needed to be done.

### Supervisor Side

Because the child agent is invoked via `ainvoke()` (not as a subgraph), a `GraphInterrupt` raised inside it is suppressed and `ainvoke()` returns normally. The supervisor handles this with a two-phase interrupt relay:

1. **Detecting a pending interrupt** — After invoking the child, the supervisor checks `aget_state()` on the child graph. If there are pending interrupts, it re-raises the interrupt at the supervisor level via `langgraph.types.interrupt(child_state.interrupts[0].value)`. This surfaces the confirmation prompt to the client through the supervisor's own graph.

2. **Resuming after user response** — On the next invocation, the supervisor's agent tool (`_invoke`) detects that the child has a pending interrupt (via `aget_state()`). It calls `langgraph.types.interrupt()` at the supervisor level to receive the user's `Command(resume=...)` value, then forwards it to the child graph with `ainvoke(Command(resume=resume_value))`.

3. **Handling cancellation** — If the resumed child returns an `INTERRUPT_CANCEL_MESSAGE`, the supervisor propagates it so that its own `cancel_human_validation_middleware` can end the graph gracefully.

### Cancellation via `cancel_human_validation_middleware`

The `cancel_human_validation_middleware` (`app/services/agent/middleware/cancel_check.py`) is a `@before_model` middleware registered on both the supervisor and child agents. After a human validation interrupt is resumed with a rejection (anything other than `"yes"`), the child returns a `ToolMessage` with `INTERRUPT_CANCEL_MESSAGE` as its content. On the next LLM turn, this middleware detects that the last message is a cancelled tool message and short-circuits the agent — it jumps directly to the `"end"` node with a cancellation reply, preventing any further LLM calls or tool executions.

This relay pattern allows human-in-the-loop confirmations to originate deep inside a child agent while the client interacts exclusively with the supervisor's interrupt surface.

### Planner Side

The planner relays child interrupts the same way: the confirmation prompt is surfaced at the planner level, the user's response is forwarded to the paused child, and a rejection cancels the plan.

---

## RBAC — Role-Based Access Control for Agents

Agent availability is gated by native **Rancher/Kubernetes authorization**, so administrators scope agent access with ordinary GlobalRole rules — no custom permission model in Liz.

### Model

An agent is visible to a user **if that user is allowed to access the corresponding `AIAgentConfig`**. The decision is delegated to Rancher: `rbac.accessible_agent_names(token)` makes a single authenticated call to Rancher. This honors the user's **full identity — user roles and group memberships** — and respects `resourceNames`-scoped grants.

- Cluster admins can access everything → they see all agents by default.
- The bundled `liz-user` role grants access to **all** agents, including custom ones. To restrict a user to specific agents, bind them to a GlobalRole whose `aiagentconfigs` rule (`get`, `watch`) lists the allowed agents via `resourceNames` instead. See [Agent Access Control](README.md#agent-access-control).
- Permissions are additive across user and group bindings.
- A user with no accessible agent gets a "No AI agents are available for your role" error.

