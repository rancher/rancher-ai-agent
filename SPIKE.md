# Spike: Agentic Tasks (POC)

This document summarizes the proof of concept on the `agentic-tasks` branch and the open questions
to answer before it becomes a real feature.

## Goal

Let Liz run **unattended tasks**: a prompt (for example "check the health of all downstream
clusters and report problems") that runs on a schedule or on demand, with nobody watching. A user
reads the result later in the UI and can ask follow-up questions about it.

## Summary of the POC

Everything is behind the feature flag `AGENTIC_TASK_ENABLED` (Helm: `agenticTask.enabled`).

```
AITaskDefinition ──(schedule or "run now")──▶ AITask ──(executor)──▶ Liz agents ──▶ stored report
                                                                                        │
                       UI / API (read as the calling user, Rancher RBAC) ◀───────────────┘
```

| Concept | What it is |
| :--- | :--- |
| **AITaskDefinition** | The template: prompt, schedule (cron, optional), time zone, allowed agents, suspend flag, and the CIBA approver the task runs as. |
| **AITask** | One run of a definition. Has a phase (`Pending`, `Running`, `Succeeded`, `Failed`) and a result (`Healthy`, `Warning`, `Critical`). Deleted together with its definition. |
| **Report** | The full output of the run, kept in the agent's store (not in the CR, because it can be large). |

### What works

- **Scheduled runs.** Works like a small CronJob: no overlapping runs of the same definition, missed
  runs are not caught up (only a run that is at most 5 minutes late is started), and a run is never
  executed twice.
- **Run now.** `POST /v1/api/aitaskdefinitions/{name}/run` starts a run, also for suspended or
  manual-only definitions. The user needs `patch` on the definition.
- **Unattended execution.** The task uses a single agent or the supervisor, without the planner.
  Liz gets a special prompt: never ask questions, prefer read-only actions, write a structured
  report (with the proposed changes), and end with a `Healthy`/`Warning`/`Critical` verdict.
- **Task identity.** Every definition names a CIBA approver (`spec.ciba`, required): the approver
  (a person, never the agent) approves a CIBA request for the definition once, and every run gets
  a short-lived token derived from that approval. The task only sees and does what that user and the scopes allow. See
  [docs/aitask-ciba.md](docs/aitask-ciba.md).
- **Propose, then apply later.** A run never pauses and never applies a tool that needs human
  validation. It records the change as a **proposal** (with its diff preview) and lists it in the
  report with an *apply prompt* (`status.proposedChanges` counts them). To apply one, a user
  sends the apply prompt in the follow-up chat. The change is shown there and confirmed by the
  user, who watches it run with their own permissions.
- **Follow-up conversation.** A user who can read an AITask can open a private chat about its
  result ("why is cluster X critical?"). There is one conversation per run and per user. It runs
  with the user's own agents and permissions, and shows up in the normal chat list.
- **Read API.** List definitions, list the tasks of a definition, and read one task with its
  report. Access is always checked by Rancher as the calling user.
- **Storage.** Postgres (not validated yet), SQLite (added for the POC, can use a PVC), or in-memory.

### Known limitations

- A run interrupted by a restart is not resumed. Nobody is notified of proposed changes: users
  have to open the task.
- Proposals are applied by re-running the apply prompt, not replayed as-is: the LLM in the chat
  rebuilds the tool call, and the user checks the diff before confirming.
- Only tools listed in an agent's `humanValidationTools` are proposed. Other write tools run
  during the task, so every write tool should be listed there (or the run scopes kept read-only).
- CIBA assumes Rancher returns refresh tokens (its POC doesn't yet). Without them, a definition
  stays usable only until the token of its approval expires.
- Agent tokens (CIBA) only work on Kubernetes/Steve resource APIs: MCP tools that call `/v3` fail.
- No create/update API for definitions (only `kubectl`), no cleanup of old tasks and reports.
- The task uses the same LLM as the chat.

## Try it

Tasks run as a Rancher user who approves them with CIBA. Set up the agent's OIDC client and
create a definition with `spec.ciba` as described in [docs/aitask-ciba.md](docs/aitask-ciba.md),
then:

```sh
# Run it now and follow it
kubectl annotate aitd daily-health -n cattle-ai-agent-system --overwrite \
  ai.cattle.io/run-requested-at="$(date -u +%FT%TZ)"
kubectl get ait -n cattle-ai-agent-system -w
```

The report and its proposals are in `GET /v1/api/aitasks/<task>`. The follow-up chat (where you
apply a proposal by sending its apply prompt) is at `/ui?aitask=<task>` in the test UI.

## Gaps against the v1 scope

| v1 item | Status |
| :--- | :--- |
| Scheduled runs | Done |
| Run now | Done |
| One identity per task | Done: a CIBA approver per definition |
| Non-interactive MCP agents only | Partly: `OAUTH2` agents skipped silently |
| Action level (Report / Propose / Fix) | Partly: Propose (changes are applied later from the chat), no per-definition level |
| Mode (adaptive or single agent) | Done |
| Conversation per task | Partly: per run and per user, no shared conversation per definition |
| Run summary (✅/⚠️/🔴, findings, actions, skipped checks) | Partly: only the verdict is parsed |
| Manage tasks (pause, edit, run now, delete) | Partly: run now and read API, the rest via `kubectl` |
| Notifications | Missing |
| Actions recorded per task and identity | Missing |
| Slack, email, tickets | Missing |
| Admin-only task creation | Missing |

## Open questions

### Delivery (Slack, email, tickets)

Slack and email can be sent by the executor after the run, with credentials in a Secret. Tickets
(Jira, ServiceNow, ...) can use a third-party agent.

- A `spec.delivery` field, so delivery doesn't depend on the prompt?
- When to send: always, only on `Warning`/`Critical`, or only when the result changes?
- What to send: the full report, or a summary with a link to Rancher (less data leaked, no size
  limits)?
- A failed delivery should be recorded, but not fail the task.

### Shared conversation per definition

Today each user has a private conversation per run. A shared conversation per definition (each run
appends its summary, task admins can read it) needs a thread owned by the definition instead of a
user, which the chat doesn't support today.

### Human validation

- Tasks propose changes and never apply them. Should a definition be able to opt into **Fix**
  (apply without a human), and with which safeguards?
- How are users notified that a task has proposals? (A delivery channel, see above.)
- **Stale proposals**: the cluster may change between the run and the apply. Re-running the apply
  prompt rebuilds the diff from the current state, but the change may no longer make sense.

### Postgres storage

The existing Postgres issues must be fixed first. Then: validate the Postgres store, use it to keep
paused runs across restarts, decide whether SQLite stays, and define retention for old tasks and
reports (TTL or last N per definition).

### LLM for tasks

Tasks may need a different model than the chat (cheaper for routine checks, stronger for complex
analysis). Options: a global setting for tasks, or a per-definition model field.

### Limits

Guardrails against runaway cost and loops: max execution time, max tool calls / agent steps, max
concurrent tasks, minimum schedule interval, and max report size. To decide: global defaults vs.
per-definition overrides, and how a hit limit is shown (for example `Failed` with reason
`LimitExceeded` and the partial report).

## Task identity: token Secret vs CIBA

A task must run with a well-defined identity whose Rancher permissions limit what it can see and
do. The **agent's service account can't be used**: it is too privileged, it is not a Rancher user,
and anyone who can create a definition would act with the agent's permissions.

### Option 1: user token in a Secret (prototyped, removed)

AITasks no longer support this: every definition must use CIBA (option 2). Kept here for the
comparison.

An admin creates a dedicated Rancher user with only the roles the task needs, creates an API token
for it, and stores it in a labelled Secret. The definition references the Secret, and every run
uses that token.

**Pros**

- Works today, with no changes in Rancher.
- Simple to understand: the permissions of the task are the roles of that user.
- Fully unattended: nobody has to approve anything for a run to start.

**Cons**

- Long-lived token, stored in the cluster. If the Secret leaks, the token has all the rights of
  that user until it is revoked.
- Manual setup and manual rotation.
- Anyone who can create or edit a definition can reference any labelled Secret, which is privilege
  escalation unless we add a check (for example a webhook that verifies the user may read that
  Secret).
- Approvals for write actions are given by anyone with `patch` on the AITask, but the action is
  still executed with the task's token.

### Option 2: CIBA (implemented, the only identity, with Rancher's CIBA POC)

CIBA (OpenID Connect Client-Initiated Backchannel Authentication) lets the agent ask a named user
for a token; the user approves the request on their own device. Rancher now has a CIBA POC
(`rancher/docs/ciba.md`) and the agent implements it: see [docs/aitask-ciba.md](docs/aitask-ciba.md)
for the setup and the approval steps. The POC returns no refresh token yet; the agent assumes it
will (see Known limitations).

The preferred way to use it: a user **approves once** when the definition is set up. The agent
doesn't approve anything: it only stores the revocable refresh token Rancher returns for the
user's approval (in a Secret it owns) and gets a short-lived token from it for each run, so
scheduled runs stay unattended. Write actions are only proposed. A user applies them later in
the follow-up chat, as themselves, so no write step depends on the approver being available.

**Pros**

- No long-lived token copied by hand: the stored refresh token is bound to a real user, revocable,
  and possibly read-only.
- Runs use short-lived tokens, and rotation can be automatic.
- The task runs as a real person, with a clear audit trail of who authorized it. Changes are
  applied by the user who confirms them in the chat, with their own permissions.
- No privilege escalation through Secret references: the user who grants access is the one whose
  permissions are used.

**Cons**

- CIBA needs to be implemented in Rancher's OIDC provider
- More moving parts: OIDC client registration, refresh tokens, revocation, polling the token endpoint.
- The task stops working if the refresh token expires (for example after a long idle time), the
  user leaves, or the grant is revoked, and someone has to approve again.
- Fixes are never applied by the task: someone has to open the chat and apply them.

### Comparison

| | Token in a Secret | CIBA |
| :--- | :--- | :--- |
| Available | No, removed | Yes, with Rancher's CIBA POC (refresh tokens assumed) |
| Setup | Admin creates a user, a token and a Secret by hand | A user approves once on their device |
| Credential stored | Long-lived Rancher token | Revocable refresh token, short-lived tokens per run |
| Rotation | Manual | Automatic (if the provider rotates refresh tokens) |
| If the Secret leaks | Full rights of the user until revoked | Limited to the grant (read-only if scopes are supported), revocable |
| Task runs as | A dedicated technical user | The user who approved |
| Approving write actions | Anyone with `patch` on the AITask, via chat or `kubectl` | Proposed by the run, applied later by a user in the chat, as that user |
| Unattended scheduled runs | Yes | Yes, while the grant is valid |

