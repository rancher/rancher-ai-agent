# AITasks with CIBA: running as a user who approves

This guide shows how to make an `AITaskDefinition` run as a real Rancher user who approves it
with **CIBA** (OpenID Connect Client-Initiated Backchannel Authentication). With CIBA, you don't
copy a long-lived token into a Secret.

The flow is **authorize once, propose, then apply later**:

1. **The approver authorizes the definition once.** The agent sends a CIBA request to the
   approver (`spec.ciba.approver`), and the approver approves it in Rancher or the chat. The agent
   never approves anything itself: it only stores what Rancher returns for that approval (a
   refresh token, in a Secret it owns). Every run (scheduled or "run now") uses it to get a
   short-lived token that acts as the approver, limited by the scopes, without asking again. The
   approver can revoke it at any time, and a change of approver or scopes asks again.
2. **Runs propose changes, they never apply them.** When a run reaches a tool that needs human
   validation, the tool is not run. The change is recorded as a **proposal**, with its diff
   preview, and the run goes on. The run never waits for anyone. The report lists each
   proposal with an *apply prompt*.
3. **A user applies a proposal from the follow-up chat.** The user sends the apply prompt in the
   chat. The agent shows the change, the user confirms it, and it runs with **the user's own**
   permissions, while they watch.

The token's permissions are the **intersection** of the scopes defined by the admin (in the
agent's `OIDCClient`) and the approver's own Rancher permissions. Because runs only propose
changes, the scopes of a definition can be **read-only**.


> **Assumption: refresh tokens.** The agent uses the `refresh_token` returned with the agent
> token to mint a new token for each run. Rancher's CIBA POC doesn't return one yet. Until it
> does, runs work only while the token of the approval is valid
> (`backchannel.tokenExpirationSeconds`). After that, the definition shows `Expired` and must be
> authorized again (step 5).

---

## 1. Prerequisites

- Rancher with the `oidc-provider` and `ciba-authorization` features enabled:

  ```sh
  kubectl patch features.management.cattle.io ciba-authorization --type=merge -p '{"spec":{"value":true}}'
  ```

- The agent deployed with `agenticTask.enabled=true`.
- Shell variables used below:

  ```sh
  export RANCHER=https://rancher.example.com   # Rancher URL, as the agent and you reach it
  export NS=cattle-ai-agent-system
  ```

## 2. Register the agent in Rancher

### 2.1 Create the OIDCClient

The **admin defines the scopes**. Each scope is a fixed set of RBAC rules. The agent can only ask
for these scopes, and a definition can only use these scopes.

```sh
kubectl apply -f - <<'EOF'
apiVersion: management.cattle.io/v3
kind: OIDCClient
metadata:
  name: rancher-ai-agent
spec:
  description: "Rancher AI agent (background AITasks)"
  redirectURIs: ["https://ai-agent.example.invalid/unused"]   # not used by CIBA
  tokenExpirationSeconds: 3600
  refreshTokenExpirationSeconds: 86400
  backchannel:
    agentName: rancher-ai-agent
    tokenExpirationSeconds: 3600     # lifetime of each agent token
    requestExpirationSeconds: 600    # how long the approver has to decide (max 600)
    scopes:
      - name: read-clusters
        description: "Read clusters and workloads (no Secrets)"
        rules:
          - verbs: ["get", "list", "watch"]
            apiGroups: ["ai.cattle.io"]
            resources: ["aiagentconfigs"]
          - verbs: ["get", "list", "watch"]
            apiGroups: ["management.cattle.io", "provisioning.cattle.io"]
            resources: ["clusters"]
          - verbs: ["get", "list", "watch"]
            apiGroups: [""]
            resources: ["nodes", "namespaces", "pods", "pods/log", "events", "services", "configmaps"]
          - verbs: ["get", "list", "watch"]
            apiGroups: ["apps"]
            resources: ["deployments", "replicasets", "statefulsets", "daemonsets"]
EOF
```

> **Note: `aiagentconfigs` access is required for now.** At the start of every run, the agent
> lists the `AIAgentConfig`s with the agent token to find the agents the approver may use. If the
> token's scopes don't allow `get`, `list` and `watch` on `aiagentconfigs` (`ai.cattle.io`), Rancher
> answers 401 and the task fails with *Rancher AIAgentConfig list returned HTTP 401*. So **every
> scope set used by a definition must include this rule** (it is in the scope above). This is a
> temporary requirement: how the agent resolves its agents with an agent token has to be
> reviewed, and the requirement may go away.

### 2.2 Give the client credentials to the agent

The OIDC provider controller sets `status.clientID` and writes the client secret to
`cattle-oidc-client-secrets/<clientID>`:

```sh
CLIENT_ID=$(kubectl get oidcclient rancher-ai-agent -o jsonpath='{.status.clientID}')
CLIENT_SECRET=$(kubectl -n cattle-oidc-client-secrets get secret "$CLIENT_ID" \
  -o jsonpath='{.data.client-secret-1}' | base64 -d)

kubectl -n $NS create secret generic liz-ciba-client \
  --from-literal=client-id="$CLIENT_ID" --from-literal=client-secret="$CLIENT_SECRET"
```

### 2.3 Enable CIBA in the agent

```sh
helm upgrade rancher-ai-agent ./chart/agent -n $NS --reuse-values \
  --set agenticTask.enabled=true \
  --set agenticTask.ciba.enabled=true \
  --set agenticTask.ciba.clientSecretName=liz-ciba-client
```

*Running the agent locally* (e.g. `uvicorn app.main:app`), set the environment variables instead:

```sh
export AGENTIC_TASK_ENABLED=true CIBA_ENABLED=true RANCHER_URL=$RANCHER
export CIBA_CLIENT_ID="$CLIENT_ID" CIBA_CLIENT_SECRET="$CLIENT_SECRET"
unset RANCHER_API_TOKEN   # it overrides the caller's login token, so decisions relayed by the agent fail
```

## 3. Find the approver's user ID

The approver must be given by **ID** (`u-...` or `user-...`), not by username:

```sh
kubectl get users.management.cattle.io \
  -o custom-columns=ID:.metadata.name,USERNAME:.username,NAME:.displayName
```

The approver needs the Rancher permissions the task requires. The scopes only **restrict**
those permissions and never add to them.

## 4. Create a definition that uses CIBA

`spec.ciba` is required: every run of the task uses a token of
this authorization.

The definition **must be in `cattle-ai-agent-system`**: the agent only watches that namespace.
A definition anywhere else is ignored. Its `READY`, `AUTHORIZATION` and `NEXT RUN` columns stay
empty, and nobody is asked to authorize it.

```sh
kubectl apply -f - <<'EOF'
apiVersion: ai.cattle.io/v1alpha1
kind: AITaskDefinition
metadata:
  name: daily-health
  namespace: cattle-ai-agent-system
spec:
  displayName: Daily cluster health
  prompt: add a foo:bar label to all deployments in cattle-fleet-system namespace, and then create a nginx deployment in that namesapce with default values all in the local cluster.
  schedule: "@daily"
  ciba:
    approver: user-c6hlr                       # from step 3
    scopes: [read-clusters]                  # scopes of the OIDCClient
EOF
```

As soon as the definition exists, the agent asks the approver to authorize it. The binding
message is `AITask daily-health: authorize task runs`.

## 5. Approve the definition (once)

Check the request:

```sh
kubectl get aitd daily-health -n $NS                     # AUTHORIZATION column: Pending
kubectl get aitd daily-health -n $NS -o jsonpath='{.status.authorization}' | jq
# {"state":"Pending","approver":"u-abc123","scopes":["read-clusters"],
#  "requestID":"ciba-0123456789abcdef","expiresAt":"...","message":"Waiting for u-abc123 ..."}
```

The approver has up to `requestExpirationSeconds` (at most 10 minutes) to decide. **Only the
approver** can decide. Decisions require the approver's **login token** (`R_SESS`) as a Bearer
token. API keys, kubeconfig tokens and cookies are rejected.

### Decide: (a) through the agent API

The agent relays the decision to Rancher with your token:

```sh
AGENT=https://<agent-host>   # or http://localhost:8000 when running locally
curl -sk -X POST "$AGENT/v1/api/aitaskdefinitions/daily-health/authorization" \
  -H "Cookie: R_SESS=$LOGIN_TOKEN" -H 'Content-Type: application/json' \
  -d '{"decision":"approve"}'          # or "deny"; 204 on success
```

### Decide: (b) directly in Rancher

```sh
curl -sk -H "Authorization: Bearer $LOGIN_TOKEN" "$RANCHER/oidc/ciba/requests" | jq
curl -sk -X POST -H "Authorization: Bearer $LOGIN_TOKEN" -H 'Content-Type: application/json' \
  -d '{"decision":"approve"}' "$RANCHER/oidc/ciba/requests/ciba-0123456789abcdef"
```

Within one poll interval (5 s by default), the definition shows `Authorized`:

```sh
kubectl get aitd daily-health -n $NS -o jsonpath='{.status.authorization.state}'   # Authorized
```

The grant is in the Secret `aitask-grant-daily-health`, owned by the definition. Only the agent
reads it.

### (c) Ask again

If a request is denied, expires, or fails, **it is not asked again automatically**. A change
of `spec.ciba` (approver or scopes) also voids the grant, and a new request is sent. To start
over, use either of these. Both require `patch` on the definition:

```sh
kubectl annotate aitd daily-health -n $NS --overwrite \
  ai.cattle.io/authorize-requested-at="$(date -u +%FT%TZ)"
# or
curl -sk -X POST "$AGENT/v1/api/aitaskdefinitions/daily-health/authorize" -H "Cookie: R_SESS=$LOGIN_TOKEN"
```

## 6. Run it

Scheduled runs start on their own. To run now:

```sh
kubectl annotate aitd daily-health -n $NS --overwrite \
  ai.cattle.io/run-requested-at="$(date -u +%FT%TZ)"
# or
curl -sk -X POST "$AGENT/v1/api/aitaskdefinitions/daily-health/run" -H "Cookie: R_SESS=$LOGIN_TOKEN"

kubectl get ait -n $NS -w
curl -sk "$AGENT/v1/api/aitasks/<task>" -H "Cookie: R_SESS=$LOGIN_TOKEN" | jq '.phase, .result, .output, .proposals'
```

Runs of a definition that is not `Authorized` are skipped. The agent logs the reason, and
`run` returns `409` with the reason.

## 7. Review and apply proposed changes

When a run reaches a tool that needs human validation (`humanValidationTools` of the agent),
the tool is **not run**. The change is recorded as a proposal, and the run continues and
finishes as usual. The task never waits for anyone.

```sh
kubectl get ait <task> -n $NS        # PROPOSALS: 1
curl -sk "$AGENT/v1/api/aitasks/<task>" -H "Cookie: R_SESS=$LOGIN_TOKEN" | jq '.proposals'
# [{"tool":"patchResource","args":{...},"preview":{"type":"update","resource":{...},"payload":{...}},
#   "agent":"rancher","proposedAt":"..."}]
```

The report has a **Proposed changes** section. Each item names the resource, what changes and
why, and has an `Apply prompt:` line.

To apply a proposal:

1. Open the follow-up chat (`/ui?aitask=<task>` in the test UI, or the Rancher UI). It starts
   with the report and the list of proposals.
2. Send the apply prompt (or ask in your own words). The agent rebuilds the change from the
   current state of the cluster and shows it (for example a YAML diff).
3. Confirm it. The change runs **as you**, with your own Rancher permissions, not with the task's
   token or scopes. Anyone who can read the task and has the permissions can apply a proposal,
   not only the approver.

Notes:

- Runs record at most one proposal per resource: if the model proposes a change for the same
  resource again, the new proposal replaces the old one. After `AITASK_MAX_PROPOSALS` proposals
  (10 by default), more are refused, and the model is told to write its report.
- Only tools listed in `humanValidationTools` are proposed. Any other write tool would really run
  during the task, so list every write tool there, or keep the scopes of the definition
  read-only.
- The cluster may have changed since the run. Check the diff shown in the chat before you
  confirm.

## 8. Troubleshooting

| Symptom | Cause / fix |
| :--- | :--- |
| `READY`, `AUTHORIZATION` and `NEXT RUN` are empty (`status` is not set at all) | The agent isn't handling the definition. Check that it is in `cattle-ai-agent-system` (`kubectl get aitd -A`): definitions in other namespaces are ignored. Otherwise check that the agent runs with `agenticTask.enabled=true` (`AGENTIC_TASK_ENABLED=true` locally), and look in its logs for *authorization failed*. |
| `status.authorization.state: Failed`, *Rancher user u-... doesn't exist* | Wrong approver ID. Use the ID from step 3. |
| The request always expires | Nobody approved it in time. If the agent couldn't check the user (no RBAC on `users`), it may also be a wrong approver: Rancher accepts requests for unknown users silently. |
| *CIBA is not enabled in the agent* / *client Secret is not configured* | Step 2.3. The agent retries every minute once it is configured. |
| *Rancher refused the approval request ... too many pending requests* | Rancher allows 3 pending requests per (client, user). Decide or wait for the open ones. |
| *Rancher refused ... invalid_scope* | `spec.ciba.scopes` has a scope that is not in the OIDCClient. |
| *The authorization ... expired / is no longer valid. Authorize it again* | The refresh token was revoked or expired, or Rancher returned none (see the assumption at the top). Use step 5(c). |
| A tool fails with 401 under a CIBA task | Agent tokens only work on Kubernetes and Steve resource APIs (`/k8s/clusters/<id>/...`, `/v1/...`). Tools that call Norman `/v3` (e.g. principal search, token usage) don't work, and neither does the Authorized Cluster Endpoint. |
| *Rancher AIAgentConfig list returned HTTP 401* | The scopes of the definition don't allow reading `aiagentconfigs`. Add the rule to the OIDCClient scopes (see the note in step 2.1) and authorize the definition again (step 5(c)): tokens already issued keep their old scopes. |
| A tool fails with 403 | The scopes don't allow it, or the approver can't do it. Remember that Steve needs `get` and `list`. |
| *Rancher rejected your token for approvals* | Use a login token (`R_SESS`), not an API key. When running the agent locally, unset `RANCHER_API_TOKEN`: it overrides the caller's token. |
| A run was `Failed` with *The run stopped waiting for input* | Something in the run asked for input (e.g. an interrupt that isn't a human validation). AITasks run unattended, so the run is failed instead of waiting. |
| The report says a change was applied, but nothing changed | Runs never apply changes that need human validation. Check `.proposals` and apply the change from the follow-up chat (step 7). |
