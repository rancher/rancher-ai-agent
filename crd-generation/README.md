# AIAgentConfig CRD Generation

Generate the Kubernetes CRD for `AIAgentConfig`.

## Example AIAgentConfig

```yaml
apiVersion: ai.cattle.io/v1alpha1
kind: AIAgentConfig
metadata:
  name: rancher-core-agent
  namespace: cattle-ai-agent-system
spec:
  agent: "Rancher Core Agent"
  description: "AI agent for Rancher management"
  systemPrompt: "You are a helpful assistant for Rancher."
  mcpURL: "http://mcp-server:8080"
  authenticationType: RANCHER
  humanValidationTools:
    - name: "patch_resource"
      type: UPDATE
```

## Example AIAgentSkill

A skill is a single `SKILL.md` (frontmatter + Markdown). The frontmatter `name` must match
the object name. Agents list the skills they can use in `spec.skills`; skills with
`scope: supervisor` are used by the supervisor/planner instead, and must list the agents
they use in `spec.agents` (the skill is hidden from users who can't access all of them).

```yaml
apiVersion: ai.cattle.io/v1alpha1
kind: AIAgentSkill
metadata:
  name: request-new-cluster
  namespace: cattle-ai-agent-system
spec:
  enabled: true
  scope: agent
  content: |
    ---
    name: request-new-cluster
    description: How to request a new downstream cluster. Use when a user asks for a new cluster or asks about cluster sizes or approvals.
    ---
    1. Open a ticket in Jira project PLAT using the "New cluster" template.
    2. Pick a size: small (3 nodes, no approval), medium (5 nodes, team lead approval), large (platform team approval).
    3. The usual turnaround is 2 working days.
---
apiVersion: ai.cattle.io/v1alpha1
kind: AIAgentConfig
metadata:
  name: cluster-requests
  namespace: cattle-ai-agent-system
spec:
  displayName: "Cluster Requests"
  description: "Explains how to request clusters and what the rules are."
  enabled: true
  # No mcpURL: a skills-only agent.
  skills:
    - request-new-cluster
```

## Example supervisor AIAgentSkill

An orchestration procedure that spans several agents. The supervisor and planner only see
its name and description, and load the instructions when a request matches.

```yaml
apiVersion: ai.cattle.io/v1alpha1
kind: AIAgentSkill
metadata:
  name: fix-cves
  namespace: cattle-ai-agent-system
spec:
  enabled: true
  scope: supervisor
  agents:
    - security
    - appco
    - fleet
    - github
  content: |
    ---
    name: fix-cves
    description: Fix CVEs in deployed workloads. Use when a user asks to fix, patch or remediate vulnerabilities.
    ---
    1. Ask `security` which workloads and images are affected by the CVEs.
    2. Ask `appco` whether a fixed version of each affected image is available.
    3. Ask `fleet` which GitRepo deploys each affected workload.
    4. Ask `github` to open a pull request in that repository bumping the image versions. Never patch the cluster directly.
```
