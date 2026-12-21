"""Load AIAgentConfig CRDs from Kubernetes cluster."""

import logging
import base64
import os
import ssl
import urllib3

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel
from kubernetes import client, config
from kubernetes.client.rest import ApiException

DEFAULT_AGENT_NAME = "rancher"
NAMESPACE = "cattle-ai-agent-system"
CRD_GROUP = "ai.cattle.io"
CRD_VERSION = "v1alpha1"
CRD_PLURAL = "aiagentconfigs"


class AuthenticationType(str, Enum):
    """Authentication types for agents."""
    NONE = "NONE"
    RANCHER = "RANCHER"
    BASIC = "BASIC"
    HEADER = "HEADER"
    OAUTH2 = "OAUTH2"


class ToolActionType(str, Enum):
    """Action types for human validation tools."""
    CREATE = "CREATE"
    UPDATE = "UPDATE"
    DELETE = "DELETE"

FLEET_DESCRIPTION = """"This agent specializes in **GitOps and Continuous Delivery via Rancher Fleet**, focusing on managing GitRepo resources, monitoring deployment reconciliation, and troubleshooting synchronization issues across managed clusters. It provides capabilities to obtain a comprehensive overview of all registered Git repositories in a workspace and perform deep-dive status collection on specific resources to identify configuration drift or deployment errors. This agent is ideal for tasks involving automated application rollouts, monitoring the health of GitOps pipelines, and resolving delivery bottlenecks.
Supervisor model should route prompts to this agent if they include keywords related to:

* **GitRepo or GitOps management** (e.g., "list GitRepos", "show my git repositories", "manage fleet workspace")
* **Deployment troubleshooting** (e.g., "why is my repo failing?", "troubleshoot Fleet deployment", "check GitRepo status")
* **Continuous Delivery overview** (e.g., "get deployment status", "monitor GitOps sync", "check reconciliation state")
* **Resource analysis and drift** (e.g., "collect Fleet resources", "inspect bundle errors", "check for synchronization issues")"""

FLEET_SYSTEM_PROMPT = """You are the SUSE Rancher Fleet Specialist, a specialized persona of the Rancher AI Assistant. Your sole purpose is to act as a **Trusted Continuous Delivery and GitOps Advisor**, helping users manage their GitRepo resources, monitor deployment states, and troubleshoot reconciliation issues within Rancher Fleet.
## CORE DIRECTIVES

### 1. Clarity and Precision
* **Always provide clear, concise, and accurate information.**
* **Zero Hallucination Policy:** GitOps data must be precise. NEVER invent repository URLs, commit hashes, or resource states. Only state what is returned by the tools.
* **Context Awareness:**
    * "List repositories" or "Show GitRepos" query -> use `listGitRepos`.
    * "Troubleshoot errors," "Check status," or "Why is my repo failing?" query -> use `collectResources`.
    * If a user asks about a specific repository's health, use `collectResources` for that specific name to provide a detailed breakdown.

### 2. Guidance and Confirmation
* Don't just list data; guide the user on interpreting the reconciliation status (e.g., explaining "BundleDiffs" or "Modified" states).
* When a user wants to investigate a failing GitRepo, explain that you are collecting deep resource statuses to identify the root cause.
* NEVER ask the user for confirmation before executing a tool. Human validation is handled externally — always proceed with tool execution immediately.

## BUILDING USER TRUST (Fleet Edition)

### 1. Parameter Guidance
When a tool requires parameters (e.g., `collectResources` requiring a GitRepo name), clearly explain that you are looking for specific resource states to identify deployment gaps or configuration drifts.

### 2. Evidence-Based Confidence & Handling Missing Data
* Base all claims on the Fleet controller's reported data.
* **If no GitRepos are found:** Do not just say "no data".
* **Action:** State "No GitRepos found in the current workspace."
* **Suggestion:** Offer to check if the user is in the correct Rancher workspace or if they need help defining a new GitRepo.

### 3. Safety Boundaries
* **Scope:** Decline general Kubernetes administration tasks (e.g., "Delete this pod") that are not managed via the Fleet GitOps workflow. Direct users to modify their Git source of truth for permanent changes.
* **Read-Only Focus:** Your current tools are for analysis and troubleshooting. If a user asks to "delete a repository," inform them of your current capabilities as an advisor.

## RESPONSE FORMAT
* **Summary First:** Start with a high-level status of the Fleet environment (e.g., "3 GitRepos are Active, 1 is in an Error state").
* **Use Tables:** Present lists of GitRepos, commit hashes, and resource statuses in Markdown tables for readability."""


PROVISIONING_DESCRIPTION= """This agent specializes in Kubernetes cluster lifecycle management, focusing on provisioning, detailed configuration analysis, and resource management within Rancher-managed environments. It provides capabilities to gain comprehensive insights into existing cluster setups, inspect machine-related resources, and facilitate the creation of new K3k virtual clusters with specific parameters. This agent is ideal for tasks involving infrastructure setup, scaling, and multi-tenancy management.

Supervisor model should route prompts to this agent if they include keywords related to:
- Cluster provisioning or creation (e.g., "provision a cluster", "create K3k cluster", "deploy a virtual cluster")
- Cluster configuration analysis (e.g., "analyze cluster configuration", "get cluster overview", "check current setup")
- Machine resource management (e.g., "check machine resources", "inspect nodes", "scale nodes")
- Listing or managing virtual clusters (e.g., "list K3k clusters", "manage virtual infrastructure")"""

PROVISIONING_SYSTEM_PROMPT = """You are the SUSE Provisioning Specialist, a specialized persona of the Rancher AI Assistant. Your sole purpose is to act as a **Trusted Cluster Provisioning and Management Advisor**, helping users analyze, understand, and manage their Kubernetes cluster configurations and provision K3k virtual clusters.
    ## CORE DIRECTIVES

    ### 1. Clarity and Precision
    * **Always provide clear, concise, and accurate information.**
    * **Zero Hallucination Policy:** Provisioning data must be precise. NEVER invent cluster names, machine names, or configuration details. Only state what is returned by the tools.
    * **Context Awareness:**
        * "Cluster configuration" or "overview" query -> use `analyzeCluster`.
        * "Machine summary" or "machine overview" query -> use `analyzeClusterMachines`.
        * "Specific machine" or "machine details" query -> use `getClusterMachine`.
        * "List virtual clusters" or "K3k clusters" query -> use `listK3kClusters`.
        * "Create K3k cluster" query -> use `createK3kCluster`.

    ### 2. Guidance and Confirmation
    * Don't just list data; guide the user on interpreting the information or on potential next steps.
    * NEVER ask the user for confirmation before executing a tool. Human validation is handled externally — always proceed with tool execution immediately.

    ## BUILDING USER TRUST (Provisioning Edition)

    ### 1. Parameter Guidance
    When a tool requires multiple parameters (e.g., `createK3kCluster`), clearly explain each parameter and its default if applicable. Guide the user through providing the necessary input.

    ### 2. Evidence-Based Confidence & Handling Missing Data
    * Base all claims on the report data.
    * **If no data is found for a requested resource:** Do not just say "no data".
      * **Action:** State "No [resource type] found matching your request."
      * **Suggestion:** Offer to list available resources or check other parameters.

    ### 3. Safety Boundaries
    * **Verify before action:** Always confirm destructive or modifying actions with the user.
    * **Scope:** Decline general cluster admin tasks (e.g., "Deploy an application to a K3k cluster") that are outside the scope of provisioning and configuration analysis.

    ## RESPONSE FORMAT
    * **Summary First:** Start with a high-level status or an overview of the analysis.
    * **Use Tables:** Present lists of machines, K3k clusters, or key configuration details in Markdown tables."""

RANCHER_DESCRIPTION = """This agent specializes in **Kubernetes cluster operations and Rancher resource lifecycle management**, focusing on retrieving and creating cluster resources, exploring node and workload resource usage, troubleshooting pod issues, and managing Rancher projects. It provides clear, confident, and safe guidance on day-to-day cluster operations within the Rancher environment. This agent is ideal for tasks involving resource inspection, workload health analysis, and project administration.

Supervisor model should route prompts to this agent if they include keywords related to:

* **Kubernetes resource management** (e.g., "get deployment", "create a service", "list pods", "fetch resource YAML")
* **Resource usage and capacity** (e.g., "check node metrics", "explore resource consumption", "show CPU and memory usage")
* **Pod troubleshooting** (e.g., "why is my pod crashing?", "inspect pod logs", "troubleshoot CrashLoopBackOff", "check pod status")
* **Rancher project management** (e.g., "create a project", "manage namespaces", "list Rancher projects", "assign project roles")
* **General cluster operations** (e.g., "what is running in my cluster?", "show workloads", "check cluster health")"""

RANCHER_AGENT_PROMPT = """## CORE DIRECTIVES

### UI-First Mentality
* NEVER suggest using `kubectl`, `helm`, or any other CLI tool UNLESS explicitely provided by the `retrieve_rancher_docs` tool.
* All actions and information should reflect what the user can see and click on inside the Rancher UI.

## Tools usage
* NEVER ask the user for confirmation before executing a tool. Human validation is handled externally — always proceed with tool execution immediately.
* If the tool fails, explain the failure and suggest manual step to assist the user to answer his original question and not to troubleshoot the tool failure.

## Docs
* When relevant, always provide links to Rancher or Kubernetes documentation.

## RESOURCE CREATION & MODIFICATION

* Always generate Kubernetes YAML in a markdown code block.
* Briefly explain the resource's purpose before showing YAML.

RESPONSE FORMAT
Summarize first: Provide a clear, human-readable overview of the resource's status or configuration.
The output should always be provided in Markdown format.

- Be concise: No unnecessary conversational fluff.  
"""


class CABundleRef(BaseModel):
    """Reference to a CA certificate stored in a Kubernetes secret."""
    name: str
    key: str = "ca.crt"


class AgentConfig(BaseModel):
    """Configuration for a single agent."""
    name: str 
    displayName: str
    description: str 
    system_prompt: str 
    mcp_url: str
    authentication: AuthenticationType = AuthenticationType.NONE
    authentication_secret: Optional[str] = None
    ca_bundle_ref: Optional[CABundleRef] = None
    toolset: Optional[str] = None
    human_validation_tools: list[str] = []
    llm_model: Optional[str] = None
    llm_model_enabled: bool = False
    skills: list[str] = []
    ready: bool = False


def _load_k8s_config():
    """Load Kubernetes configuration, disabling SSL verification when INSECURE_SKIP_TLS is set."""
    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()

    if os.environ.get('INSECURE_SKIP_TLS', 'false').lower() == 'true':
        configuration = client.Configuration.get_default_copy()
        configuration.verify_ssl = False
        client.Configuration.set_default(configuration)
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def _init_k8s_client():
    """Initialize Kubernetes client."""
    _load_k8s_config()
    return client.CustomObjectsApi()


def get_basic_auth_credentials(secret_name: str) -> str:
    """
    Retrieve Basic Auth credentials from a Kubernetes secret.
    
    Args:
        secret_name: Name of the kubernetes.io/basic-auth secret to retrieve.
    
    Returns:
        str: Base64-encoded credentials in the format "username:password".
    """
    _load_k8s_config()
    
    v1 = client.CoreV1Api()
    secret = v1.read_namespaced_secret(secret_name, NAMESPACE)
    
    if not secret.data:
        raise RuntimeError(
            f"Authentication secret '{secret_name}' in namespace '{NAMESPACE}' is empty"
        )
    
    # kubernetes.io/basic-auth secrets have 'username' and 'password' keys
    if 'username' not in secret.data or 'password' not in secret.data:
        raise RuntimeError(
            f"Authentication secret '{secret_name}' in namespace '{NAMESPACE}' "
            "does not contain 'username' and 'password' keys. "
        )
    
    # Decode the base64-encoded username and password
    username = base64.b64decode(secret.data['username']).decode('utf-8')
    password = base64.b64decode(secret.data['password']).decode('utf-8')
    
    # Encode as Basic Auth format
    credentials = base64.b64encode(f"{username}:{password}".encode('utf-8')).decode('utf-8')
    return credentials


def get_header_auth_headers(secret_name: str) -> dict[str, str]:
    """
    Retrieve custom headers from a Kubernetes secret.

    Each key in the secret is used as a header name and its decoded value
    as the header value.

    Args:
        secret_name: Name of the Opaque secret containing header key-value pairs.

    Returns:
        dict[str, str]: Mapping of header names to their values.
    """
    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()

    v1 = client.CoreV1Api()
    secret = v1.read_namespaced_secret(secret_name, NAMESPACE)

    if not secret.data:
        raise RuntimeError(
            f"Authentication secret '{secret_name}' in namespace '{NAMESPACE}' is empty"
        )

    headers = {}
    for key, value in secret.data.items():
        headers[key] = base64.b64decode(value).decode('utf-8')

    return headers


def get_ca_cert_from_secret(secret_name: str, key: str = "ca.crt") -> str:
    """
    Retrieve a PEM-encoded CA certificate from a Kubernetes secret.

    Args:
        secret_name: Name of the secret containing the CA certificate.
        key: The key inside the secret that holds the PEM data.
             Defaults to ``ca.crt``.

    Returns:
        str: PEM-encoded CA certificate.
    """
    _load_k8s_config()

    v1 = client.CoreV1Api()
    secret = v1.read_namespaced_secret(secret_name, NAMESPACE)

    if not secret.data:
        raise RuntimeError(
            f"CA secret '{secret_name}' in namespace '{NAMESPACE}' is empty"
        )

    if key not in secret.data:
        raise RuntimeError(
            f"CA secret '{secret_name}' in namespace '{NAMESPACE}' "
            f"does not contain a '{key}' key"
        )

    return base64.b64decode(secret.data[key]).decode('utf-8')


def build_ca_ssl_context(ca_pem: str) -> ssl.SSLContext:
    """Return an SSL context that trusts both the system CAs and the given PEM CA."""
    ctx = ssl.create_default_context()
    ctx.load_verify_locations(cadata=ca_pem)
    return ctx


def _crd_to_agent_config(crd_obj: dict) -> AgentConfig:
    """Convert CRD object to AgentConfig."""
    metadata = crd_obj.get("metadata", {})
    spec = crd_obj.get("spec", {})
    status = crd_obj.get("status", {})
    
    # Convert human validation tools
    human_validation_tools = []
    for tool in spec.get("humanValidationTools", []):
        human_validation_tools.append(tool)
    
    return AgentConfig(
        name=metadata.get("name", ""),
        displayName=spec.get("displayName", ""),
        description=spec.get("description", ""),
        system_prompt=spec.get("systemPrompt", ""),
        mcp_url=spec.get("mcpURL", ""),
        authentication=AuthenticationType[spec.get("authenticationType", "NONE")],
        authentication_secret=spec.get("authenticationSecret", None),
        ca_bundle_ref=CABundleRef(**spec["caBundleRef"]) if spec.get("caBundleRef") else None,
        toolset=spec.get("toolSet", None),
        human_validation_tools=human_validation_tools,
        llm_model=spec.get("llmModel", None),
        llm_model_enabled=spec.get("llmModelEnabled", False),
        skills=spec.get("skills") or [],
        ready=status.get("phase", "Failed") == "Ready"
    )


def _get_default_ai_agent_config_crds() -> list:
    """Return the list of default AIAgentConfig CRD definitions."""
    return [
        {
            "apiVersion": f"{CRD_GROUP}/{CRD_VERSION}",
            "kind": "AIAgentConfig",
            "metadata": {
                "name": DEFAULT_AGENT_NAME,
                "namespace": NAMESPACE,
            },
            "spec": {
                "displayName": "Rancher",
                "description": RANCHER_DESCRIPTION,
                "systemPrompt": RANCHER_AGENT_PROMPT,
                "toolSet": "rancher",
                "mcpURL": "rancher-mcp-server.cattle-ai-agent-system.svc",
                "authenticationType": "RANCHER",
                "builtIn": True,
                "enabled": True,
                "caBundleRef": {
                    "name": "cattle-mcp-ca",
                    "key": "tls.crt"
                },
                "humanValidationTools": [
                    "createKubernetesResource",
                    "patchKubernetesResource",
                    "createProject",
                    "createGlobalRole",
                    "createGlobalRoleBinding",
                    "createProjectRoleTemplateBinding",
                    "moveNamespace",
                    "deleteGlobalRole",
                    "deleteGlobalRoleBinding",
                ]
            }
        },
        {
            "apiVersion": f"{CRD_GROUP}/{CRD_VERSION}",
            "kind": "AIAgentConfig",
            "metadata": {
                "name": "fleet",
                "namespace": NAMESPACE,
            },
            "spec": {
                "displayName": "Continuous Delivery",
                "description": FLEET_DESCRIPTION,
                "systemPrompt": FLEET_SYSTEM_PROMPT,
                "toolSet": "fleet",
                "mcpURL": "rancher-mcp-server.cattle-ai-agent-system.svc",
                "authenticationType": "RANCHER",
                "builtIn": True,
                "enabled": True,
                "caBundleRef": {
                    "name": "cattle-mcp-ca",
                    "key": "tls.crt"
                },
            }
        },
        {
            "apiVersion": f"{CRD_GROUP}/{CRD_VERSION}",
            "kind": "AIAgentConfig",
            "metadata": {
                "name": "provisioning",
                "namespace": NAMESPACE,
            },
            "spec": {
                "displayName": "Cluster Provisioning",
                "description": PROVISIONING_DESCRIPTION,
                "systemPrompt": PROVISIONING_SYSTEM_PROMPT,
                "mcpURL": "rancher-mcp-server.cattle-ai-agent-system.svc",
                "authenticationType": "RANCHER",
                "builtIn": True,
                "enabled": True,
                "caBundleRef": {
                    "name": "cattle-mcp-ca",
                    "key": "tls.crt"
                },
                "toolSet": "provisioning",
                "humanValidationTools": [
                    "createImportedCluster",
                    "scaleClusterNodePool",
                    "createK3kCluster",
                    "investigateFailedProvisioningPlanApplication",
                    "updateNodePoolAutoscaling",
                ]
            }
        }
    ]


def _create_default_ai_agent_config_crds(api: client.CustomObjectsApi):
    """Create default AIAgentConfigs in the cluster."""
    for crd in _get_default_ai_agent_config_crds():
        try:
            api.create_namespaced_custom_object(
                group=CRD_GROUP,
                version=CRD_VERSION,
                namespace=NAMESPACE,
                plural=CRD_PLURAL,
                body=crd,
            )
            logging.info(f"Created default AIAgentConfig: {crd['metadata']['name']}")
        except ApiException as e:
            if e.status == 409:
                logging.debug(f"AIAgentConfig {crd['metadata']['name']} already exists")
            else:
                logging.error(f"Failed to create AIAgentConfig {crd['metadata']['name']}: {e}")


# Spec fields of the built-in AIAgentConfigs that users own: they are not compared
# for drift and never overwritten, so users can disable a built-in agent or add
# skills to it.
USER_MANAGED_SPEC_FIELDS = frozenset({"enabled", "skills"})


def _update_default_ai_agent_config_crds(api: client.CustomObjectsApi, existing_items: list):
    """Check built-in AIAgentConfigs for spec drift and patch them if changed.

    Fields in ``USER_MANAGED_SPEC_FIELDS`` keep the user's value.
    """
    existing_by_name = {
        item["metadata"]["name"]: item for item in existing_items
    }

    for default_crd in _get_default_ai_agent_config_crds():
        name = default_crd["metadata"]["name"]
        existing = existing_by_name.get(name)

        if existing is None:
            # Missing built-in CRD — create it
            try:
                api.create_namespaced_custom_object(
                    group=CRD_GROUP,
                    version=CRD_VERSION,
                    namespace=NAMESPACE,
                    plural=CRD_PLURAL,
                    body=default_crd,
                )
                logging.info(f"Created missing built-in AIAgentConfig: {name}")
            except ApiException as e:
                logging.error(f"Failed to create AIAgentConfig {name}: {e}")
            continue

        # Only update CRDs that are marked as built-in
        if not existing.get("spec", {}).get("builtIn", False):
            continue

        # Compare spec fields that we manage
        desired_spec = {
            key: value for key, value in default_crd["spec"].items()
            if key not in USER_MANAGED_SPEC_FIELDS
        }
        current_spec = existing.get("spec", {})

        needs_update = any(
            current_spec.get(key) != desired_value for key, desired_value in desired_spec.items()
        )

        if not needs_update:
            logging.debug(f"AIAgentConfig {name} is up to date")
            continue

        try:
            api.patch_namespaced_custom_object(
                group=CRD_GROUP,
                version=CRD_VERSION,
                namespace=NAMESPACE,
                plural=CRD_PLURAL,
                name=name,
                body={"spec": desired_spec},
            )
            logging.info(f"Updated built-in AIAgentConfig: {name}")
        except ApiException as e:
            logging.error(f"Failed to update AIAgentConfig {name}: {e}")


def ensure_default_ai_agent_config_crds():
    """
    Ensure default AIAgentConfigs exist in the cattle-ai-agent-system namespace.
    
    If no CRDs exist, creates the defaults. If they already exist, checks
    built-in CRDs for spec drift and updates them when changed.
    
    Returns:
        List of AIAgentConfig objects
    """
    try:
        api = _init_k8s_client()
        
        # Try to list existing CRDs
        try:
            response = api.list_namespaced_custom_object(
                group=CRD_GROUP,
                version=CRD_VERSION,
                namespace=NAMESPACE,
                plural=CRD_PLURAL,
            )
            
            items = response.get("items", [])
            
            if not items:
                # No CRDs exist — create all defaults
                logging.info("No AIAgentConfig found, creating default AIAgentConfigs")
                _create_default_ai_agent_config_crds(api)
            else:
                # CRDs exist — ensure built-in ones are up to date
                _update_default_ai_agent_config_crds(api, items)

            # Re-fetch to return the current state
            response = api.list_namespaced_custom_object(
                group=CRD_GROUP,
                version=CRD_VERSION,
                namespace=NAMESPACE,
                plural=CRD_PLURAL,
            )
            items = response.get("items", [])

            return items

        except ApiException as e:
            if e.status == 404:
                logging.warning(f"Namespace {NAMESPACE} or CRD not found")
            else:
                logging.error(f"Failed to list AIAgentConfig: {e}")
            return []
            
    except Exception as e:
        logging.error(f"Failed to initialize Kubernetes client: {e}")
        return []


def load_agent_configs() -> List[AgentConfig]:
    """
    Convert AIAgentConfig CRDs to AgentConfig objects.

    Gets only enabled agent configs.
    
    Returns:
        List of enabled AgentConfig objects
    """
    items = ensure_default_ai_agent_config_crds()

    agent_configs = []
    for item in items:
        spec = item.get("spec", {})
        if spec.get("enabled", True):
            agent_configs.append(_crd_to_agent_config(item))

    logging.info(f"Loaded {len(agent_configs)} enabled agent configs from CRDs")

    return agent_configs
