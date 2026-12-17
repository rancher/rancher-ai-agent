package v1alpha1

//go:generate controller-gen crd paths=./... output:crd:dir=../../../chart/agent/templates/crds
import (
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// AIAgentConfigSpec defines the desired state of AIAgentConfig
type AIAgentConfigSpec struct {
	// DisplayName is the name of the AI agent
	// +kubebuilder:validation:Required
	DisplayName string `json:"displayName"`

	// Description provides details about the agent's purpose
	// +optional
	Description string `json:"description,omitempty"`

	// SystemPrompt is the initial system-level instructions for the agent
	// +optional
	SystemPrompt string `json:"systemPrompt,omitempty"`

	// MCPURL is the Model Context Protocol server URL
	// +optional
	MCPURL string `json:"mcpURL,omitempty"`

	// AuthenticationType specifies the authentication method
	// +kubebuilder:validation:Enum=RANCHER;NONE;BASIC;HEADER;OAUTH2
	// +optional
	AuthenticationType string `json:"authenticationType,omitempty"`

	// AuthenticationSecret specifies the authentication secret
	// +optional
	AuthenticationSecret string `json:"authenticationSecret,omitempty"`

	// BuiltIn indicates if this is a built-in agent configuration
	// +optional
	BuiltIn bool `json:"builtIn,omitempty"`

	// Enabled indicates if this agent configuration is enabled
	// +optional
	Enabled bool `json:"enabled,omitempty"`

	// HumanValidationTools lists tools requiring human validation
	// +optional
	HumanValidationTools []string `json:"humanValidationTools,omitempty"`

	// ToolSet specifies a predefined set of tools for the agent
	// +optional
	ToolSet string `json:"toolSet,omitempty"`

	// CABundleRef references a secret key containing a PEM-encoded CA
	// certificate bundle to trust when connecting to this agent's MCP server.
	// The CA is scoped to this agent's connection only.
	// +optional
	CABundleRef *SecretKeyRef `json:"caBundleRef,omitempty"`

	// LLMModel specifies the large language model to use for this agent
	// +optional
	LLMModel string `json:"llmModel,omitempty"`

	// LLMModelEnabled indicates if a custom LLM model is enabled for this agent
	// +optional
	LLMModelEnabled bool `json:"llmModelEnabled,omitempty"`

	// Skills lists the names of AIAgentSkills (scope: agent) available to this agent.
	// An agent needs an MCPURL, at least one skill, or both.
	// +optional
	Skills []string `json:"skills,omitempty"`
}

// SecretKeyRef identifies a key within a Kubernetes secret.
type SecretKeyRef struct {
	// Name is the name of the secret in the agent namespace.
	// +kubebuilder:validation:Required
	Name string `json:"name"`

	// Key is the key inside the secret that holds the data.
	// Defaults to "ca.crt".
	// +optional
	// +kubebuilder:default="ca.crt"
	Key string `json:"key,omitempty"`
}

// AIAgentConfigStatus defines the observed state of AIAgentConfig
type AIAgentConfigStatus struct {
	// Conditions represent the latest available observations of the AIAgentConfig's state
	// +optional
	Conditions []metav1.Condition `json:"conditions,omitempty"`

	// Phase represents the current phase of the agent configuration
	// +optional
	Phase string `json:"phase,omitempty"`
}

// +kubebuilder:object:root=true
// +kubebuilder:subresource:status
// +kubebuilder:resource:scope=Namespaced,shortName=aiac
// +kubebuilder:printcolumn:name="Display Name",type=string,JSONPath=`.spec.displayName`
// +kubebuilder:printcolumn:name="Phase",type=string,JSONPath=`.status.phase`
// +kubebuilder:printcolumn:name="Age",type=date,JSONPath=`.metadata.creationTimestamp`

// AIAgentConfig is the Schema for the aiagentconfigs API
type AIAgentConfig struct {
	metav1.TypeMeta   `json:",inline"`
	metav1.ObjectMeta `json:"metadata,omitempty"`

	Spec   AIAgentConfigSpec   `json:"spec,omitempty"`
	Status AIAgentConfigStatus `json:"status,omitempty"`
}

// +kubebuilder:object:root=true

// AIAgentConfigList contains a list of AIAgentConfig
type AIAgentConfigList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []AIAgentConfig `json:"items"`
}
