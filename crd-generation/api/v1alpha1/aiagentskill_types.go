package v1alpha1

import (
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// AIAgentSkillSpec defines the desired state of AIAgentSkill
// +kubebuilder:validation:XValidation:rule="has(self.scope) && self.scope == 'supervisor' ? has(self.agents) && size(self.agents) > 0 : !has(self.agents) || size(self.agents) == 0",message="agents is required for supervisor skills and not allowed for agent skills"
type AIAgentSkillSpec struct {
	// Enabled indicates if this skill is available to agents
	// +optional
	Enabled bool `json:"enabled,omitempty"`

	// Scope defines who can use the skill: child agents that list it in
	// spec.skills ("agent"), or the supervisor/planner ("supervisor").
	// +kubebuilder:validation:Enum=agent;supervisor
	// +kubebuilder:default=agent
	// +optional
	Scope string `json:"scope,omitempty"`

	// Agents lists the AIAgentConfig names a supervisor skill uses. Required when
	// scope is "supervisor", not allowed otherwise. The skill is only offered to
	// users who can access all of these agents.
	// +optional
	Agents []string `json:"agents,omitempty"`

	// Content is the full SKILL.md, including the YAML frontmatter
	// with the skill name and description.
	// +kubebuilder:validation:Required
	// +kubebuilder:validation:MinLength=1
	Content string `json:"content"`
}

// AIAgentSkillStatus defines the observed state of AIAgentSkill
type AIAgentSkillStatus struct {
	// Conditions represent the latest available observations of the AIAgentSkill's state
	// +optional
	Conditions []metav1.Condition `json:"conditions,omitempty"`

	// Phase is Valid or Invalid
	// +optional
	Phase string `json:"phase,omitempty"`

	// Description is the skill description parsed from the SKILL.md frontmatter
	// +optional
	Description string `json:"description,omitempty"`
}

// +kubebuilder:object:root=true
// +kubebuilder:subresource:status
// +kubebuilder:resource:scope=Namespaced,shortName=aisk
// +kubebuilder:printcolumn:name="Scope",type=string,JSONPath=`.spec.scope`
// +kubebuilder:printcolumn:name="Phase",type=string,JSONPath=`.status.phase`
// +kubebuilder:printcolumn:name="Description",type=string,JSONPath=`.status.description`
// +kubebuilder:printcolumn:name="Age",type=date,JSONPath=`.metadata.creationTimestamp`

// AIAgentSkill is the Schema for the aiagentskills API
type AIAgentSkill struct {
	metav1.TypeMeta   `json:",inline"`
	metav1.ObjectMeta `json:"metadata,omitempty"`

	Spec   AIAgentSkillSpec   `json:"spec,omitempty"`
	Status AIAgentSkillStatus `json:"status,omitempty"`
}

// +kubebuilder:object:root=true

// AIAgentSkillList contains a list of AIAgentSkill
type AIAgentSkillList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []AIAgentSkill `json:"items"`
}
