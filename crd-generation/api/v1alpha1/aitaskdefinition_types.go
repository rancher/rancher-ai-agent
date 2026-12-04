package v1alpha1

import (
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// AITaskDefinitionSpec defines a recurring (or manual-only) task for Liz.
type AITaskDefinitionSpec struct {
	// DisplayName is the human readable name of the task.
	// +kubebuilder:validation:Required
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=128
	DisplayName string `json:"displayName"`

	// Prompt is the plain-language description of what Liz must do.
	// +kubebuilder:validation:Required
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=8192
	Prompt string `json:"prompt"`

	// Schedule is a cron expression (5 fields) or macro (@hourly, @daily, @weekly, @monthly).
	// Empty means "manual only". CRON_TZ / TZ prefixes are not allowed; use TimeZone.
	// +optional
	// +kubebuilder:validation:MaxLength=256
	// +kubebuilder:validation:XValidation:rule="!self.contains('TZ=')",message="CRON_TZ / TZ prefixes are not allowed in schedule; use timeZone"
	Schedule string `json:"schedule,omitempty"`

	// TimeZone is an IANA time zone name, e.g. "Europe/Madrid". Defaults to UTC.
	// +optional
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=64
	TimeZone *string `json:"timeZone,omitempty"`

	// Suspend stops new scheduled AITasks from being created.
	// +optional
	Suspend bool `json:"suspend,omitempty"`

	// Agents lists the AIAgentConfig names the task may use. Empty means every eligible agent.
	// +optional
	// +listType=set
	// +kubebuilder:validation:MaxItems=64
	// +kubebuilder:validation:items:MinLength=1
	// +kubebuilder:validation:items:MaxLength=253
	Agents []string `json:"agents,omitempty"`

	// CIBA makes the task run as a Rancher user who authorizes it with CIBA. Every run uses an
	// agent token of that authorization, and write steps are approved again by the same user.
	// +kubebuilder:validation:Required
	CIBA CIBAIdentity `json:"ciba"`
}

// AuthorizationStatus is the CIBA grant of an AITaskDefinition.
type AuthorizationStatus struct {
	CIBARequestStatus `json:",inline"`

	// +optional
	State AuthorizationState `json:"state,omitempty"`
	// Approver and Scopes that were (or are being) authorized.
	// +optional
	Approver string `json:"approver,omitempty"`
	// +optional
	Scopes []string `json:"scopes,omitempty"`
	// +optional
	AuthorizedAt *metav1.Time `json:"authorizedAt,omitempty"`
	// +optional
	Message string `json:"message,omitempty"`
}

// AITaskDefinitionStatus defines the observed state of AITaskDefinition.
type AITaskDefinitionStatus struct {
	// Conditions: ScheduleValid (scheduler), Ready (aggregate).
	// +optional
	// +listType=map
	// +listMapKey=type
	Conditions []metav1.Condition `json:"conditions,omitempty"`

	// LastScheduleTime is the last scheduled time that was handled. Owned by the scheduler.
	// +optional
	LastScheduleTime *metav1.Time `json:"lastScheduleTime,omitempty"`

	// NextRunTime is the next scheduled time.
	// +optional
	NextRunTime *metav1.Time `json:"nextRunTime,omitempty"`

	// Authorization is the CIBA grant of spec.ciba. Owned by the agent.
	// +optional
	Authorization *AuthorizationStatus `json:"authorization,omitempty"`
}

// +kubebuilder:object:root=true
// +kubebuilder:subresource:status
// +kubebuilder:resource:scope=Namespaced,shortName=aitd,categories=ai
// +kubebuilder:printcolumn:name="Display Name",type=string,JSONPath=`.spec.displayName`
// +kubebuilder:printcolumn:name="Schedule",type=string,JSONPath=`.spec.schedule`
// +kubebuilder:printcolumn:name="Suspend",type=boolean,JSONPath=`.spec.suspend`
// +kubebuilder:printcolumn:name="Ready",type=string,JSONPath=`.status.conditions[?(@.type=="Ready")].status`
// +kubebuilder:printcolumn:name="Authorization",type=string,JSONPath=`.status.authorization.state`
// +kubebuilder:printcolumn:name="Next Run",type=date,JSONPath=`.status.nextRunTime`
// +kubebuilder:printcolumn:name="Age",type=date,JSONPath=`.metadata.creationTimestamp`
// +kubebuilder:validation:XValidation:rule="size(self.metadata.name) <= 52",message="AITaskDefinition name must be no more than 52 characters"

// AITaskDefinition is the Schema for the aitaskdefinitions API.
type AITaskDefinition struct {
	metav1.TypeMeta   `json:",inline"`
	metav1.ObjectMeta `json:"metadata,omitempty"`

	// +kubebuilder:validation:Required
	Spec   AITaskDefinitionSpec   `json:"spec"`
	Status AITaskDefinitionStatus `json:"status,omitempty"`
}

// +kubebuilder:object:root=true

// AITaskDefinitionList contains a list of AITaskDefinition.
type AITaskDefinitionList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []AITaskDefinition `json:"items"`
}
