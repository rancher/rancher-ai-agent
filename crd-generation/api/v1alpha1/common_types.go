package v1alpha1

import (
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

const (
	// DefaultNamespace is the namespace where AITaskDefinition and AITask objects live.
	DefaultNamespace = "cattle-ai-agent-system"

	// LabelTaskDefinition is set on every AITask with the name of its AITaskDefinition.
	LabelTaskDefinition = "ai.cattle.io/task-definition"
	// LabelTrigger is set on every AITask with the trigger ("scheduled" or "manual").
	LabelTrigger = "ai.cattle.io/trigger"
	// AnnotationScheduledAt holds the RFC3339 scheduled time of scheduled AITasks.
	AnnotationScheduledAt = "ai.cattle.io/scheduled-at"
	// AnnotationRunRequestedAt is set on an AITaskDefinition to request a manual run ("Run now").
	// Every new value creates one AITask with the manual trigger, also copied to that AITask.
	AnnotationRunRequestedAt = "ai.cattle.io/run-requested-at"
	// AnnotationAuthorizeRequestedAt is set on an AITaskDefinition that uses CIBA to (re)start the
	// authorization request: every new value drops the current grant and asks the approver again.
	AnnotationAuthorizeRequestedAt = "ai.cattle.io/authorize-requested-at"
	// LabelTaskGrant marks the Secrets the agent owns with the CIBA grant of an AITaskDefinition.
	LabelTaskGrant = "ai.cattle.io/task-grant"

	TriggerLabelScheduled = "scheduled"
	TriggerLabelManual    = "manual"

	// Condition types on AITaskDefinition.
	ConditionScheduleValid = "ScheduleValid" // set by the scheduler
	ConditionReady         = "Ready"         // aggregate

	// Condition reasons set by the scheduler.
	ReasonInvalidSchedule = "InvalidSchedule"
	ReasonUnknownTimeZone = "UnknownTimeZone"

	// Server-side apply field managers.
	FieldManagerScheduler = "ai-task-scheduler"
	FieldManagerExecutor  = "rancher-ai-agent"

	// MaxTaskDefinitionNameLength keeps "<name>-<unix minutes>" within 63 characters.
	MaxTaskDefinitionNameLength = 52
)

// TaskPhase is the lifecycle phase of an AITask.
// +kubebuilder:validation:Enum=Pending;Running;Succeeded;Failed
type TaskPhase string

const (
	TaskPhasePending   TaskPhase = "Pending" // created, not started yet
	TaskPhaseRunning   TaskPhase = "Running"
	TaskPhaseSucceeded TaskPhase = "Succeeded"
	TaskPhaseFailed    TaskPhase = "Failed"
)

// IsActive reports whether the phase counts as an active AITask.
// An empty phase is treated as Pending.
func (p TaskPhase) IsActive() bool {
	switch p {
	case "", TaskPhasePending, TaskPhaseRunning:
		return true
	}
	return false
}

// IsFinished reports whether the phase is terminal.
func (p TaskPhase) IsFinished() bool {
	switch p {
	case TaskPhaseSucceeded, TaskPhaseFailed:
		return true
	}
	return false
}

// TaskResult is the overall health verdict of a finished AITask.
// +kubebuilder:validation:Enum=Healthy;Warning;Critical
type TaskResult string

const (
	TaskResultHealthy  TaskResult = "Healthy"
	TaskResultWarning  TaskResult = "Warning"
	TaskResultCritical TaskResult = "Critical"
)

// CIBAIdentity makes a task run as a Rancher user who approved it with CIBA (OpenID Connect
// Client-Initiated Backchannel Authentication). The approver authorizes the definition once.
// Write steps that need human validation are not run by the task: they are proposed, and a
// user applies them later from the follow-up chat, as that user.
type CIBAIdentity struct {
	// Approver is the Rancher user ID (e.g. u-abc123) asked to authorize the task. The task
	// runs as this user, limited to Scopes.
	// +kubebuilder:validation:Required
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=256
	// +kubebuilder:validation:Pattern=`^(u|user)-[a-z0-9]+$`
	Approver string `json:"approver"`

	// Scopes are backchannel scopes of the agent's OIDCClient. They define the rules of the
	// tokens the task gets (intersected with the approver's own permissions).
	// +kubebuilder:validation:Required
	// +kubebuilder:validation:MinItems=1
	// +kubebuilder:validation:MaxItems=32
	// +listType=set
	// +kubebuilder:validation:items:MinLength=1
	// +kubebuilder:validation:items:MaxLength=128
	// +kubebuilder:validation:items:Pattern=`^[^\s]+$`
	Scopes []string `json:"scopes"`
}

// AuthorizationState is the state of the CIBA grant of an AITaskDefinition.
// +kubebuilder:validation:Enum=Pending;Authorized;Denied;Expired;Failed
type AuthorizationState string

const (
	AuthorizationPending    AuthorizationState = "Pending"
	AuthorizationAuthorized AuthorizationState = "Authorized"
	AuthorizationDenied     AuthorizationState = "Denied"
	AuthorizationExpired    AuthorizationState = "Expired"
	AuthorizationFailed     AuthorizationState = "Failed"
)

// CIBARequestStatus identifies a pending CIBA request. The request ID is not secret: it is the
// ID the approver decides on with POST /oidc/ciba/requests/{requestID}.
type CIBARequestStatus struct {
	// +optional
	RequestID string `json:"requestID,omitempty"`
	// +optional
	ExpiresAt *metav1.Time `json:"expiresAt,omitempty"`
}
