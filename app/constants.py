import json
import os

CONTEXT_PARAMETERS_SUFFIX = (
    "\n\n  Use the following parameters to populate tool calls when appropriate. \n"
)

INTERRUPT_CANCEL_REPLY = "Previous tool canceled by the user."

# Tag the client includes in a request's ``tags`` to stop the currently running agent execution.
STOP_TAG = "stop"

# Reasons a running execution can be stopped.
STOP_REASON_MESSAGE_MANUAL = "message-manual-stop"
STOP_REASON_PLANNING_MANUAL = "planning-manual-stop"
STOP_REASON_NEW_REQUEST = "new-request"

# Message injected as the tool result when a running execution is stopped by the user.
STOP_CANCEL_REPLY = "Execution stopped by the user."

# Reply closing a stopped turn in the LLM context, so the abandoned request is not resumed on the next turn.
STOP_CONTEXT_REPLY = (
    "The user stopped this request before it completed. It was abandoned: "
    "do not resume or repeat it unless the user asks for it again."
)

# LangGraph store namespace holding AITask outcomes (keyed by AITask uid).
AITASK_STORE_NAMESPACE = ("aitasks",)

# additional_kwargs flag of the messages a follow-up conversation on an AITask starts with.
AITASK_SEED_KWARG = "aitask_seed"

# Label values are at most 63 chars of [a-z0-9.-], starting/ending alphanumeric.
# AITask and AITaskDefinition names are used as label values.
LABEL_VALUE_PATTERN = r"^[a-z0-9]([-a-z0-9.]{0,61}[a-z0-9])?$"


def agentic_tasks_enabled() -> bool:
    """AITask support (controller and endpoints) is enabled with AGENTIC_TASK_ENABLED=true."""
    return os.environ.get("AGENTIC_TASK_ENABLED", "false").lower() == "true"

LABEL_TASK_DEFINITION = "ai.cattle.io/task-definition"
LABEL_TRIGGER = "ai.cattle.io/trigger"
ANNOTATION_SCHEDULED_AT = "ai.cattle.io/scheduled-at"
# Set on an AITaskDefinition to request a manual run ("Run now"). Every new value creates one AITask.
ANNOTATION_RUN_REQUESTED_AT = "ai.cattle.io/run-requested-at"
TRIGGER_SCHEDULED = "scheduled"
TRIGGER_MANUAL = "manual"
# Set on an AITaskDefinition with spec.ciba to (re)start its CIBA authorization. Every new value
# drops the current grant and asks the approver again.
ANNOTATION_AUTHORIZE_REQUESTED_AT = "ai.cattle.io/authorize-requested-at"
# Secrets owned by the agent with the CIBA grant of an AITaskDefinition.
LABEL_TASK_GRANT = "ai.cattle.io/task-grant"
# "via" of validation answers given with CIBA (the approver decided in Rancher or the chat).
VALIDATION_VIA_CIBA = "ciba"
