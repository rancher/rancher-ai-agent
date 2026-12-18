from .loader import AgentConfig


INTERRUPT_CANCEL_MESSAGE = "tool execution cancelled by the user"

# Marker a child agent is instructed to prefix its reply with when it cannot
# complete an assigned subtask. The planner scans for it to fail the plan.
SUBTASK_FAILED_MARKER = "SUBTASK_FAILED"

class NoAgentAvailableError(Exception):
    """No agent could be made available to the caller.

    The message may carry detail from a failed connection (hosts, ports, response
    text), which suits the logs and the chat UI. ``public_message`` is what may be
    shown to any other caller; pass it whenever the message carries such detail.
    """

    def __init__(self, message: str, public_message: str | None = None):
        super().__init__(message)
        self.public_message = public_message or message

class NeedsOauth2(Exception):
    """Exception raised when OAuth2 authentication is required."""
    agent_cfg: AgentConfig
    
    def __init__(self, agent_cfg: AgentConfig):
        super().__init__(agent_cfg)
        self.agent_cfg = agent_cfg
