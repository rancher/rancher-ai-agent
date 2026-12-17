"""Pure helpers that read LangGraph ``astream_events`` events.

Shared by every transport adapter (WebSocket, A2A) so each only has to decide how
to serialise the text, interrupts and custom events it gets.
"""

import json
from typing import Any


def should_stream_text(stream: dict) -> bool:
    """
    Determines whether a chat model stream event should be forwarded to the WebSocket.

    Returns False when:
    - The event is tagged ``no-stream``: used by internal LLM calls (e.g. UI-tools
      selection) that should never surface as visible text to the user.
    - The event metadata marks it as coming from the summarization middleware
      (``lc_source == "summarization"``): the SummarizationMiddleware compresses old
      messages in the background and its LLM output is not part of the conversation.
    """
    # Internal calls tagged explicitly as non-streamable
    if "no-stream" in stream.get("tags", []):
        return False

    # Background summarization calls from SummarizationMiddleware
    if stream.get("metadata", {}).get("lc_source") == "summarization":
        return False

    return True


def extract_streaming_text(stream: dict) -> str | None:
    """
    Extracts text content from a chat model stream event.
        
    Args:
        stream: The stream event dictionary from astream_events.
        
    Returns:
        The extracted text content, or None if not applicable.
    """

    
    chunk = stream.get("data", {}).get("chunk")
    if not chunk or not chunk.content:
        return None
    
    return extract_text_from_chunk_content(chunk.content)

def extract_interrupt_value(stream: dict) -> str | None:
    """
    Extracts the interrupt value from a chain stream event.
    
    LangGraph sends interrupt signals through on_chain_stream events with a specific
    structure: data.chunk is a tuple like ("updates", {"__interrupt__": [Interrupt(...)]})
    
    Args:
        stream: The stream event dictionary from astream_events.
        
    Returns:
        The interrupt value string if present, None otherwise.
    """
    data = stream.get("data")
    if not isinstance(data, dict):
        return None
    
    chunk = data.get("chunk")
    if not isinstance(chunk, (list, tuple)) or len(chunk) < 2:
        return None
    
    if chunk[0] != "updates":
        return None
    
    updates = chunk[1]
    if not isinstance(updates, dict):
        return None
    
    interrupts = updates.get("__interrupt__", [])
    if not interrupts:
        return None
    
    value = interrupts[0].value
    if value is None:
        return None
    if isinstance(value, dict):
        return value.get("message") or json.dumps(value)
    if isinstance(value, str):
        return value or None
    return json.dumps(value)
    
# Custom events whose payload is plain text meant for the person reading the answer.
# The planner sends these instead of streaming them, because its LLM calls are tagged
# ``no-stream``. Other custom events (plan progress, sub-agent calls, UI tools) are
# markup for a particular client and are left to the adapter to interpret.
_TEXT_EVENTS = {"planner-direct-reply", "planner-plan-changes"}
_ERROR_EVENT = "planner-error"


def extract_custom_event_text(stream: dict) -> str | None:
    """
    Extracts the text a custom event carries for the reader, if any.

    Returns the text of a planner direct reply, the explanation of plan changes,
    or the message of a planner error, and None for every other custom event.
    """
    name = stream.get("name")
    data = stream.get("data")
    if not isinstance(data, str) or not data:
        return None
    if name in _TEXT_EVENTS:
        return data
    if name == _ERROR_EVENT:
        return _error_message(data)
    return None


def _error_message(data: str) -> str | None:
    """The message inside an ``<error>{"message": ...}</error>`` payload."""
    body = data.removeprefix("<error>").removesuffix("</error>")
    try:
        message = json.loads(body).get("message")
    except (json.JSONDecodeError, AttributeError):
        return None
    return message if isinstance(message, str) and message else None


def extract_text_from_chunk_content(chunk_content: Any) -> str:
    """
    Extracts the text content from a chunk received from the LLM.

    This function handles different formats that LLMs might return:
    1. A list of dictionaries, where each dictionary contains a 'text' key.
       This is common for models like Gemini that might structure their output.
    2. A single dictionary with a 'text' key.
    3. A simple string or other direct content.

    Args:
        chunk_content: The content field from an LLM chunk.

    Returns:
        str: The extracted text content, or an empty string if no text is found.
    """
    if isinstance(chunk_content, list):
        return "".join([item.get("text", "") for item in chunk_content if isinstance(item, dict)])
    elif isinstance(chunk_content, dict) and "text" in chunk_content:
        return chunk_content["text"]
    
    return str(chunk_content) if chunk_content is not None else ""
