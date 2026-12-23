import os
import logging

import httpx

from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.language_models.llms import BaseLanguageModel
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_aws import ChatBedrockConverse

from .agent.loader import get_ca_cert_from_secret, build_ca_ssl_context

class LLMManager:
    """
    Singleton manager for language model instances.
    
    This class ensures that only one instance of the language model is created
    and reused throughout the application, avoiding redundant initializations
    and ensuring consistent model configuration.
    """
    _instance: BaseLanguageModel = None

    @classmethod
    def get_instance(cls) -> BaseLanguageModel:
        """
        Retrieves the singleton instance of the language model.
        
        If the instance doesn't exist yet, it initializes it by calling get_llm().
        Subsequent calls return the same instance.
        
        Returns:
            The singleton language model instance.
        """
        if cls._instance is None:
            cls._instance = get_llm()
            logging.info(f"Using model: {cls._instance}")
        return cls._instance

def get_llm(model_override: str | None = None) -> BaseChatModel:
    """
    Selects and returns a language model instance based on environment variables.
    - If the active LLM or the model is not configured, it raises a ValueError.
    - If LLM mocking is enabled, it configures the connections to the mock server.
    
    Args:
        model_override: If provided, use this model name instead of the one from environment variables.

    Returns:
        An instance of a language model.
        
    Raises:
        ValueError: If the active LLM or the model is not configured.
    """

    activeLlm = get_active_llm()
    model = model_override if model_override else get_llm_model(activeLlm)
    
    llm_mock_enabled = os.environ.get("LLM_MOCK_ENABLED", "false").lower() == "true"
    llm_mock_url = os.environ.get("LLM_MOCK_URL", "")
    if llm_mock_enabled:
        logging.info(f"Connecting to LLM Mock server at {llm_mock_url}")

    if activeLlm == "ollama":
        if llm_mock_enabled:
            return ChatOllama(model=model, base_url=llm_mock_url)

        ollama_url = os.environ.get("OLLAMA_URL")
        return ChatOllama(model=model, base_url=ollama_url)
    if activeLlm == "gemini":
        if llm_mock_enabled:
            return ChatGoogleGenerativeAI(
                model=model,
                base_url=llm_mock_url,
                transport="rest"
            )
        if model == "gemini-2.5-flash":
             # Disable thinking budget for gemini-2.5-flash to avoid empty responses due to all tokens being used for thinking budget
             return ChatGoogleGenerativeAI(model=model, thinking_budget=0)
        
        return ChatGoogleGenerativeAI(model=model)
    if activeLlm == "openai":
        if llm_mock_enabled:
            return ChatOpenAI(model=model, base_url=llm_mock_url, stream_usage=True)
        
        openai_url = os.environ.get("OPENAI_URL")
        ca_kwargs = _get_openai_ca_kwargs()
        # langchain-openai only defaults stream_usage on with no custom base URL, proxy or HTTP client.
        if openai_url:
            return ChatOpenAI(model=model, base_url=openai_url, stream_usage=True, **ca_kwargs)
        return ChatOpenAI(model=model, stream_usage=True, **ca_kwargs)
    if activeLlm == "bedrock":
        if llm_mock_enabled:
            os.environ["AWS_ENDPOINT_URL"] = llm_mock_url
        bedrock_url = os.environ.get("BEDROCK_URL")
        if bedrock_url:
            return ChatBedrockConverse(model=model, endpoint_url=bedrock_url)
        return ChatBedrockConverse(model=model)
    if activeLlm == "generic-openai":        
        generic_openai_url = os.environ.get("GENERIC_OPENAI_URL")
        generic_openai_api_key = os.environ.get("GENERIC_OPENAI_API_KEY")

        return ChatOpenAI(model=model, base_url=generic_openai_url, api_key=generic_openai_api_key, stream_usage=True)

    raise ValueError(f"Unsupported LLM provider: {activeLlm}")


# Shared HTTP clients for ChatOpenAI with a custom CA, keyed by (secret name, secret key).
_openai_ca_clients: dict[tuple[str, str], tuple[httpx.Client, httpx.AsyncClient]] = {}


def _get_openai_ca_kwargs() -> dict:
    """
    Builds the HTTP client kwargs for ChatOpenAI when a custom CA is configured.

    The CA is read from the secret referenced by OPENAI_CA_SECRET_NAME (key OPENAI_CA_SECRET_KEY,
    defaults to ``ca.crt``) and trusted in addition to the system CAs. The clients are created
    once and shared by every ChatOpenAI instance; they are closed by ``close_openai_ca_clients``.

    Returns:
        A dict with ``http_client`` and ``http_async_client``, or an empty dict if no CA is
        configured or it could not be loaded.
    """
    secret_name = os.environ.get("OPENAI_CA_SECRET_NAME")
    if not secret_name:
        return {}

    cache_key = (secret_name, os.environ.get("OPENAI_CA_SECRET_KEY") or "ca.crt")
    if cache_key not in _openai_ca_clients:
        try:
            ca_pem = get_ca_cert_from_secret(*cache_key)
            ctx = build_ca_ssl_context(ca_pem)
        except Exception as e:
            logging.error(f"Failed to load OpenAI CA cert from secret '{secret_name}': {e}")
            return {}
        _openai_ca_clients[cache_key] = (httpx.Client(verify=ctx), httpx.AsyncClient(verify=ctx))

    http_client, http_async_client = _openai_ca_clients[cache_key]
    return {
        "http_client": http_client,
        "http_async_client": http_async_client,
    }


async def close_openai_ca_clients() -> None:
    """Closes the shared OpenAI custom-CA HTTP clients, if any were created."""
    for http_client, http_async_client in _openai_ca_clients.values():
        http_client.close()
        await http_async_client.aclose()
    _openai_ca_clients.clear()


def get_llm_with_model(model: str) -> BaseChatModel:
    """Create an LLM instance using the active provider but with a specific model override."""
    return get_llm(model_override=model)


def without_reasoning(llm: BaseChatModel) -> BaseChatModel:
    """
    Returns a copy of the LLM with reasoning ("thinking") disabled.

    Thinking models served by Ollama (e.g. qwen3) reason by default, which adds hundreds of
    hidden tokens to short selection steps. Only ChatOllama is affected; any other LLM is
    returned unchanged, and the original instance is never modified.
    """
    if isinstance(llm, ChatOllama):
        return llm.model_copy(update={"reasoning": False})
    return llm


def get_active_llm() -> str:
    """
    Retrieves the active LLM identifier from environment variables.
    
    Returns:
        The active LLM as a string, or None if not set.
    """
    llm = os.environ.get("ACTIVE_LLM", "")
    
    if llm not in ["ollama", "gemini", "openai", "bedrock", "generic-openai"]:
        raise ValueError("LLM not configured.")

    return llm

def get_llm_model(llm: str) -> str:
    """
    Retrieves the model name from environment variables.
    
    Args:
        llm: The LLM identifier, one of 'ollama', 'gemini', 'openai', 'bedrock', 'generic-openai'.

    Returns:
        The model name as a string.
    """

    model = None

    if llm:
        model = os.environ.get(f"{llm.upper().replace('-', '_')}_MODEL")

    if not model:
        raise ValueError("LLM Model not configured.")

    return model

