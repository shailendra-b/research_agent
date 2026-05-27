"""
LLM abstraction layer — loads the configured provider via LangChain.
Supports OpenAI, Anthropic, and Ollama (local).
"""

import logging
from typing import Optional

import yaml
from langchain_core.language_models import BaseChatModel

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    config_path: str = "config.yaml",
) -> BaseChatModel:
    """
    Load and return a LangChain chat model based on provider config.

    Priority: explicit args > config.yaml > env defaults.

    Args:
        provider: "openai" | "anthropic" | "ollama"
        model: Model name override (e.g. "gpt-4o", "claude-sonnet-4-20250514")
        temperature: Sampling temperature override
        max_tokens: Max tokens override
        config_path: Path to config.yaml

    Returns:
        A LangChain BaseChatModel instance ready for inference.

    Raises:
        ValueError: If provider is unsupported or credentials are missing.
    """
    cfg = load_config(config_path)
    llm_cfg = cfg.get("llm", {})

    provider = provider or llm_cfg.get("provider", "openai")
    model = model or llm_cfg.get("model", "gpt-4o")
    temperature = temperature if temperature is not None else llm_cfg.get("temperature", 0.3)
    max_tokens = max_tokens or llm_cfg.get("max_tokens", 4096)

    logger.info("Loading LLM: provider=%s model=%s", provider, model)

    if provider == "openai":
        from langchain_openai import ChatOpenAI  # noqa: PLC0415

        return ChatOpenAI(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic  # noqa: PLC0415

        return ChatAnthropic(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    elif provider == "ollama":
        from langchain_ollama import ChatOllama  # noqa: PLC0415
        import os

        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return ChatOllama(
            model=model,
            temperature=temperature,
            base_url=base_url,
        )

    else:
        raise ValueError(
            f"Unsupported LLM provider: '{provider}'. "
            "Choose from: openai | anthropic | ollama"
        )
