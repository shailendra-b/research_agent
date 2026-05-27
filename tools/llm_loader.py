"""
LLM abstraction layer — loads the configured provider via LangChain.
Supports OpenAI, Anthropic, and Ollama (local).
"""

import logging
import os
from typing import Optional

import yaml
from langchain_core.language_models import BaseChatModel

logger = logging.getLogger(__name__)

# ── API key env vars per provider ─────────────────────────────────────────────
_PROVIDER_KEY_ENV = {
    "openai":    "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def classify_llm_error(exc: Exception, provider: str) -> str:
    """
    Inspect an exception raised by an LLM API call and return a plain-English
    diagnostic string that tells the user exactly what went wrong.

    Covers:
      • Missing / invalid / expired API key  (HTTP 401 / AuthenticationError)
      • Quota exceeded / no balance          (HTTP 429 / 402 / RateLimitError)
      • Network / connection issues
      • Generic fallback
    """
    exc_str  = str(exc)
    exc_low  = exc_str.lower()
    exc_type = type(exc).__name__.lower()

    key_env = _PROVIDER_KEY_ENV.get(provider, "API_KEY")

    # ── Auth / invalid key ────────────────────────────────────────────────────
    auth_signals = (
        "401",
        "authenticationerror",
        "invalid api key",
        "invalid_api_key",
        "incorrect api key",
        "unauthorized",
        "no api key",
        "api key not found",
        "apikey",
    )
    if any(s in exc_low or s in exc_type for s in auth_signals):
        return (
            f"ERROR: API Authentication Error - your {key_env} is missing, invalid, or expired.\n"
            f"  -> Check that {key_env} is set correctly in your .env file.\n"
            f"  -> Original error: {exc_str}"
        )

    # ── Quota / billing / rate-limit ─────────────────────────────────────────
    quota_signals = (
        "429",
        "402",
        "ratelimiterror",
        "rate_limit_exceeded",
        "insufficient_quota",
        "quota exceeded",
        "billing",
        "no balance",
        "credit",
        "overloaded",
        "capacity",
    )
    if any(s in exc_low or s in exc_type for s in quota_signals):
        return (
            f"ERROR: API Quota / Balance Error - you have hit your rate limit or have no remaining credits.\n"
            f"  -> Check your {provider.capitalize()} account billing / usage page.\n"
            f"  -> Original error: {exc_str}"
        )

    # ── Connection / network ─────────────────────────────────────────────────
    conn_signals = (
        "connection",
        "timeout",
        "network",
        "socket",
        "ssl",
        "certificate",
        "apiconnectionerror",
        "connecttimeout",
    )
    if any(s in exc_low or s in exc_type for s in conn_signals):
        return (
            f"ERROR: API Connection Error - could not reach the {provider.capitalize()} API.\n"
            f"  -> Check your internet connection or proxy settings.\n"
            f"  -> Original error: {exc_str}"
        )

    # ── Generic fallback ─────────────────────────────────────────────────────
    return f"ERROR: LLM Error ({provider}): {exc_str}"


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

    # ── Pre-flight API key check ──────────────────────────────────────────────
    key_env = _PROVIDER_KEY_ENV.get(provider)
    if key_env:
        key_val = os.environ.get(key_env, "")
        if not key_val:
            raise ValueError(
                f"ERROR: Missing API key: {key_env} is not set.\n"
                f"  -> Add it to your .env file: {key_env}=<your-key>\n"
                f"  -> Or use a different provider: python main.py --llm ollama"
            )
        masked = key_val[:10] + "..." if len(key_val) > 10 else key_val
        logger.info("Using LLM: provider=%s  model=%s  key=%s", provider, model, masked)
    else:
        logger.info("Using LLM: provider=%s  model=%s  (no API key required)", provider, model)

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
