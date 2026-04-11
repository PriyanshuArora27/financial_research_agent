"""Unit tests for NetworkGuard."""

import pytest

from financial_research_agent.network_guard import (
    NetworkGuard,
    NetworkPolicyViolationError,
)


def test_localhost_allowed() -> None:
    NetworkGuard.validate_url("http://localhost:11434")


def test_loopback_allowed() -> None:
    NetworkGuard.validate_url("http://127.0.0.1:11434")


def test_external_https_blocked() -> None:
    with pytest.raises(NetworkPolicyViolationError):
        NetworkGuard.validate_url("https://api.openai.com/v1/chat")


def test_external_http_blocked() -> None:
    with pytest.raises(NetworkPolicyViolationError):
        NetworkGuard.validate_url("http://example.com/api")


def test_error_message_contains_hostname() -> None:
    with pytest.raises(NetworkPolicyViolationError, match="example.com"):
        NetworkGuard.validate_url("http://example.com")


def test_config_validator_rejects_external_url() -> None:
    """Settings.ollama.base_url must raise on non-localhost URLs."""
    from pydantic import ValidationError

    from financial_research_agent.config import OllamaConfig

    with pytest.raises(ValidationError):
        OllamaConfig(base_url="https://api.openai.com")


def test_config_accepts_localhost() -> None:
    from financial_research_agent.config import OllamaConfig

    cfg = OllamaConfig(base_url="http://localhost:11434")
    assert cfg.base_url == "http://localhost:11434"


def test_serving_config_rejects_public_host() -> None:
    """ServingConfig.host must reject anything that isn't localhost."""
    from pydantic import ValidationError

    from financial_research_agent.config import ServingConfig

    with pytest.raises(ValidationError):
        ServingConfig(host="0.0.0.0")
