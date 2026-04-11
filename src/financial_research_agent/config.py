"""Pydantic settings loaded from config/settings.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, field_validator
from pydantic_settings import BaseSettings

from .network_guard import NetworkGuard, NetworkPolicyViolationError


class OllamaConfig(BaseModel):
    base_url: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"
    gen_model: str = "qwen2.5:1.5b"
    context_window: int = 2048
    temperature: float = 0.1
    timeout_seconds: int = 120

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, v: str) -> str:
        try:
            NetworkGuard.validate_url(v)
        except NetworkPolicyViolationError as exc:
            raise ValueError(str(exc)) from exc
        return v


class RetrievalConfig(BaseModel):
    top_k: int = 4
    mmr_lambda: float = 0.5
    chunk_size: int = 400
    chunk_overlap: int = 60


class AgentsConfig(BaseModel):
    max_tool_calls_per_agent: int = 3
    max_subtasks: int = 4
    confidence_threshold: float = 0.6


class DataConfig(BaseModel):
    corpus_dir: str = "data/corpus"
    chroma_dir: str = "data/chroma"
    eval_dir: str = "data/eval"


class ServingConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000

    @field_validator("host")
    @classmethod
    def validate_host(cls, v: str) -> str:
        try:
            NetworkGuard.validate_url(f"http://{v}")
        except NetworkPolicyViolationError as exc:
            raise ValueError(str(exc)) from exc
        return v


class SmokeTestConfig(BaseModel):
    enabled: bool = False
    max_docs: int = 1
    max_chunks: int = 20


class Settings(BaseSettings):
    ollama: OllamaConfig = OllamaConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    agents: AgentsConfig = AgentsConfig()
    data: DataConfig = DataConfig()
    serving: ServingConfig = ServingConfig()
    smoke_test: SmokeTestConfig = SmokeTestConfig()

    @classmethod
    def from_yaml(cls, path: Path) -> "Settings":
        """Load settings from a YAML file."""
        with open(path) as fh:
            data = yaml.safe_load(fh) or {}
        return cls.model_validate(data)


_settings: Settings | None = None
_settings_path: Path = Path(__file__).parent.parent.parent / "config" / "settings.yaml"


def get_settings() -> Settings:
    """Return the cached singleton Settings instance."""
    global _settings
    if _settings is None:
        if _settings_path.exists():
            _settings = Settings.from_yaml(_settings_path)
        else:
            _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Reset cached settings (for testing)."""
    global _settings
    _settings = None
