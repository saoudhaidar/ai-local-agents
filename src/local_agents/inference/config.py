from pathlib import Path
from urllib.parse import urlparse
from typing import Any
import yaml
from pydantic import BaseModel, Field, field_validator

def validate_loopback_url(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Endpoint must use HTTP or HTTPS")
    if (parsed.hostname or "").lower() not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Inference endpoints must be loopback-only")
    if parsed.username or parsed.password:
        raise ValueError("Do not embed credentials in endpoint URLs")
    return value.rstrip("/")

class ProviderConfig(BaseModel):
    enabled: bool = True
    endpoint: str
    timeout_seconds: float = Field(default=120, gt=0, le=900)

    @field_validator("endpoint")
    @classmethod
    def local_only(cls, value: str) -> str:
        return validate_loopback_url(value)

class ModelConfig(BaseModel):
    provider: str
    model: str
    capabilities: set[str] = Field(default_factory=lambda: {"chat"})

class ResourcePolicy(BaseModel):
    max_concurrent_generations: int = Field(default=1, ge=1, le=4)
    max_concurrent_embeddings: int = Field(default=1, ge=1, le=4)
    prefer_single_resident_generation_model: bool = True
    allow_automatic_cloud_fallback: bool = False

    @field_validator("allow_automatic_cloud_fallback")
    @classmethod
    def no_cloud(cls, value: bool) -> bool:
        if value:
            raise ValueError("Cloud inference fallback is prohibited")
        return value

class AppConfig(BaseModel):
    default_provider: str = "ollama"
    providers: dict[str, ProviderConfig]
    models: dict[str, ModelConfig]
    resource_policy: ResourcePolicy = Field(default_factory=ResourcePolicy)

    @field_validator("providers")
    @classmethod
    def known_providers(cls, value):
        if set(value) - {"ollama", "mlx"}:
            raise ValueError("Only Ollama and MLX local providers are supported")
        return value

def load_config(path: str | Path) -> AppConfig:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text()) or {}
    config = AppConfig.model_validate(raw)
    for alias, model in config.models.items():
        if model.provider not in config.providers:
            raise ValueError(f"Unknown provider for model alias {alias}")
        if not config.providers[model.provider].enabled:
            raise ValueError(f"Disabled provider referenced by model alias {alias}")
    if config.default_provider not in config.providers:
        raise ValueError("Default provider is not configured")
    return config
