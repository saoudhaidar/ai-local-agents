import pytest
from pydantic import ValidationError
from local_agents.inference.config import ProviderConfig, ResourcePolicy, load_config

def test_rejects_non_loopback_endpoint():
    with pytest.raises(ValidationError):
        ProviderConfig(endpoint="https://api.example.com")

def test_rejects_cloud_fallback():
    with pytest.raises(ValidationError):
        ResourcePolicy(allow_automatic_cloud_fallback=True)

def test_loads_example_config():
    cfg = load_config("config/models.example.yaml")
    assert cfg.default_provider == "ollama"
