import os
import pytest
from local_agents.inference.config import load_config
from local_agents.inference.factory import build_providers
from local_agents.inference.models import GenerationRequest, Message

pytestmark = pytest.mark.skipif(
    os.getenv("LAA_RUN_INTEGRATION") != "1",
    reason="Set LAA_RUN_INTEGRATION=1 to run local inference integration tests")

@pytest.mark.asyncio
async def test_ollama_generation():
    config = load_config("config/models.yaml")
    provider = build_providers(config)["ollama"]
    try:
        assert await provider.health_check()
        result = await provider.generate(GenerationRequest(
            "qwen3.5:4b", [Message("user", "Reply with OK")]))
        assert result.content.strip()
    finally:
        await provider.aclose()
