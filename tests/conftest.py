import pytest
from local_agents.inference.config import ModelConfig
from local_agents.inference.models import GenerationResponse

class FakeProvider:
    name = "fake"
    async def generate(self, request):
        return GenerationResponse('{"ok":true}', request.model, self.name)
    async def stream(self, request):
        yield "hello"
        yield " world"
    async def health_check(self):
        return True
    async def list_models(self):
        return ["fake-model"]
    async def aclose(self):
        return None

@pytest.fixture
def fake_provider():
    return FakeProvider()

@pytest.fixture
def model_map():
    return {"assistant": ModelConfig(
        provider="fake", model="fake-model",
        capabilities={"chat", "streaming", "structured_output"})}
