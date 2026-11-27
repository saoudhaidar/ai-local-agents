import pytest
from local_agents.inference.errors import CapabilityNotSupported, InvalidStructuredOutput
from local_agents.inference.models import GenerationRequest, Message, GenerationResponse
from local_agents.inference.router import InferenceRouter

@pytest.mark.asyncio
async def test_alias_routing(fake_provider, model_map):
    router = InferenceRouter({"fake": fake_provider}, model_map)
    result = await router.generate(GenerationRequest("assistant", [Message("user", "hi")]))
    assert result.provider == "fake"
    assert result.raw["model_alias"] == "assistant"

@pytest.mark.asyncio
async def test_streaming(fake_provider, model_map):
    router = InferenceRouter({"fake": fake_provider}, model_map)
    chunks = [x async for x in router.stream(
        GenerationRequest("assistant", [Message("user", "hi")]))]
    assert "".join(chunks) == "hello world"

@pytest.mark.asyncio
async def test_json_schema_validation(fake_provider, model_map):
    router = InferenceRouter({"fake": fake_provider}, model_map)
    await router.generate(GenerationRequest(
        "assistant", [Message("user", "json")],
        json_schema={"type": "object", "required": ["ok"],
                     "properties": {"ok": {"type": "boolean"}}}))

@pytest.mark.asyncio
async def test_rejects_invalid_json(fake_provider, model_map):
    class BadProvider:
        async def generate(self, request):
            return GenerationResponse("not json", request.model, "fake")
        async def aclose(self): pass
    router = InferenceRouter({"fake": BadProvider()}, model_map)
    with pytest.raises(InvalidStructuredOutput):
        await router.generate(GenerationRequest(
            "assistant", [Message("user", "json")], json_schema={"type": "object"}))

@pytest.mark.asyncio
async def test_capability_enforced(fake_provider, model_map):
    model_map["assistant"].capabilities = {"chat"}
    router = InferenceRouter({"fake": fake_provider}, model_map)
    with pytest.raises(CapabilityNotSupported):
        async for _ in router.stream(GenerationRequest(
            "assistant", [Message("user", "hi")])):
            pass
