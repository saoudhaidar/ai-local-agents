import asyncio
import json
from collections.abc import AsyncIterator
from jsonschema import validate
from jsonschema.exceptions import ValidationError
from .base import InferenceProvider
from .config import ModelConfig
from .errors import CapabilityNotSupported, InvalidStructuredOutput, ProviderUnavailable
from .models import EmbeddingResponse, GenerationRequest
from .resource_manager import ResourceManager

class InferenceRouter:
    def __init__(self, providers: dict[str, InferenceProvider],
                 models: dict[str, ModelConfig], resources: ResourceManager | None = None):
        self.providers = providers
        self.models = models
        self.resources = resources or ResourceManager()

    def _resolve(self, alias: str, capability: str):
        if alias not in self.models:
            raise ValueError(f"Unknown model alias: {alias}")
        cfg = self.models[alias]
        if capability not in cfg.capabilities:
            raise CapabilityNotSupported(f"{alias} lacks capability {capability}")
        if cfg.provider not in self.providers:
            raise ProviderUnavailable(f"Provider {cfg.provider} is not initialized")
        return cfg, self.providers[cfg.provider]

    async def generate(self, request: GenerationRequest):
        capability = "structured_output" if request.json_schema else "chat"
        cfg, provider = self._resolve(request.model, capability)
        actual = GenerationRequest(
            cfg.model, request.messages, request.temperature, request.max_tokens,
            request.timeout_seconds, request.json_schema, request.tools)
        async with self.resources.generation_slot():
            result = await provider.generate(actual)
        result.raw.setdefault("model_alias", request.model)
        if request.json_schema:
            try:
                validate(json.loads(result.content), request.json_schema)
            except (json.JSONDecodeError, ValidationError) as exc:
                raise InvalidStructuredOutput(str(exc)) from exc
        return result

    async def stream(self, request: GenerationRequest) -> AsyncIterator[str]:
        cfg, provider = self._resolve(request.model, "streaming")
        actual = GenerationRequest(
            cfg.model, request.messages, request.temperature, request.max_tokens,
            request.timeout_seconds, None, request.tools)
        async with self.resources.generation_slot():
            async for token in provider.stream(actual):
                yield token

    async def embed(self, alias: str, texts: list[str]) -> EmbeddingResponse:
        cfg, provider = self._resolve(alias, "embeddings")
        async with self.resources.embedding_slot():
            return await provider.embed(cfg.model, texts)

    async def aclose(self):
        await asyncio.gather(*(provider.aclose() for provider in self.providers.values()))
