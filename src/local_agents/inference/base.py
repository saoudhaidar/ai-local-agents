from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any
from .models import EmbeddingResponse, GenerationRequest, GenerationResponse, ToolCall

class InferenceProvider(ABC):
    name: str

    @abstractmethod
    async def generate(self, request: GenerationRequest) -> GenerationResponse: ...

    @abstractmethod
    async def stream(self, request: GenerationRequest) -> AsyncIterator[str]: ...

    @abstractmethod
    async def health_check(self) -> bool: ...

    @abstractmethod
    async def list_models(self) -> list[str]: ...

    async def embed(self, model: str, texts: list[str]) -> EmbeddingResponse:
        raise NotImplementedError(f"{self.name} does not support embeddings")

    async def aclose(self) -> None:
        return None

    @staticmethod
    def parse_tool_calls(items: list[dict[str, Any]]) -> list[ToolCall]:
        import json
        calls = []
        for item in items:
            fn = item.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                raise ValueError("Tool arguments must be a JSON object")
            calls.append(ToolCall(str(item.get("id", "")), str(fn.get("name", "")), args))
        return calls
