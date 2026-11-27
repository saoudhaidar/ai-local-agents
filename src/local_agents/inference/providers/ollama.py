import json
import time
from collections.abc import AsyncIterator
import httpx
from ..base import InferenceProvider
from ..config import ProviderConfig
from ..errors import ProviderUnavailable, RequestTimedOut
from ..models import EmbeddingResponse, GenerationRequest, GenerationResponse

class OllamaProvider(InferenceProvider):
    name = "ollama"

    def __init__(self, config: ProviderConfig):
        self.endpoint = config.endpoint
        self.timeout = config.timeout_seconds
        self.client = httpx.AsyncClient(base_url=self.endpoint, timeout=self.timeout)

    def _payload(self, req: GenerationRequest, stream: bool) -> dict:
        payload = {
            "model": req.model,
            "messages": [{"role": m.role, "content": m.content} for m in req.messages],
            "stream": stream,
            "options": {"temperature": req.temperature, "num_predict": req.max_tokens},
        }
        if req.json_schema:
            payload["format"] = req.json_schema
        if req.tools:
            payload["tools"] = req.tools
        return payload

    async def health_check(self) -> bool:
        try:
            return (await self.client.get("/api/tags")).is_success
        except httpx.HTTPError:
            return False

    async def list_models(self) -> list[str]:
        try:
            response = await self.client.get("/api/tags")
            response.raise_for_status()
            return [m["name"] for m in response.json().get("models", [])]
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(str(exc)) from exc

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        started = time.perf_counter()
        try:
            response = await self.client.post(
                "/api/chat", json=self._payload(request, False),
                timeout=request.timeout_seconds or self.timeout)
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            raise RequestTimedOut("Ollama request timed out") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"Ollama request failed: {exc}") from exc
        message = data.get("message", {})
        return GenerationResponse(
            content=message.get("content", ""), model=data.get("model", request.model),
            provider=self.name, input_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
            latency_ms=(time.perf_counter() - started) * 1000,
            tool_calls=self.parse_tool_calls(message.get("tool_calls", [])), raw=data)

    async def stream(self, request: GenerationRequest) -> AsyncIterator[str]:
        try:
            async with self.client.stream(
                "POST", "/api/chat", json=self._payload(request, True),
                timeout=request.timeout_seconds or self.timeout) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line:
                        item = json.loads(line)
                        token = item.get("message", {}).get("content", "")
                        if token:
                            yield token
        except httpx.TimeoutException as exc:
            raise RequestTimedOut("Ollama stream timed out") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"Ollama stream failed: {exc}") from exc

    async def embed(self, model: str, texts: list[str]) -> EmbeddingResponse:
        try:
            response = await self.client.post("/api/embed", json={"model": model, "input": texts})
            response.raise_for_status()
            vectors = response.json().get("embeddings", [])
            if len(vectors) != len(texts):
                raise ValueError("Embedding count mismatch")
            return EmbeddingResponse(vectors, model, self.name)
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"Ollama embedding failed: {exc}") from exc

    async def aclose(self):
        await self.client.aclose()
