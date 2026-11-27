import json
import time
from collections.abc import AsyncIterator
import httpx
from ..base import InferenceProvider
from ..config import ProviderConfig
from ..errors import ProviderUnavailable, RequestTimedOut
from ..models import GenerationRequest, GenerationResponse

class MLXProvider(InferenceProvider):
    name = "mlx"

    def __init__(self, config: ProviderConfig):
        self.endpoint = config.endpoint
        self.timeout = config.timeout_seconds
        self.client = httpx.AsyncClient(base_url=self.endpoint, timeout=self.timeout)

    def _payload(self, req: GenerationRequest, stream: bool) -> dict:
        payload = {
            "model": req.model,
            "messages": [{"role": m.role, "content": m.content} for m in req.messages],
            "temperature": req.temperature, "max_tokens": req.max_tokens, "stream": stream,
        }
        if req.json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "strict": True, "schema": req.json_schema},
            }
        if req.tools:
            payload["tools"] = req.tools
        return payload

    async def health_check(self) -> bool:
        try:
            return (await self.client.get("/v1/models")).is_success
        except httpx.HTTPError:
            return False

    async def list_models(self) -> list[str]:
        try:
            response = await self.client.get("/v1/models")
            response.raise_for_status()
            return [m["id"] for m in response.json().get("data", [])]
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"MLX server unavailable: {exc}") from exc

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        started = time.perf_counter()
        try:
            response = await self.client.post(
                "/v1/chat/completions", json=self._payload(request, False),
                timeout=request.timeout_seconds or self.timeout)
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            raise RequestTimedOut("MLX request timed out") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"MLX request failed: {exc}") from exc
        choices = data.get("choices", [])
        message = choices[0].get("message", {}) if choices else {}
        usage = data.get("usage", {})
        return GenerationResponse(
            content=message.get("content") or "", model=data.get("model", request.model),
            provider=self.name, input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            latency_ms=(time.perf_counter() - started) * 1000,
            tool_calls=self.parse_tool_calls(message.get("tool_calls", [])), raw=data)

    async def stream(self, request: GenerationRequest) -> AsyncIterator[str]:
        try:
            async with self.client.stream(
                "POST", "/v1/chat/completions", json=self._payload(request, True),
                timeout=request.timeout_seconds or self.timeout) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    choices = chunk.get("choices", [])
                    if choices:
                        token = choices[0].get("delta", {}).get("content")
                        if token:
                            yield token
        except httpx.TimeoutException as exc:
            raise RequestTimedOut("MLX stream timed out") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"MLX stream failed: {exc}") from exc

    async def aclose(self):
        await self.client.aclose()
