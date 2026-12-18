#!/usr/bin/env python3
"""Run the real router against in-memory stand-ins; no model or service required."""

import asyncio
import json
from collections.abc import AsyncIterator
from unittest.mock import patch

from local_agents.inference import GenerationRequest, GenerationResponse, InferenceRouter, Message
from local_agents.inference.base import InferenceProvider
from local_agents.inference.config import ModelConfig
from local_agents.inference.errors import ProviderUnavailable


class FakeLocalProvider(InferenceProvider):
    def __init__(self, name: str) -> None:
        self.name = name
        self.requested_models: list[str] = []

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requested_models.append(request.model)
        return GenerationResponse("fixture response", request.model, self.name)

    async def stream(self, request: GenerationRequest) -> AsyncIterator[str]:
        yield (await self.generate(request)).content

    async def health_check(self) -> bool:
        return True

    async def list_models(self) -> list[str]:
        return []


async def run_smoke() -> dict[str, object]:
    models = {
        "chat": ModelConfig(provider="ollama", model="synthetic-ollama"),
        "reasoning": ModelConfig(provider="mlx", model="synthetic-mlx"),
        "unavailable": ModelConfig(provider="not-configured", model="synthetic-missing"),
    }
    traces = []
    ollama, mlx = FakeLocalProvider("ollama"), FakeLocalProvider("mlx")
    providers: dict[str, InferenceProvider] = {"ollama": ollama, "mlx": mlx}
    async with asyncio.timeout(5):
        router = InferenceRouter(providers, models)
        try:
            for alias, provider, model in (
                ("chat", ollama, "synthetic-ollama"),
                ("reasoning", mlx, "synthetic-mlx"),
            ):
                result = await router.generate(
                    GenerationRequest(alias, [Message("user", "Routing smoke fixture")])
                )
                trace = (result.provider, result.model, result.raw.get("model_alias"))
                if trace != (provider.name, model, alias):
                    raise RuntimeError(f"Unexpected route for {alias}: {trace}")
                traces.append({"alias": alias, "fixture_provider": trace[0], "fixture_model": model})
            try:
                await router.generate(
                    GenerationRequest("unavailable", [Message("user", "No fallback fixture")])
                )
            except ProviderUnavailable:
                pass
            else:
                raise RuntimeError("The router did not reject the unavailable fixture route")
            if (
                ollama.requested_models != ["synthetic-ollama"]
                or mlx.requested_models != ["synthetic-mlx"]
            ):
                raise RuntimeError("Unexpected calls reached the injected fixtures")
        finally:
            await router.aclose()
    return {
        "proof": "synthetic-router-smoke",
        "passed": True,
        "routes": traces,
        "missing_provider": "rejected_without_fallback",
        "device_measurements": None,
    }


def main() -> None:
    def deny_network(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Network access attempted during the fixture smoke")

    with (
        patch("socket.getaddrinfo", side_effect=deny_network),
        patch("socket.socket.connect", side_effect=deny_network),
        patch("socket.socket.connect_ex", side_effect=deny_network),
    ):
        print(json.dumps(asyncio.run(run_smoke()), indent=2))


if __name__ == "__main__":
    main()
