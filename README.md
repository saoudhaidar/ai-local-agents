# Local AI Agents — Phase 1

Local-only hybrid inference foundation for Apple Silicon: Ollama + MLX-LM.

## Scope
Provider contracts, Ollama and MLX adapters, model registry, explicit routing,
streaming, JSON-schema validation, Ollama embeddings, bounded concurrency,
diagnostics, benchmark runner, offline guardrail, and tests.

No cloud inference providers or cloud fallback are implemented. Provider URLs are
validated as loopback-only. Model/dependency downloads are explicit setup actions.

## Install
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
# Apple Silicon MLX extra:
python -m pip install -e ".[mlx]"
```

Install Ollama separately and start it with `ollama serve`. Explicitly download models:
```bash
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
```
Verify exact model tags with `ollama list`; library availability can change.

Start an MLX-LM OpenAI-compatible local server (model identifier is an example):
```bash
mlx_lm.server --model mlx-community/Qwen3.5-4B-Instruct-4bit --host 127.0.0.1 --port 8080
```
The MLX model must be compatible with your installed MLX-LM version. Initial model
downloads may require internet; inference requests remain local.

Copy `config/models.example.yaml` to `config/models.yaml` and set exact model IDs.
Then run:
```bash
python scripts/doctor.py
python scripts/benchmark.py --provider ollama --model qwen3.5:4b
python scripts/benchmark.py --provider mlx --model mlx-community/Qwen3.5-4B-Instruct-4bit
python scripts/verify_offline.py
pytest
```

Set `LAA_RUN_INTEGRATION=1` to run local service integration tests.

For a no-key, no-model smoke check after the base Python dependencies are installed:

```bash
PYTHONPATH=src python scripts/smoke_local_route.py
```

This exercises the real router with injected fixtures, without starting Ollama or MLX.
See [the Apple Silicon benchmark recipe and receipt](docs/APPLE_SILICON_PROOF.md)
for the separate, optional on-device comparison.

## Python usage
```python
import asyncio
from local_agents.inference import (
    GenerationRequest, Message, InferenceRouter, load_config, build_providers
)

async def main():
    config = load_config("config/models.yaml")
    providers = build_providers(config)
    router = InferenceRouter(providers, config.models)
    response = await router.generate(GenerationRequest(
        model="assistant",
        messages=[Message("user", "Explain local inference briefly.")]
    ))
    print(response.content)
    await router.aclose()

asyncio.run(main())
```

## Limitations
Phase 1 does not implement the six agents, persistent memory, voice pipeline,
dashboard, or tool execution. MLX-LM API compatibility should be checked against
the installed version. The offline verifier is a guardrail, not a formal proof
that third-party dependencies never use telemetry. Use OS-level network controls
if strict network isolation is required.
