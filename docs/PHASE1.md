# Phase 1 implementation notes

## Provider contract
`InferenceProvider` standardizes generation, streaming, health, model listing,
optional embeddings, and lifecycle cleanup.

## Ollama
Uses native `/api/chat`, `/api/tags`, and `/api/embed` routes.

## MLX
Uses the local OpenAI-compatible MLX-LM server at `/v1/chat/completions`
and `/v1/models`. Confirm exact request/response compatibility for the installed
MLX-LM version before treating the adapter as production-certified.

## Routing
Model aliases resolve explicitly to provider + native model ID. No silent
provider or model fallback. Generation concurrency defaults to one.

## Security
Pydantic validates provider URLs as loopback-only and rejects cloud fallback.
For stronger isolation, bind services to loopback and apply OS firewall/network
controls. The static offline check is not a security boundary.
