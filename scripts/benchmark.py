#!/usr/bin/env python3
import argparse, asyncio, json, time
from datetime import datetime, timezone
from pathlib import Path
from local_agents.inference import GenerationRequest, Message, build_providers, load_config

async def run(args):
    config = load_config(args.config)
    providers = build_providers(config)
    if args.provider not in providers:
        raise SystemExit("Provider is disabled or not configured")
    provider = providers[args.provider]
    if not await provider.health_check():
        await provider.aclose()
        raise SystemExit("Local provider endpoint is unavailable")
    prompts = [
        ("chat", "Explain local inference in two sentences."),
        ("planning", "Give a three-step plan for organizing documents."),
        ("structured", 'Return a JSON object with keys "goal" and "steps".'),
    ]
    results = []
    try:
        for case, prompt in prompts:
            start = time.perf_counter()
            response = await provider.generate(GenerationRequest(
                args.model, [Message("user", prompt)], max_tokens=256,
                timeout_seconds=args.timeout))
            results.append({
                "case": case, "latency_ms": response.latency_ms,
                "wall_ms": round((time.perf_counter()-start)*1000, 2),
                "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
                "content_length": len(response.content), "content": response.content,
            })
    finally:
        await provider.aclose()
    report = {"timestamp": datetime.now(timezone.utc).isoformat(),
              "provider": args.provider, "model": args.model, "results": results}
    Path("reports").mkdir(exist_ok=True)
    output = Path("reports") / f"benchmark-{args.provider}.json"
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Saved {output}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/models.yaml")
    parser.add_argument("--provider", choices=["ollama", "mlx"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=float, default=180)
    asyncio.run(run(parser.parse_args()))

if __name__ == "__main__":
    main()
