# Apple Silicon: router smoke and benchmark receipt

## 1. Synthetic smoke (any supported Python host)

After installing the base dependencies, from the repo root:

```bash
PYTHONPATH=src python scripts/smoke_local_route.py
```

The real router must resolve both aliases to their selected fixtures, carry the
explicit backing model ID, and reject a missing provider without fallback. The
script blocks Python socket connection and address-resolution calls while
running the fixtures. This is a bounded software check, not a device, model,
runtime, or third-party network isolation proof. A pass is reported as
`synthetic-router-smoke`; device measurements are `null`.

## 2. Real device run (optional)

1. Use one Apple Silicon Mac for both runtimes. Capture UTC date, repo SHA,
   macOS build (`sw_vers`), SoC and unified memory, Python version, Ollama
   server version, and MLX/MLX-LM package versions. Record power mode, other
   workloads, and whether each runtime used Metal, if verified.
2. Use preinstalled, approved models. For Ollama record exact tag, model digest,
   and quantization from the local manifest/metadata. For MLX record exact
   local snapshot revision, quantization scheme, bits and group size where
   available. Record upstream weights, tokenizer, and chat template. If
   artifacts/settings differ, describe the comparison as two configured
   stacks, not a runtime-only speed comparison. In a local config, enable
   both providers and set their loopback endpoints and exact local IDs. Keep
   only one runtime/model loaded at a time. Do not pull models during a run.
3. From repo root, repeat the existing runner for both providers:

   ```bash
   python scripts/benchmark.py --config config/models.yaml --provider ollama --model "$OLLAMA_MODEL" --timeout 180
   python scripts/benchmark.py --config config/models.yaml --provider mlx --model "$MLX_MODEL" --timeout 180
   ```

   Save each JSON report to a uniquely named local file before repeating: the
   runner overwrites `reports/benchmark-<provider>.json` on a successful
   complete run. Capture stdout/stderr and exit status per invocation. Discard
   no failures; if no new report was written, mark cases unreported rather
   than reusing any previous JSON. The runner uses fixed prompts, a 256-token
   cap, temperature 0.2, non-streamed requests and concurrency 1. The
   structured case is a prompt, not schema validation.
4. Take at least three measured warm runs after one unmeasured full-suite
   warm-up for each stack. For cold tests, restart/unload between runs and
   report only the first request as cold when model residency has been
   independently verified before the request. Subsequent requests are not
   cold. With a server that loads weights on startup, separately time startup
   to ready and call the first request `first_request_after_ready`, not
   `cold_load`. If model residency is unknown, say so. Keep prompts/settings
   identical; alternate stack order across repeats where possible.
5. Compare per-case median end-to-end wall time and range, sample/error
   counts, and output-token rates only where counts are present. Report
   `output_tokens / (wall_ms / 1000)` as end-to-end output tokens/s (includes
   more than decoding). Treat missing/zero-duration inputs as unavailable,
   and don't estimate tokens from character length. TTFT and decode-only
   throughput are not measured by this runner. Note truncation and any
   obvious output failure separately from transport success.

### Receipt template (no device results yet)

```yaml
status: unmeasured
date_utc: null
repo_sha: null
device: {soc: null, unified_memory_gib: null, macos_build: null, power_mode: null}
software: {python: null, ollama_server: null, mlx: null, mlx_lm: null}
artifact:
  provider: null
  model_id: null
  revision_or_digest: null
  quantization: null
  tokenizer_and_chat_template: null
settings: {concurrency: 1, temperature: 0.2, max_tokens: 256, timeout_s: 180}
trial:
  index: null
  condition: null # warm, cold_load, first_request_after_ready, or unknown
  residency_evidence: null
  startup_to_ready_ms: null
  case: null
  input_tokens: null
  output_tokens: null
  wall_ms: null
  end_to_end_output_tokens_per_s: null
  exit_status: null
  error_or_truncation: null
  local_report_path: null
limits: []
```
