# Vincent application runtime

The existing FastAPI application serves an optional Vincent-native checkpoint on a long-running Python host. The UI, API keys, legacy provider routing, explicit provider selection and training-data export use their existing interfaces. Default Vercel packaging stays lightweight. The native runtime loads PyTorch, NumPy and safetensors only when needed.

## Configure native serving

Install the standard application dependencies and the optional `torch`, `numpy`, `safetensors` and `uvicorn` packages on the inference host. Use the existing ASGI app at `api.index:app`. Use one worker per model-serving process and mount the serving exports and optional memory database on trusted storage.

| Runtime setting | Purpose |
|---|---|
| `VINCENT_V11_CHECKPOINT` and `VINCENT_V11_MANIFEST_SHA256` | Absolute serving-export directory and exact SHA-256 of its `provenance_manifest.json` |
| `VINCENT_V10_CHECKPOINT` and `VINCENT_V10_MANIFEST_SHA256` | Optional older export and its exact manifest digest |
| `VINCENT_NATIVE_DEVICE` | `cpu` by default, or `cuda` on a compatible inference host |
| `VINCENT_NATIVE_MAX_CONTEXT` | Context cap, default 2,048 tokens, further capped by checkpoint context |
| `VINCENT_NATIVE_CHECKPOINT_MAX_BYTES` | Safetensors shard size ceiling, default 1 GiB |
| `VINCENT_NATIVE_KV_INT8` | Optional INT8 latent KV storage when set to `1`. Default uses the checkpoint's normal precision |
| `VINCENT_NATIVE_MEMORY_DB` | Optional persistent SQLite file for the existing API-key workspace |

Serving exports may be standalone or peer-expanded Vincent-native directories containing manifest, tokenizer, config, index and safetensors shards. The version binding comes from the operator-reviewed manifest pin. Training `resume.pt` stays in the training pipeline. Only reviewed serving exports should be configured on the host. Both versions use the existing native checkpoint readers and preserve the original files.

Auto mode prefers configured V11, then configured V10 if V11 cannot load. Automatic requests with a selected native route keep their content within that runtime even when all native loads fail. Explicit native selections use `v11` or `v10` on `/api/chat` and `vincent-v11` or `vincent-v10` on the OpenAI-compatible endpoint. Existing provider IDs and auto mode without native configuration have their previous behavior. Auto frontier and deepen continue to prefer the existing multi-provider pipeline when those providers are configured.

Manual saves through `/api/memory` keep the existing store behavior and, when the SQLite option is configured, mirror a bounded reference excerpt into the native workspace. The store is shared under the existing single API key. Native chat reads matching workspace references and excludes train, replay and held-out splits. Use a separate database for each separately authenticated application instance.

## Response and performance behavior

Native requests use bounded role-aware context, incremental latent KV, last-position vocabulary projection, and one resident checkpoint per process. Client disconnects close decode iterators. Native SSE produces visible text as decoding proceeds and supports OpenAI-style `stream_options.include_usage`. Verified arithmetic and supported linear equations buffer the candidate while the reasoning engine checks or corrects it. General prompts retain normal generation and can report verification unavailable when requested.

Authenticated `GET /api/runtime` reports configured models, resident tensor bytes, checkpoint load time, request outcomes, first-token and first-content latency, total latency, throughput and observed KV bytes. Percentiles summarize up to 128 recent completed native calls per model in the current process. Cooperative limits apply between model operations. The checkpoint-size bound is a file-size guard. Plan host RAM and VRAM for the model, tensors during loading, and attention workspaces. CI uses small CPU fixtures. Qualify latency and memory against the final V11 serving export before enabling it on the intended host.
