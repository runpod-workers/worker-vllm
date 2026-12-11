# Configuration Reference

How to configure the RunPod serverless vLLM worker. The worker is a thin wrapper around
the official `vllm/vllm-openai` server image: at startup it builds a `vllm serve` command
from your environment variables, waits for the server to report healthy, and then proxies
RunPod jobs to it over localhost HTTP. All vLLM behavior is configured through env vars.

## How env vars become engine args

`src/args_builder.py` translates environment variables into `vllm serve` CLI flags:

1. **Generic mapping** — any env var whose name is the UPPERCASED form of a `vllm serve`
   flag is converted automatically:

   | Environment Variable     | CLI Flag                   | Example Value                              |
   | ------------------------ | -------------------------- | ------------------------------------------ |
   | `MAX_MODEL_LEN`          | `--max-model-len`          | `4096`                                     |
   | `TENSOR_PARALLEL_SIZE`   | `--tensor-parallel-size`   | `2`                                        |
   | `GPU_MEMORY_UTILIZATION` | `--gpu-memory-utilization` | `0.9`                                      |
   | `DTYPE`                  | `--dtype`                  | `auto`, `half`, `bfloat16`, ...            |
   | `QUANTIZATION`           | `--quantization`           | `awq`, `gptq`, `fp8`, ...                  |
   | `KV_CACHE_DTYPE`         | `--kv-cache-dtype`         | `auto`, `fp8`                              |
   | `ENFORCE_EAGER`          | `--enforce-eager`          | `true` / `false`                           |
   | `ENABLE_PREFIX_CACHING`  | `--enable-prefix-caching`  | `true` / `false`                           |
   | `ENABLE_LORA`            | `--enable-lora`            | `true` / `false`                           |
   | `MAX_LORAS`              | `--max-loras`              | `2`                                        |
   | `SPECULATIVE_CONFIG`     | `--speculative-config`     | JSON string                                |
   | `TOOL_CALL_PARSER`       | `--tool-call-parser`       | `hermes`, `llama3_json`, ...               |
   | `ENABLE_AUTO_TOOL_CHOICE`| `--enable-auto-tool-choice`| `true` / `false`                          |
   | `REASONING_PARSER`       | `--reasoning-parser`       | `deepseek_r1`, ...                         |
   | `MAX_NUM_SEQS`           | `--max-num-seqs`           | `256`                                      |
   | `MAX_NUM_BATCHED_TOKENS` | `--max-num-batched-tokens` | `8192`                                     |
   | `TRUST_REMOTE_CODE`      | `--trust-remote-code`      | `true` / `false`                           |

   Values are passed verbatim to vLLM — strings, numbers, and JSON blobs like
   `SPECULATIVE_CONFIG='{"model":"org/draft","num_speculative_tokens":3}'` all work.
   Boolean variables keep `true`/`false` env syntax, but the worker emits vLLM's
   pair forms (`TRUST_REMOTE_CODE=false` becomes `--no-trust-remote-code`) —
   current vLLM rejects `--flag false` as an unrecognized argument.

2. **Aliases** — historical worker env names that don't match a CLI flag:

   | Env Variable                        | Maps To              |
   | ----------------------------------- | -------------------- |
   | `MODEL_NAME`                        | `--model`            |
   | `MODEL_REVISION`                    | `--revision`         |
   | `TOKENIZER_NAME`                    | `--tokenizer`        |
   | `OPENAI_SERVED_MODEL_NAME_OVERRIDE` | `--served-model-name`|
   | `CUSTOM_CHAT_TEMPLATE`              | `--chat-template`    |
   | `VLLM_CONFIG_FILE`                  | `--config`           |

3. **`VLLM_EXTRA_ARGS`** — raw passthrough appended last to the command line (and
   therefore able to override anything above). Use it for flags newer than the
   worker's allowlist:

   ```bash
   VLLM_EXTRA_ARGS="--override-generation-config '{\"max_new_tokens\": 512}' --uvicorn-log-level warning"
   ```

The full allowlist lives in `src/args_builder.py` (`VALUE_FLAGS`, `PAIRED_BOOL_FLAGS`,
`BOOL_FLAGS`). `REMOVED_FLAGS` there lists env vars for flags vLLM has deleted upstream —
setting one logs a startup warning and emits nothing.

## Wrapper-level environment variables

These are consumed by the wrapper itself, not passed to vLLM:

| Variable              | Default | Description                                                            |
| --------------------- | ------- | ---------------------------------------------------------------------- |
| `MODEL_NAME`          | —       | Required. HF repo id or local path of the model.                        |
| `HF_TOKEN`            | —       | Hugging Face token for gated/private models. Passed to vLLM via the environment, never as `--hf-token`. |
| `BASE_PATH`           | `/runpod-volume` | Build arg, not read at runtime: the image derives `HF_HOME` and `VLLM_CACHE_ROOT` (`$BASE_PATH/vllm-cache`) from it at build time, so both caches persist on a network volume. Setting it on an endpoint moves neither; set `HF_HUB_CACHE` (model downloads) and `VLLM_CACHE_ROOT` (compile cache) directly. |
| `MAX_CONCURRENCY`     | `30`    | Max concurrent jobs per worker (RunPod concurrency modifier). vLLM queues internally beyond this. |
| `VLLM_PORT`           | `8000`  | Loopback port the internal `vllm serve` binds to.                       |
| `VLLM_STARTUP_TIMEOUT`| `1800`  | Seconds to wait for vLLM `/health` before failing the worker.           |
| `REQUEST_TIMEOUT`     | `3600`  | Per-request timeout to the vLLM server, in seconds.                     |
| `VLLM_EXTRA_ARGS`     | —       | Raw extra CLI args (see above).                                         |
| `VLLM_CONFIG_FILE`    | —       | Path to a `vllm serve` YAML config file (`--config`).                   |

`MAX_NUM_SEQS` has no worker-level default — without it, vLLM's own default applies —
but RunPod Hub endpoints default it to 32. If you raise `MAX_CONCURRENCY` above 32
and want that much vLLM parallelism per worker, raise `MAX_NUM_SEQS` to match;
an explicitly set `MAX_NUM_SEQS` overrides this default.

vLLM-native env vars (e.g. `VLLM_USE_DEEP_GEMM`, `PYTORCH_ALLOC_CONF`) are **not**
converted to flags — they reach the `vllm serve` subprocess directly through the
environment, exactly as upstream supports them. This worker's Dockerfile sets one
of them: `VLLM_CACHE_ROOT=$BASE_PATH/vllm-cache`, so the torch.compile cache survives
cold starts on a network volume. If that folder isn't writable or the volume has less
than 1 GiB free, the worker compiles into vLLM's default root (in the container) for
that start instead, and if the volume still runs out during the start, it relaunches
once that way (see `src/compile_cache.py` and `src/main.py`). vLLM never prunes the
cache: each vLLM version, model config and GPU type adds an entry.
`$BASE_PATH/vllm-cache` is safe to delete whenever no worker is starting (e.g. with the
endpoint scaled to zero); vLLM rebuilds it. Set `VLLM_CACHE_ROOT=/root/.cache/vllm` to
keep the cache in the container.

Set `VLLM_ENABLE_STARTUP_PLAN=1` on the endpoint (`1` or `0` only; `true` fails the start)
and vLLM also saves the KV-cache memory budget it measured under
`$VLLM_CACHE_ROOT/startup_plan/`, keyed by the vLLM version, the model, cache, parallel and
compilation config, the GPU name, total memory and compute capability, the torch/CUDA build
and the rank. A later cold start with the same key and at least as much free GPU memory
reuses the budget and skips the memory measurement and the CUDA-graph memory estimate;
any mismatch, less free memory, or an explicit `KV_CACHE_MEMORY_BYTES` means it measures as
before, with nothing to clean up. Plans follow `VLLM_CACHE_ROOT`, including the fallback
above (an existing plan on the volume is not copied). Off by default: vLLM's key does not
yet include `gpu_memory_utilization` (vllm-project/vllm#60143), so after changing
`GPU_MEMORY_UTILIZATION` delete `$VLLM_CACHE_ROOT/startup_plan/` while no worker is
starting, or unset the variable, or the old budget is reused.

## Speculative decoding

Pass a full JSON config, which vLLM parses natively:

```bash
SPECULATIVE_CONFIG='{"model":"RedHatAI/Qwen3-8B-speculator.eagle3","method":"eagle3","num_speculative_tokens":3}'
```

(The previous per-field env vars `SPECULATIVE_METHOD`, `SPECULATIVE_MODEL`,
`NUM_SPECULATIVE_TOKENS`, `NGRAM_PROMPT_LOOKUP_MIN/MAX` are no longer assembled by the
worker — use the JSON form.)

## LoRA

```bash
ENABLE_LORA=true
MAX_LORAS=2
LORA_MODULES='[{"name":"my-adapter","path":"org/adapter-repo"}]'
```

`LORA_MODULES` is passed to `--lora-modules` verbatim; vLLM loads the adapters.

## Docker build arguments

| ARG                 | Default          | Description                                                     |
| ------------------- | ---------------- | --------------------------------------------------------------- |
| `VLLM_VERSION`      | `v0.23.0`        | Tag of the official `vllm/vllm-openai` base image.              |
| `MODEL_NAME`        | —                | If set, the model is baked into the image at build time.        |
| `MODEL_REVISION`    | `main`           | Model revision for the baked model.                             |
| `TOKENIZER_NAME`    | same as model    | Optional separate tokenizer repo.                               |
| `TOKENIZER_REVISION`| model revision   | Tokenizer revision.                                             |
| `QUANTIZATION`      | —                | Recorded for baked models.                                      |
| `BASE_PATH`         | `/runpod-volume` | HF cache and vLLM compile cache (`VLLM_CACHE_ROOT`) location baked into the image env. |

The build secret `HF_TOKEN` (`--secret id=HF_TOKEN`) is used during the bake step for
gated models and never lands in the image.

## Removed/deprecated knobs

The worker no longer intercepts these; either vLLM handles them natively or the feature
is gone:

- `DEFAULT_BATCH_SIZE`, `DEFAULT_MIN_BATCH_SIZE`, `DEFAULT_BATCH_SIZE_GROWTH_FACTOR`,
  per-request `max_batch_size`/`min_batch_size`/`batch_size_growth_factor`, and
  `RAW_OPENAI_OUTPUT` — client-side output batching is gone; streaming now proxies
  vLLM's SSE chunks directly (RunPod aggregate streaming is still used).
- `SPECULATIVE_METHOD` et al. — use `SPECULATIVE_CONFIG` JSON.
- `VLLM_API_KEY` — no longer wired to `--api-key`; RunPod authenticates callers at
  the platform and the internal vLLM server binds to loopback only, so the env var
  has no effect.
- `TRANSFORMERS_VERSION` runtime reinstall — the `transformers` version is pinned by
  the base image; build with a different `VLLM_VERSION` instead.
- `MAX_CONTEXT_LEN_TO_CAPTURE` and `VLLM_ATTENTION_BACKEND` — gone upstream; use
  `ATTENTION_BACKEND`. `DISABLE_LOG_REQUESTS=true` emits `--disable-log-requests`
  (restored upstream in v0.33.0 as a bool pair; `ENABLE_LOG_REQUESTS=false` still
  works via `--no-enable-log-requests`). `CUDA_GRAPH_SIZES`
  moved into `COMPILATION_CONFIG` as `cudagraph_capture_sizes`. Removals like
  `SWAP_SPACE`, `ROPE_SCALING`/`ROPE_THETA`, `NUM_LOOKAHEAD_SLOTS`, and
  `GUIDED_DECODING_*` are in `REMOVED_FLAGS`: setting them logs a warning and they
  are ignored instead of crashing the worker at startup.

## Optional Telys connector example

[`examples/telys/`](../examples/telys/README.md) is a separate derived image; the
standard worker image and its default behavior do not include or enable Telys. The
example's `TELYS_VLLM_COMMIT` build argument defaults to connector `v0.1.6` at
`2f0c20ccec56afcb613973e296281f51e23cbe26`, installed from the immutable `git+https`
source at that commit. The derived image installs `telys==0.1.15`. Overrides must use
a full 40-character lowercase SHA; branches, tags, and short SHAs are rejected.

The derived image adds these wrapper-level settings:

| Variable | Default | Description |
| -------- | ------- | ----------- |
| `TELYS_ENABLED` | `false` | Exactly `true` opts in. Otherwise the original worker entrypoint runs and non-Telys connector configuration is unchanged. Telys credentials or connector configuration are rejected while disabled. |
| `TELYS_HOME` | SDK default | Persistent SDK runtime and login-state directory; the example uses `/runpod-volume/telys-home`. |
| `TELYS_PATH` | — | Persistent embedded-engine data path. Remote-engine configuration is described in the example README. |
| `TELYS_API_KEY` / `TELYS_OAUTH_TOKEN` | — | Optional first-run provisioning secrets. API-key provisioning takes precedence; failures never fall back to the other mechanism. Both are removed from the environment after successful provisioning. |
| `KV_TRANSFER_CONFIG` | Telys connector when enabled | Automatically supplied for `TELYS_ENABLED=true` unless already set. A custom value must select `TelysKVConnector` from `telys_vllm.connector` with `kv_role=kv_both`. |
| `TELYS_VLLM_LOAD_ASYNC` | `0` when enabled | Async KV loading is unsupported; attempts to enable it through the environment or connector extra config fail startup. |

See the example README for the build command, persistent paths, provisioning flow, and
the real GPU/model/endpoint acceptance checks that remain necessary.
