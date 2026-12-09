# Live GPU Calibration Handoff Spec (For Any GPU Agent)

**Purpose:** Let any agent running a real GPU box (RunPod, Modal, Lambda, AWS, OUTSCALE, or local) capture a **10–15 minute, zero-content calibration bundle** that plugs directly into `rollout-serve-opt` (`src/inference/calibration.py`) to close the `<10%` sim-vs-real error gate.

**Privacy / safety:** Never record prompt text, responses, user IDs, or secrets. Capture **hardware metadata, step/request timestamps, and token counts only**.

---

## 1. Environment Knobs (Customize to Wherever You Are Running)

Any GPU, model, or serving engine works as long as you record what you ran in `env_manifest.json`. Recommended defaults:

| Knob | Default (change to fit your box) | Notes |
| --- | --- | --- |
| `GPU_SKU` | Whatever you already have (`H100`, `L40S`, `A100-80GB`, `A10G`, `B200`) | 1 GPU is plenty for step-model calibration; 2–8 GPUs optional for multi-worker routing checks |
| `ENGINE` | `vllm` (or `sglang`) | Match whatever you're already running |
| `MODEL` | Any open weights loaded on the box (e.g. `Qwen2.5-7B/14B/32B`, `Llama-3.1-8B/70B`, FP8 or BF16) | Smaller models on 1 GPU still validate the exact same 5-term clock physics |
| `PREFIX_CACHING` | `true` (record exact flags) | Also record `chunked_prefill`, `max_num_seqs`, `max_num_batched_tokens`, `block_size` |
| `TP_SIZE` | `1` (or match your deployment) | Record `tp_size` and `kv_hbm_gb_per_gpu` from engine startup logs |
| `LOAD_GEN` | `aiperf` (or simple async OpenAI-compatible replay script if `aiperf` isn't installed) | Use our exported Mooncake JSONL bursts if available, or scale prompt lengths down to fit the GPU's `max_model_len` |

---

## 2. Two-Burst Protocol (Strict Train / Held-Out Split)

To avoid overfitting the simulator to one run:

1. **Warmup (30 s):** Send 5–10 dummy requests so CUDA graphs / KV pool allocate and warm up. Discard warmup logs.
2. **Burst A — Calibration Run (~3–5 min):**
   - Replay a realistic bursty mix (short + long prompts, shared prefixes, varying concurrency 1 → `max_num_seqs`).
   - Recommended input: `.artifacts/upstream_eval/aiperf_v14_harvard_burst1_fixed.jsonl` (scale `input_length` down proportionally if your GPU has `<32k` max context, and record the scale factor).
   - Output: `step_observations_burst_a.jsonl` (Tier A) + `request_outcomes_burst_a.jsonl`.
3. **Burst B — Held-Out Validation Run (~3–5 min, different seed / arrival shape):**
   - Replay a *disjoint* burst (e.g., higher concurrency or different prefix reuse ratio, or Burst 2 from `run_harvard_upstream_eval.py`).
   - **Rule:** Do NOT fit coefficients on Burst B. We fit on Burst A, run our simulator on Burst B's arrivals, and compare predicted vs. observed `p50/p95/p99 TTFT`, `p50/p95 ITL`, and `throughput`.
   - Output: `request_outcomes_burst_b_heldout.jsonl`.
4. **Optional Bonus (~2 min, CPU-only on the same clean Linux VM):**
   - Run pinned upstream `BLIS v0.22.0` (`3e95d7f8`) on `.artifacts/upstream_eval/blis_v4_harvard_burst{1,2_heldout}.{yaml,csv}` and save stdout/JSON as `blis_cross_check.json`.

---

## 3. Exact Output Bundle (4 Files to Hand Back)

Drop all outputs into one directory (e.g. `calibration_bundle_<gpu>_<date>/`):

### File 1 · `env_manifest.json` (Required)
```json
{
  "captured_at_utc": "2026-12-09T00:00:00Z",
  "provider": "runpod | modal | lambda | outscale | local",
  "gpu_model": "H100-SXM-80GB",
  "num_gpus": 1,
  "tp_size": 1,
  "cpu_model": "AMD EPYC ...",
  "cpu_cores": 32,
  "host_ram_gb": 128,
  "pcie_gen": "Gen5 x16",
  "engine": "vllm",
  "engine_version": "0.x.y",
  "model_id": "Qwen/Qwen2.5-14B-Instruct",
  "quantization": "bf16 | fp8",
  "kv_hbm_gb_per_gpu": 34.2,
  "kv_gb_per_token": 0.0001953,
  "block_size_tokens": 16,
  "max_num_seqs": 64,
  "max_num_batched_tokens": 4096,
  "enable_prefix_caching": true,
  "enable_chunked_prefill": true,
  "cli_command": "vllm serve ...",
  "trace_scale_note": "unmodified | scaled 0.5x to fit 16k ctx"
}
```
*(How to get `kv_hbm_gb_per_gpu` and `kv_gb_per_token`: vLLM/SGLang print `Available KV cache memory: X GiB` and `# GPU blocks: N` on startup; `kv_gb_per_token = kv_hbm_gb_per_gpu / (N * block_size_tokens)`.)*

### File 2 · `step_observations_burst_a.jsonl` (Tier A — Ideal; feeds `fit_latency_coeffs` directly)
Matches `StepObservation` in `src/inference/calibration.py` exactly (one JSON object per forward step, at least 50–500 steps spanning empty, prefill-heavy, and decode-heavy batches):
```json
{"prefill_tokens": 1024, "attn_quad_work": 2.097, "decode_tokens": 12, "kv_read_gb": 1.84, "observed_step_ms": 74.2}
```
- `prefill_tokens`: new non-cached prompt tokens processed in this step.
- `attn_quad_work`: `sum(p_i * c_i) / 1e6` over prefill sequences in the step (`p_i` = new tokens, `c_i` = total context length including cached prefix).
- `decode_tokens`: number of sequences generating 1 decode token in this step.
- `kv_read_gb`: total KV cache bytes read during the step in GB (`sum(context_tokens_i) * kv_gb_per_token`).
- `observed_step_ms`: wall-clock duration of the GPU forward step in ms.

*Fallback (Tier B — if engine build makes step hooks awkward):* Omit File 2 and still deliver Files 1, 3, and 4 with high-resolution per-request `ttft_ms` and per-token `itl_ms` arrays across varying prompt lengths (256, 1k, 4k, 16k) and concurrencies (1, 4, 16, 32). We can fit the same 5 coefficients from Tier B with a secondary script.

### File 3 & File 4 · `request_outcomes_burst_a.jsonl` & `request_outcomes_burst_b_heldout.jsonl` (Required)
One JSON line per completed or rejected request (timing & counts only, zero prompt text):
```json
{
  "request_id": "req_001",
  "session_id": "sess_01",
  "arrival_ms": 120.4,
  "first_token_ms": 214.8,
  "completed_ms": 1842.3,
  "input_tokens": 4096,
  "cached_prefix_tokens": 2048,
  "output_tokens": 180,
  "ttft_ms": 94.4,
  "mean_itl_ms": 9.09,
  "p95_itl_ms": 14.2,
  "status": "ok | timeout | oom_rejected | error"
}
```

---

## 4. What Opus (`claude-ssb`) Can Build Locally Ahead of Time

To make execution on the GPU box a single command, Opus (or any agent picking up `INF-D` Part 1) can package:
1. `scripts/capture_gpu_calibration.py` (stdlib + `httpx`/`aiohttp`, zero exotic deps):
   - Queries `/v1/models` and optional `/metrics` on `http://localhost:8000` (works against both `vLLM` and `SGLang`).
   - Runs Warmup → Burst A → Burst B from any Mooncake JSONL or built-in calibration sweep (with `--max-ctx` auto-scaling so it never OOMs on smaller GPUs).
   - Emits `env_manifest.json` + `request_outcomes_burst_{a,b_heldout}.jsonl` automatically.
2. `scripts/vllm_step_logger.py` (optional lightweight hook / log parser for Tier A `step_observations_burst_a.jsonl`).
3. `scripts/verify_calibration_bundle.py`: consumes the returned 4-file bundle, runs `fit_latency_coeffs`, replays Burst B in `InferenceSimulator`, and prints the sim-vs-real `%` error table (`PASS <10%` vs `FAIL`).

---

## 5. Acceptance Gate (When the Bundle Comes Back)

- `fit_latency_coeffs()` fits cleanly with `R^2 >= 0.90` on Burst A step timings (or Tier B proxy fit).
- **Held-out Burst B** simulation matches live GPU measurements within **`<= 10%` median error** on `p50/p95 TTFT` and `throughput` (or documents the exact residual bias if >10% so we fix the physics, never fudge it).
- Calibrated `HardwareProfile` JSON committed under `configs/hardware/` with `calibration_source = "nnls_live_<gpu>_<date>"`.
