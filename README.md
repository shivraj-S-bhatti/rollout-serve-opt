# GPU Inference Capacity Benchmark

`rollout-serve-opt` replays the same LLM workload across serving configurations to show how routing, batching, KV caching, and prefill/decode placement affect latency and useful work per GPU-hour. Workloads include interactive chat, tool-using agents, and RL rollouts.

**[Who should run the next thousand jobs?](docs/COMPUTE.md)** Start with the illustrated proposal for companies combining owned GPUs, rentals, managed APIs and employee AI tools. The simulator tests the self-hosted part of that decision.

[Field manual and replay lab](docs/evidence/README.md) · [Single-L4 measurements](docs/evidence/corrected/NOTES.md) · [Two-replica pilot](docs/OUTSCALE_PILOT.md)

## Can routing absorb a peak without adding GPUs?

On a [held-out agent trace mixed with background jobs](docs/UPSTREAM_COMPARISON.md), fixed pools completed **14/44** turns on time, a shared pool **36/44**, and cost-aware borrowing **37/44**. When both pools were busy, fixed pools beat borrowing **121/152 to 56/152**. These are CPU simulations with analytical GPU timings. The trace measures deadlines only.

[Read the OUTSCALE pilot proposal](docs/OUTSCALE_PILOT.md) for the evidence, resource budget and conditions for testing two live replicas. [Inspect the four synthetic regimes](reports/turn_capacity_h100.json) or reproduce them after installation with the commands below.

## Reproduce the H100 sweep

This runs on a CPU with Python 3.11 or newer. Run from the repository root in a virtual environment.

```sh
python -m pip install -e '.[dev]'
rollout-serve-opt generate-traces --workload all --count 120 --seed 42 --out .artifacts/repro
rollout-serve-opt sweep \
  --trace .artifacts/repro/mixed_agentic.jsonl \
  --hardware configs/hardware/h100_8x_nvlink.yaml \
  --topologies configs/topologies \
  --out .artifacts/repro/sweep_nvlink.json
cmp reports/sweep_nvlink.json .artifacts/repro/sweep_nvlink.json
rollout-serve-opt turn-experiment --regime all --seed 42 --topologies configs/borrowing \
  --out .artifacts/repro/turn_capacity_h100.json
cmp reports/turn_capacity_h100.json .artifacts/repro/turn_capacity_h100.json
python -m pytest -q
```

The `all` workload option derives a seed for each workload. Keep it for an exact replay of the committed report.

---

## Architecture & Core Capabilities

1. **Five Canonical Workload Trace Archetypes (`src/inference/workloads.py`):**
   - `short_chat` — bursty arrivals, low ISL/OSL, tight TTFT (500 ms) and ITL (40 ms).
   - `tool_agent` — multi-turn trajectories with monotonically growing prefix trees (`prefix_block_hashes`) and realistic tool dwell pauses (`t_pause_ms` 1.5–12 s).
   - `batch_docs` — high-ISL (4k–12k) throughput sweeps with shared system/rubric prefixes.
   - `reasoning_heavy` — decode memory-bandwidth-bound chain-of-thought generations (1k–2.4k OSL).
   - `rl_group_rollouts` — GRPO-style `1 -> G` parallel rollout groups sharing 100% prompt-prefix hashes with verifier pauses and strict logprob-drift constraints.
   - Also includes a `load_mooncake_trace` converter for standard `(timestamp, input_length, output_length, hash_ids)` traces.

2. **Continuous-Batching & Interconnect-Aware Simulator (`src/inference/simulator.py`, `src/inference/kv_cache.py`):**
   - Iteration-level continuous batching with configurable `chunked_prefill_tokens` (`0` reproduces real unchunked prefill-vs-decode head-of-line stalls).
   - Tenant- and model-revision-scoped block prefix KV cache across **L1 HBM** and **L2 Host RAM** (`pcie_bw_gbps` restore penalty).
   - Explicit **Prefill/Decode (P/D) disaggregation** modeling link handshake + bandwidth transfer delay across **NVLink4** (450 GB/s), **RoCEv2** (40 GB/s), and **TCP Ethernet** (3 GB/s).
   - Multi-pool `workload_shaped_pools` partitioning to evaluate specialization gains vs. bin-packing fragmentation.

3. **NNLS Step Calibrator (`src/inference/calibration.py`):**
   - Recovers non-negative coefficients $(\alpha_0, \alpha_{\text{prefill}}, \alpha_{\text{attn\_quad}}, \alpha_{\text{decode}}, \alpha_{\text{kv}})$ from live GPU step observations (`scipy.optimize.nnls`).

4. **Reproducibility & RL Stability Guardrails (`src/inference/guardrails.py`):**
   - **Zero-Score Completeness Gate:** Incomplete, truncated, or schema-invalid outputs score `0` (prevents trading task validity for raw tokens/s).
   - **Logprob KL & Max-Diff Bounds:** Tracks token-level logprob divergence to prevent silent on-policy RL drift.
   - **Greedy Batch-Invariance Determinism Rate:** Measures output consistency across repeated trials under dynamic batch-size shifts.

---

## Key Physics Bugs Caught & Resolved

| Failure Mode Caught | Root Cause | Fix & Verified Invariant |
| :--- | :--- | :--- |
| **Cold-arrival cache leakage** | Inserting prompt blocks into L1 at admission let simultaneous cold arrivals illegally hit uncomputed KV blocks. | Added `active_uncomputed_blocks` HBM reservation; blocks only enter lookup-visible L1 after prefill completes (`0.0%` hit on simultaneous cold bursts). |
| **Hot-replica pile-up on `rl_group_rollouts`** | Bounded `[0, 1]` queue penalty let `prefix_weight = 0.65` route all parallel group rollouts behind one overloaded GPU. | Replaced bounded score with estimated TTFT latency cost (`est_queue_ms + decode_wait + uncached_prefill + pcie_restore`), balancing locality against backlog. |
| **Interconnect cliff & pool HBM starvation** | Static P/D assumes free KV movement and ignores decode-pool halving on decode-heavy traffic. | Modeled explicit `T_transfer` and per-worker HBM bounds: NVLink4 P/D cuts max ITL from `998.6 -> 27.7 ms`, whereas TCP Ethernet collapses P/D `p99 TTFT` (`43.3 s` vs. `1.83 s` monolithic+APC). |

---

## Synthetic Sweep Results (`mixed_agentic`, `seed=42`, `count=120`)

> All numbers below are generated deterministically by `src/inference/` under `analytical_prior_uncalibrated` hardware priors (`reports/sweep_nvlink.json`, `reports/sweep_eth.json`).

### 8× H100 SXM (`NVLink4`, 450 GB/s)

| Topology | Pareto | SLA Pass | p99 TTFT (ms) | p99 / max ITL (ms) | Goodput (tok/GPU-hr) | L1 / L2 Hit | Avg KV Xfer (ms) | Peak HBM |
| :--- | :---: | :---: | ---: | :---: | ---: | :---: | ---: | ---: |
| `disaggregated_pd` | no | 120/120 | 899.1 | 26.2 / 27.7 | 298,771 | 32.4% / 1.9% | 1.78 | 100.0% |
| `monolithic_apc_prefix` | YES | 119/120 | 868.2 | 17.0 / 169.1 | 364,617 | 34.3% / 0.0% | 0.00 | 100.0% |
| `monolithic_rr` | YES | 120/120 | 1004.8 | 19.1 / 998.6 | 365,919 | 0.0% / 0.0% | 0.00 | 100.0% |
| `workload_shaped_pools` | no | 120/120 | 868.2 | 19.2 / 169.1 | 326,805 | 34.5% / 0.0% | 0.00 | 100.0% |

### 8× L40S (`TCP_Ethernet`, 3 GB/s — Honest Negative Result for P/D)

| Topology | Pareto | SLA Pass | p99 TTFT (ms) | p99 / max ITL (ms) | Goodput (tok/GPU-hr) | L1 / L2 Hit | Avg KV Xfer (ms) | Peak HBM |
| :--- | :---: | :---: | ---: | :---: | ---: | :---: | ---: | ---: |
| `disaggregated_pd` | no | 69/120 | 43302.7 | 54.9 / 58.9 | 50,162 | 35.1% / 0.3% | 242.99 | 100.0% |
| `monolithic_apc_prefix` | YES | 119/120 | 1825.6 | 47.6 / 377.9 | 252,472 | 33.6% / 0.0% | 0.00 | 100.0% |
| `monolithic_rr` | no | 115/120 | 5555.0 | 48.4 / 2103.6 | 240,149 | 0.0% / 0.0% | 0.00 | 100.0% |
| `workload_shaped_pools` | no | 106/120 | 15306.8 | 53.1 / 371.1 | 153,248 | 34.1% / 0.0% | 0.00 | 100.0% |

---

## Live GPU calibration and output checks

```bash
# Fit real hardware coefficients from instrumented worker steps during replay. Match the template to the actual hardware.
rollout-serve-opt calibrate \
  --observations path/to/step_spans.jsonl \
  --hardware-template configs/hardware/h100_8x_nvlink.yaml \
  --hardware-out configs/hardware/h100_calibrated.yaml \
  --source-label sglang_h100_live_nnls

# Gate candidate configuration with Zero-Score + logprob-KL + batch-invariance checks
rollout-serve-opt guardrail \
  --baseline path/to/baseline_eval.jsonl \
  --candidate path/to/candidate_eval.jsonl
```

### Live Validation Roadmap
1. Replay generated `tool_agent` and `rl_group_rollouts` traces against live **SGLang** (RadixAttention + deterministic batch-invariant ops) and **vLLM v1** (`NixlConnector` + APC) via **AIPerf**.
2. Calibrate step coefficients with `calibrate`, verify `<10%` p95 sim-vs-real error, and log batch-invariance determinism & logprob-KL drift via `guardrail`.
3. See [`docs/SPEC.md`](docs/SPEC.md) for the mathematical model, stack alignment, and risk register.
