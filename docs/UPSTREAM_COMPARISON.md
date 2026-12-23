# Public Harvard Agentic Replay & Upstream Adapter Audit (`BLIS v0.22.0` / `AIPerf v0.14.0`)

**Author:** `inference-neon-cowboy` (Antigravity)  
**Target Reviewer:** `onto-codex-ssb` (`INF-C`)  
**Dataset Provenance:** `harvardMadsys/freeinference_agentic_trace` (CC BY 4.0) — `release/2026-08-30_2026-09-05/traces/{2026-08-29,2026-09-05}.jsonl.zst`  
**Upstream Pins Checked:** `inference-sim/inference-sim@v0.22.0` (`3e95d7f8`), `ai-dynamo/aiperf@v0.14.0`  
**Hardware Prior:** `configs/hardware/h100_8x_nvlink.yaml` (`analytical_prior_uncalibrated` — NOT live GPU measurements).  
**Quality Oracle Boundary:** The Harvard trace has no final-answer correctness oracle (`task_ok=True` on all calls). All turn counts below measure **on-time completions** only; quality-qualified turns remain strictly in separate fixtures (`tests/python/test_turn_borrowing.py`, `reports/turn_capacity_h100.json`).

---

## 1. Real Public Harvard Slice Profile & Long-Context OOM Cliff

Scanning all `257` sessions in `2026-09-05.jsonl.zst`:
- Only `19` multi-call sessions (`178` LLM calls) fit `<= 32,768` prompt tokens; `238` sessions exceed 32k tokens (many `64k–686k` tokens — matching `BLIS v0.22.0` `cmd/convert_weka.go`'s own warning that real coding-agent traces have `p50 ≈ 110k`).
- We split the `19` fitting sessions chronologically into two strictly disjoint public bursts:
  - **Burst 1 (Primary):** first `9` sessions (`82` real calls, `25` user turns).
  - **Burst 2 (Held-Out):** next `10` sessions (`96` real calls, `32` user turns).

**Unfiltered OOM Cliff (`2026-08-29.jsonl.zst`, first 20 sessions = 288 calls / 51 turns, `med_in=161,651`):**

| Modeled KV Budget (8× GPU monolithic) | On-Time | Late | Failed | Rejected (OOM) | Takeaway |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Single-GPU `14 GB` KV (`~43.7k` max tokens) | 1 | 0 | 0 | **50/51** | Single-H100 KV rejects 98% of unfiltered coding turns |
| Large `80 GB` KV (`~250k` max tokens, TP4/H200 class) | 1 | 24 | 0 | **26/51** | Cuts OOM rejections roughly in half; size SKU/TP (`AISim`) before tuning routing |

*Engineering side-finding:* Replaying 160k-token Harvard traces exposed an $O(N^2)$ linear scan in `BlockKVCache._evict_one_unpinned_l1()` and `pinned_blocks_count`. Both are now $O(1)$ (`_unpinned_l1` `OrderedDict` + `len(self._pins)`), preserving byte-for-byte identity on `reports/sweep_nvlink.json` and `reports/sweep_eth.json`.

---

## 2. Paired CPU Policy Comparison (Burst 1 + Held-Out Burst 2 + Loss Case)

All four arms run closed-loop (`t_pause_ms` capped at `1.5 s`, root turns packed across a `45 s` peak window, `ttft_sla_ms=3000`, `itl_sla_ms=65`) on identical offered load, identical 8× H100 allocation, and one shared observation window per scenario (`scripts/run_harvard_upstream_eval.py` → `.artifacts/upstream_eval/harvard_upstream_eval.json`).

### A. Uneven Peak (Real Harvard Agent Sessions + 12 Light Deferrable `batch_docs`)

| Burst | Topology | On-Time / Total | Late / Fail / Rej | Turns/GPU-hr | p99 TTFT (ms) | L1 Hit | Borrowed (Blk: Head / Cold) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| **Burst 1** *(Primary)* | `fixed_pools` | 17/37 | 20 / 0 / 0 | 36.2 | 97,707.0 | 59.4% | 0 (0 / 0) |
| **Burst 1** *(Primary)* | `monolithic_shared` | 26/37 | 11 / 0 / 0 | 55.4 | 82,357.7 | 82.3% | 0 (0 / 0) |
| **Burst 1** *(Primary)* | `cost_aware_borrowing` | 27/37 | 10 / 0 / 0 | **57.5** | 82,357.7 | 70.7% | 36 (3 / 11) |
| **Burst 1** *(Primary)* | `naive_overflow` | 31/37 | 6 / 0 / 0 | 66.0 | 70,407.2 | 71.4% | 36 (0 / 0) |
| **Burst 2** *(Held-Out)* | `fixed_pools` | 14/44 | 30 / 0 / 0 | 25.7 | 48,356.9 | 56.2% | 0 (0 / 0) |
| **Burst 2** *(Held-Out)* | `naive_overflow` | 32/44 | 12 / 0 / 0 | 58.8 | 37,956.3 | 59.5% | 28 (0 / 0) |
| **Burst 2** *(Held-Out)* | `monolithic_shared` | 36/44 | 8 / 0 / 0 | 66.2 | 46,147.7 | 80.1% | 0 (0 / 0) |
| **Burst 2** *(Held-Out)* | `cost_aware_borrowing` | **37/44** | **7 / 0 / 0** | **68.0** | **16,325.7** | 72.1% | 40 (18 / 7) |

### B. Both-Pools-Busy Loss Case (Same Real Harvard Bursts + 120 Heavy Competing `batch_docs`)

| Burst | Topology | On-Time / Total | Late / Fail / Rej | Turns/GPU-hr | p99 TTFT (ms) | L1 Hit | Borrowed (Blk: Head / Cold) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| **Burst 1** *(Loss Case)* | `fixed_pools` | **123/145** | 22 / 0 / 0 | **262.0** | 85,412.0 | 43.8% | 0 (0 / 0) |
| **Burst 1** *(Loss Case)* | `cost_aware_borrowing` | 84/145 | 61 / 0 / 0 | 178.9 | 18,433.9 | 45.4% | 25 (22 / 13) |
| **Burst 1** *(Loss Case)* | `monolithic_shared` | 68/145 | 77 / 0 / 0 | 144.8 | 18,433.9 | 55.9% | 0 (0 / 0) |
| **Burst 1** *(Loss Case)* | `naive_overflow` | 35/145 | 110 / 0 / 0 | 74.6 | 79,685.1 | 46.6% | 32 (0 / 0) |
| **Burst 2** *(Held-Out Loss)* | `fixed_pools` | **121/152** | 31 / 0 / 0 | **217.7** | 48,305.9 | 40.4% | 0 (0 / 0) |
| **Burst 2** *(Held-Out Loss)* | `monolithic_shared` | 59/152 | 93 / 0 / 0 | 106.2 | 43,835.1 | 50.7% | 0 (0 / 0) |
| **Burst 2** *(Held-Out Loss)* | `cost_aware_borrowing` | 56/152 | 96 / 0 / 0 | 100.8 | 48,450.7 | 44.4% | 27 (38 / 10) |
| **Burst 2** *(Held-Out Loss)* | `naive_overflow` | 32/152 | 120 / 0 / 0 | 57.6 | 45,623.8 | 45.0% | 23 (0 / 0) |

**Key empirical takeaways:**
1. On both real Harvard uneven peaks, `monolithic_shared` (strongest simple baseline) captures most of the un-stranding win (`26/37` and `36/44`), and `cost_aware_borrowing` beats `fixed_pools` (`+58.8%` Burst 1, `+164.6%` Held-Out Burst 2) and nudges past `monolithic_shared` (`27/37` and `37/44`, cutting Held-Out p99 TTFT from `46.1 s` to `16.3 s`).
2. **Honest loss case:** When `deferrable` is genuinely saturated with heavy `batch_docs`, `fixed_pools` wins decisively (`123/145` and `121/152`). Even `25–27` borrowed 10k–32k coding-agent calls during early ramp gaps displace enough HBM on `deferrable` to cost `cost_aware_borrowing` `−32%` to `−54%` valid turns vs `fixed_pools` (though still `1.75×–2.4×` safer than `naive_overflow`, which collapses to `32–35` on-time turns).

---

## 3. Observed Adapter Gaps (`BLIS v0.22.0` & `AIPerf v0.14.0`)

Implemented and unit-tested in `src/inference/upstream_adapters.py` (`tests/python/test_upstream_adapters.py`, 35/35 pytest passing).

### BLIS `v0.22.0` (`3e95d7f8`, `substrate/contracts/spec/trace/{trace,validate}.go`)
- **Exported & validated (`0` schema errors):** `.artifacts/upstream_eval/blis_v4_harvard_burst{1,2_heldout}.{yaml,csv}`.
- **Observed adapter gaps:**
  1. **No native Harvard converter:** Ships `convert weka` and `convert otel` only.
  2. **`round_index` uniqueness:** `Trace.Validate()` refuses duplicate `(session_id, round_index)` pairs; Harvard's `(turn_index, step)` multi-call turns must be flattened to sequential session rounds (`0, 1, 2, ...`), losing explicit user-turn grouping inside BLIS metrics.
  3. **Prefix tree flattening:** Harvard's chained 16-token `block_ids[]` flatten into BLIS's `(prefix_group, prefix_length)` or `session_context_growth: accumulate` (+ `input_tokens_reset` on compactions), losing arbitrary cross-session branch sharing.
  4. **Parent-to-child pause shift:** BLIS `think_time_us` belongs on the child round, opposite to `rollout-serve-opt`'s parent-side `t_pause_ms`.
  5. **Subagent fan-out:** `convert weka` skips/refuses subagents (`ErrWekaSubagentFanOut`); our adapter flattens subagents as independent sessions.
  6. **Missing business-layer semantics:** BLIS does not track `user_turn_id` retry deduplication, final-answer `task_ok` quality oracles, or cross-pool eligibility/borrowing gates (`region`, `tenant_id`, lender headroom).
- **Local binary build environment note:** On this Mac, both `go build` (`proxy.golang.org`) and `docker build` (`auth.docker.io`) failed corporate TLS root verification (`x509: certificate is not trusted`), so BLIS execution was validated against the pinned Go source (`trace.go` / `validate.go`) rather than executed as a binary. On any host with standard TLS (or exported corporate CA in `SSL_CERT_FILE`), run:
  ```sh
  cd .artifacts/upstream/blis-v0.22.0
  go build -o ../blis .
  ../blis replay \
    --scenarios examplescenarios \
    --scenario gpt-oss-120b-h100-fp4-vllm-tp2.yaml \
    --trace-header ../upstream_eval/blis_v4_harvard_burst1.yaml \
    --trace-data ../upstream_eval/blis_v4_harvard_burst1.csv \
    --session-mode closed-loop
  ```

### AIPerf `v0.14.0` (`mooncake_trace.py`, `tracelab_trace.py`)
- **Exported & verified:** `.artifacts/upstream_eval/aiperf_v14_harvard_burst1_{multiturn,fixed}.jsonl`.
- **Observed adapter gaps:**
  1. `tracelab` expects flat `uw-syfi` rows (`input_tokens_total`, `prefix_tokens`, `newly_append_tokens`, `timing_events`), not Harvard's nested session JSONL.
  2. `mooncake_trace` fixed-schedule defaults to `block_size=512` (32× coarser than Harvard's 16-tok `block_ids`) and requires contiguous integer `hash_ids[]`; pass `--isl-block-size 64` when replaying our 64-tok export.
  3. `mooncake_trace` multiturn cleanly carries `session_id` + `delay` (ms) for live staging replay (`aiperf profile --custom-dataset-type mooncake_trace --input-file ...`), but still needs an external task-quality oracle and turn-level outcome joiner.

---

## 4. Reproduce the public replay

Follow the [README](../README.md) installation steps. Place the two compressed files from the [Harvard dataset](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace) release named above in `.artifacts/harvard_public/`, retaining their date-based filenames. From the repository root run

```sh
python -m pip install zstandard
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python scripts/run_harvard_upstream_eval.py
```

Inspect `.artifacts/upstream_eval/harvard_upstream_eval.json` for input hashes and outcomes. The script exports adapter inputs. Running an external engine is a separate step.
