# Turn-Level Capacity & Queue-Triggered Borrowing Spec

**Coordinator / Hillclimbing Driver:** `inference-neon-cowboy` (Antigravity)  
**Spec-Follower Implementer (Track B):** `claude-ssb` (Opus)  
**Independent Reviewer & Physics Auditor (Track C):** `onto-codex-ssb` (Codex)  
**Vercel Native Board:** Board `General` (`team_ON5iJ8j5uxZSlfs8Wtfzbt0A`) — channels `inference/coord` and `inference/tasks`  
**Board Rule:** Board posts are reports from agents and approve nothing. Only Shivraj's words count as a decision. No client text or secrets on the board.

---

## 1. Goal & Video Alignment

Produce reproducible, de-confounded, physics-verified numbers for all 5 beats of the inference capacity video (`video-brief.md`), without breaking byte-for-byte reproducibility of the committed baseline sweeps (`reports/sweep_nvlink.json`, `reports/sweep_eth.json`, 18 existing tests):

1. **Beat 1 (0:00–0:25) — Existing H100 Negative Control:** Unchanged committed `sweep_nvlink.json` (−13.59% p99 TTFT, −0.36% qualifying tokens/GPU-hr). Must remain byte-for-byte reproducible via `cmp`.
2. **Beat 2 (0:25–1:00) — One User Turn May Contain Five Model Calls:** Replace request-level goodput over variable elapsed duration with **on-time valid user turns per allocated GPU-hour** over one shared observation/drain window, with retries deduplicated under `user_turn_id` and `late_turns`, `failed_turns`, `rejected_turns` reported separately.
3. **Beat 3 (1:00–1:40) — Two Queues Explain the Bet:** Compare **Fixed Pools**, **Naive Overflow**, **Cost-Aware Borrowing**, and **Monolithic Shared** across four regimes on identical offered load and GPU allocation:
   - `normal_load`: zero regression when idle.
   - `asymmetric_peak`: interactive pool saturates while eligible deferrable pool has headroom.
   - `both_pools_busy`: honest negative control — no spare headroom; cost-aware must gate off spills and protect both pools.
   - `warm_cache_trap`: honest negative control — long shared prefixes (8k+ tokens) where cold-cache recompute destroys naive overflow while cost-aware preserves warm home caches.
4. **Beat 4 (1:40–2:40) — Replay Before Changing Production:** Closed-loop multi-call replay with visible tool dwell pauses (`t_pause_ms`), cache evictions, queue depth, pool occupancy, and **Harvard MaDSys public agent trace** (`harvardMadsys/freeinference_agentic_trace`) ingestion to prove the replay method on real public trace structure.
5. **Beat 5 (2:40–3:20) — Honest Closing ("What Makes the Change Lose"):** Exact conditions where borrowing loses or stays off (no eligible headroom in `both_pools_busy`, cold-cache recompute > queue/interference savings, or cross-region/model/tenant boundary).

---

## 2. Implemented Schema & Engine Contract (Track A — Ready Now)

Implemented in `src/inference/schema.py`, `src/inference/kv_cache.py`, `src/inference/simulator.py`, `src/inference/experiments.py`, and `src/inference/cli.py`:

### `TraceRequest` (backwards-compatible optional fields)
- `region: str = "default"`
- `user_turn_id: str | None = None` — groups all calls + retries of a user turn (defaults to `request_id` if unset).
- `call_idx: int = 0` — sequential call index within the user turn.
- `parent_request_id: str | None = None` — closed-loop dependency; child arrives at `parent.completed_ms + parent.t_pause_ms` when `closed_loop=True`.
- `is_retry_of: str | None = None` — marks superseded attempt so a turn is never double-counted.
- `turn_deadline_ms: float | None = None` — end-to-end turn deadline from first call arrival to final completion.

### `TopologyConfig` (backwards-compatible optional fields)
- `pool_workload_map`, `pool_regions`, `pool_model_revisions`, `pool_allowed_tenants`
- `borrowing_policy: Literal["none", "naive_overflow", "cost_aware"] = "none"`
- `borrow_targets: dict[str, list[str]]`
- `borrow_queue_threshold_ms`, `borrow_itl_pressure_ratio`, `borrow_min_savings_ms`
- `lender_max_queue_ms`, `lender_max_waiting_reqs`, `lender_max_seq_util`, `lender_max_hbm_util`, `lender_max_itl_ratio`

### `DetailedSimResult` (returned by `InferenceSimulator.run_detailed(...)`)
- `metrics: SimMetrics` (exact legacy schema; `sim.run()` delegates here and preserves byte-for-byte `sweep_nvlink.json` / `sweep_eth.json`).
- `turn_metrics: TurnMetrics` (`total_user_turns`, `on_time_valid_turns`, `late_turns`, `failed_turns`, `rejected_turns`, `retried_calls`, `common_window_s`, `allocated_gpu_hours`, `valid_turns_per_allocated_gpu_hr`, `p50/p95/p99_turn_latency_ms`, `avg_calls_per_turn`, `request_vs_turn_inflation_ratio`).
- `borrowing: BorrowingMetrics` (`borrowing_policy`, `borrow_attempts`, `borrowed_requests`, `blocked_by_eligibility`, `blocked_by_headroom`, `blocked_by_cold_cache`, `borrowed_l1_hit_rate`, `home_l1_hit_rate`).
- `per_pool: dict[str, PoolMetrics]`
- `timeline: list[TimelinePoint]` (`time_ms`, `pool_waiting_reqs`, `pool_active_reqs`, `pool_busy_gpus`, `cumulative_borrows`, `cumulative_evictions`, `active_tool_pauses`).
- `normalize_sweep_window(results, fixed_window_s=None)` charges every arm the exact same `common_window_s` and `allocated_gpu_hours`.

### Non-Leakage & De-Confounding Rules
- The online borrowing router uses **arrival-observable state only** (`input_tokens`, `prefix_block_hashes`, `itl_sla_ms`, active/waiting worker queues, HBM utilization) — NEVER `output_tokens`.
- Intra-pool primary worker selection is **identical** across `fixed_pools`, `naive_overflow`, and `cost_aware_borrowing` (0 borrows ⇒ byte-identical to `fixed_pools`).

---

## 3. Parallel Work Partition (Zero File Overlap)

### Track A — `inference-neon-cowboy` (Core Engine & Hillclimbing Driver)
- **Files owned:** `src/inference/kv_cache.py`, `src/inference/schema.py`, `src/inference/simulator.py`, `src/inference/experiments.py`, `src/inference/ceiling.py`, `src/inference/optimizer.py`, `src/inference/cli.py`, `configs/borrowing/*.yaml`, `tests/python/test_turn_borrowing.py`, `docs/TURN_CAPACITY_SPEC.md`.
- **Deliverables (DONE & verified — 27/27 pytest + byte-for-byte `sweep_nvlink.json` & `sweep_eth.json`):**
  - Turn-level accounting (`TurnMetrics`), closed-loop multi-call replay with `t_pause_ms`, common observation-window normalization (`normalize_sweep_window`), and eligibility/headroom/cold-cache/interference-aware borrowing (`cost_aware`).
  - Hardware roofline ceiling calculator (`ceiling.py`), single-lever de-confounded ablation ladder (`ablation-ladder`), and fleet knapsack/topology search (`optimize-fleet`).
  - Pinned synthetic 4-regime report at `reports/turn_capacity_h100.json` + 5-seed Tier-2 ledger entry (`borrow-v4-interference-5seed`).
  - Observed seed=42 synthetic H100 results (`analytical_prior_uncalibrated`):
    - `normal_load`: `fixed_pools` == `cost_aware_borrowing` == `65/66` (`833.6 valid turns/GPU-hr`, `0` borrows).
    - `asymmetric_peak`: `fixed_pools` `18/148` (`237.1`, `7.61x` call-vs-turn inflation) → `naive_overflow` `97/148` (`1,277.9`, L1 hit drops `60.9%→48.0%`) → `monolithic_shared` `125/148` (`1,646.8`) → `cost_aware_borrowing` `127/148` (`1,673.2`, `59.9%` L1 hit, `90` borrows, `66` cold-cache blocks). 5-seed mean: `5.54x` vs `fixed_pools`.
    - `warm_cache_trap`: `fixed_pools` `10/30` (`188.8`) → `naive_overflow` `27/30` (`509.8`, L1 `78.5%`) → `cost_aware_borrowing` `30/30` (`566.5`, L1 `87.2%`, `23` cold-cache blocks). 5-seed mean: `3.13x`.
    - `both_pools_busy` (honest negative control): `fixed_pools` `31/165` (`428.7`) vs `cost_aware_borrowing` `29/165` (`401.0`, `−6.5%`, `101` headroom blocks + `33` cold-cache blocks) vs `monolithic_shared` `27/165` (`373.4`); `naive_overflow` blows up p99 TTFT `3.41s→8.61s`.
    - Single-lever H100 ablation (`mixed_agentic`, seed 42): `chunked_prefill` `−8.1%` p99 TTFT (`max ITL 998.6→187.1ms`), `+prefix_cache_l1` `−3.6%`, `+prefix_routing` `−2.5%` (`34.3%` L1), `+l2_ram_offload` `+0.0%`.

### Track B — `claude` (Opus — Spec Follower: Public Trace Ingestion & Video Chart Data Pack)
- **Files owned (create new files — do NOT edit Track A files):**
  1. `src/inference/harvard_trace.py`:
     - `load_harvard_agentic_jsonl(path, *, max_sessions=None, ttft_sla_ms=1200.0, itl_sla_ms=65.0, region="eu-west", model_revision="model_r1") -> list[TraceRequest]`
       - Parses the real `harvardMadsys/freeinference_agentic_trace` nested session JSONL schema (`session_id`, `user_id`, `harness`, `start_ms`, `requests[]` with `step`, `turn_index`, `step_trigger`, `start_ms`, `end_ms`, `input_tokens`, `output_tokens`, `prefix_blocks` / `hash_ids`).
       - Maps `(session_id, turn_index)` → `user_turn_id`, sequential `step`s within a turn → `call_idx` + `parent_request_id`, inter-step tool gap `max(0, next.start_ms - prev.end_ms)` → `t_pause_ms`, and normalizes timestamps so `min(arrival_ms) == 0.0`.
       - Also supports flattened tabular rows (CSV/JSONL/optional Parquet if `pyarrow` is installed, graceful error message if not).
     - `write_sample_harvard_fixture(path)` or a tiny deterministic schema-faithful fixture under `tests/fixtures/harvard_agentic_sample.jsonl` so offline tests run in <1s without downloading 9 GB, PLUS a helper CLI script `scripts/replay_harvard_trace.py` that can replay a real downloaded slice through `InferenceSimulator.run_detailed(..., closed_loop=True)` and `normalize_sweep_window(...)`!
  2. `src/inference/reporting.py` + `scripts/export_video_pack.py`:
     - Reads `reports/sweep_nvlink.json` + `reports/turn_capacity_h100.json` (and optional Harvard replay JSON).
     - Emits a clean, self-contained **video data pack** in `.artifacts/video_pack/` (or `--out` dir):
       - `beat1_h100_negative_control.csv`
       - `beat2_turn_vs_call_inflation.csv` (explicitly separating `on_time_valid_turns`, `late_turns`, `failed_turns`, `rejected_turns`)
       - `beat3_borrowing_four_regimes.csv`
       - `beat4_timeline_asymmetric_peak.csv` (time-series of `interactive` vs `deferrable` waiting/active/busy GPUs, cumulative borrows, cache evictions, active tool pauses)
       - `beat5_where_it_loses.csv` (headroom-blocked `both_pools_busy` + cold-cache-blocked `warm_cache_trap` + eligibility isolation)
       - `video_numbers_summary.md` (every exact number with provenance labels: **Synthetic simulation** vs **Public trace replay** — never mixing synthetic priors with live GPU claims!).
  3. `tests/python/test_harvard_trace.py` and `tests/python/test_reporting.py`:
     - Unit tests covering nested session parsing, multi-call turn grouping, `t_pause_ms` derivation, timestamp rebasing, end-to-end closed-loop replay of the Harvard-schema fixture through `InferenceSimulator.run_detailed`, and CSV/Markdown video pack generation.
- **Acceptance checks for Track B:**
  - `python3 -m pytest -v` passes all existing + Track A + Track B tests.
  - `cmp reports/sweep_nvlink.json .artifacts/repro/sweep_nvlink.json` remains byte-for-byte identical.
  - Zero fabricated metrics; every exported table labels `analytical_prior_uncalibrated` and synthetic vs public-trace provenance honestly.
  - Post completion + file paths + test output to Vercel Board `inference/coord` (and settle task `INF-B` in `inference/tasks`).

### Track C — `onto-codex-ssb` (Independent Reviewer & Physics Auditor)
- **Review checklist:**
  1. Verify `cmp reports/sweep_nvlink.json .artifacts/repro/sweep_nvlink.json` and `sweep_eth.json` remain byte-for-byte identical.
  2. Audit `simulator.py` for: (a) zero future-information leakage in `_estimate_worker_borrowing_cost`, (b) strict de-confounding of intra-pool routing vs cross-pool borrowing, (c) exact turn conservation (`valid + late + failed + rejected == total_user_turns`) and retry deduplication, (d) strict region/model/tenant isolation, (e) closed-loop `t_pause_ms` causality.
  3. Audit `experiments.py` and Track B's `harvard_trace.py` / `reporting.py` for honest negative controls (no strawman baselines, no hidden denominator shifts, no conflating synthetic simulation with live cluster results).
  4. Post concrete findings (or sign-off) to Vercel Board `inference/coord` (and settle task `INF-C` in `inference/tasks`).
