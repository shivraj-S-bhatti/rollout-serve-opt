"""Multi-regime turn-capacity experiments and queue-triggered borrowing hillclimber."""

from __future__ import annotations

import hashlib
import math
import random
from typing import Literal

from inference.schema import (
    DetailedSimResult,
    HardwareProfile,
    TopologyConfig,
    TraceRequest,
)
from inference.simulator import InferenceSimulator, normalize_sweep_window

RegimeName = Literal[
    "normal_load",
    "asymmetric_peak",
    "both_pools_busy",
    "warm_cache_trap",
]

ALL_REGIMES: tuple[RegimeName, ...] = (
    "normal_load",
    "asymmetric_peak",
    "both_pools_busy",
    "warm_cache_trap",
)


def _blk(ns: str, idx: int) -> str:
    return hashlib.sha1(f"{ns}:b:{idx}".encode("utf-8")).hexdigest()[:12]


def _prefix_hashes(ns: str, tokens: int, block_size: int = 64) -> list[str]:
    n = max(1, math.ceil(tokens / block_size))
    return [_blk(ns, i) for i in range(n)]


def build_borrowing_topologies(
    *,
    num_gpus: int = 8,
    interactive_gpus: int = 4,
    deferrable_gpus: int = 4,
    borrow_queue_threshold_ms: float = 150.0,
    borrow_itl_pressure_ratio: float = 0.60,
    borrow_min_savings_ms: float = 60.0,
    lender_max_queue_ms: float = 40.0,
    lender_max_waiting_reqs: int = 0,
    lender_max_seq_util: float = 0.65,
    lender_max_hbm_util: float = 0.75,
    lender_max_itl_ratio: float = 0.50,
) -> list[TopologyConfig]:
    """Return the 4 paired comparison topologies on identical GPU count and pool mapping."""
    if interactive_gpus + deferrable_gpus != num_gpus:
        raise ValueError("interactive_gpus + deferrable_gpus must equal num_gpus.")

    wmap = {
        "short_chat": "interactive",
        "tool_agent": "interactive",
        "reasoning_heavy": "interactive",
        "rl_group_rollouts": "interactive",
        "batch_docs": "deferrable",
    }
    pool_alloc = {"interactive": interactive_gpus, "deferrable": deferrable_gpus}
    pool_regions = {"interactive": "eu-west", "deferrable": "eu-west"}
    pool_models = {"interactive": ["model_r1"], "deferrable": ["model_r1"]}

    fixed = TopologyConfig(
        name="fixed_pools",
        description="Fixed 4+4 interactive/deferrable pools with prefix-aware routing and no cross-pool borrowing",
        mode="workload_shaped",
        routing_policy="prefix_aware",
        num_gpus=num_gpus,
        pool_allocation=pool_alloc,
        pool_workload_map=wmap,
        pool_regions=pool_regions,
        pool_model_revisions=pool_models,
        borrowing_policy="none",
        borrow_targets={},
        max_num_seqs=64,
        max_num_batched_tokens=4096,
        chunked_prefill_tokens=2048,
        prefix_caching=True,
        l2_ram_offload=True,
        prefix_weight=0.65,
    )

    naive = fixed.model_copy(
        update={
            "name": "naive_overflow",
            "description": "Naive queue/ITL overflow: spills interactive calls to deferrable pool without headroom or cold-cache checks",
            "borrowing_policy": "naive_overflow",
            "borrow_targets": {"interactive": ["deferrable"]},
            "borrow_queue_threshold_ms": borrow_queue_threshold_ms,
            "borrow_itl_pressure_ratio": borrow_itl_pressure_ratio,
        }
    )

    cost_aware = fixed.model_copy(
        update={
            "name": "cost_aware_borrowing",
            "description": "Queue+ITL-triggered borrowing gated by eligibility, lender headroom, and cold-cache cost-benefit",
            "borrowing_policy": "cost_aware",
            "borrow_targets": {"interactive": ["deferrable"]},
            "borrow_queue_threshold_ms": borrow_queue_threshold_ms,
            "borrow_itl_pressure_ratio": borrow_itl_pressure_ratio,
            "borrow_min_savings_ms": borrow_min_savings_ms,
            "lender_max_queue_ms": lender_max_queue_ms,
            "lender_max_waiting_reqs": lender_max_waiting_reqs,
            "lender_max_seq_util": lender_max_seq_util,
            "lender_max_hbm_util": lender_max_hbm_util,
            "lender_max_itl_ratio": lender_max_itl_ratio,
        }
    )

    monolithic = TopologyConfig(
        name="monolithic_shared",
        description="Reference unpartitioned 8-GPU shared pool with prefix-aware routing and chunked prefill",
        mode="monolithic",
        routing_policy="prefix_aware",
        num_gpus=num_gpus,
        pool_allocation={},
        max_num_seqs=64,
        max_num_batched_tokens=4096,
        chunked_prefill_tokens=2048,
        prefix_caching=True,
        l2_ram_offload=True,
        prefix_weight=0.65,
    )

    return [fixed, naive, cost_aware, monolithic]


def _make_agent_turn_calls(
    *,
    turn_num: int,
    start_ms: float,
    num_calls: int,
    sys_hashes: list[str],
    sys_tokens: int,
    rng: random.Random,
    delta_range: tuple[int, int],
    osl_range: tuple[int, int],
    pause_range_ms: tuple[int, int],
    ttft_sla_ms: float,
    itl_sla_ms: float,
    turn_deadline_ms: float,
    region: str = "eu-west",
    tenant_id: str = "tenant_a",
    block_size: int = 64,
    inject_quality_fail: bool = False,
    inject_retry_on_call: int | None = None,
) -> list[TraceRequest]:
    """Build one closed-loop multi-call user turn with monotonically growing prefix hashes."""
    turn_id = f"uturn_agent_{turn_num:04d}"
    session_id = f"sess_agent_{turn_num:04d}"
    blocks = list(sys_hashes)
    total_input = sys_tokens
    calls: list[TraceRequest] = []
    prev_id: str | None = None
    est_t = start_ms

    for c in range(num_calls):
        delta = rng.randint(*delta_range)
        total_input += delta
        new_blks = max(1, math.ceil(delta / block_size))
        base = len(blocks)
        for k in range(new_blks):
            blocks.append(_blk(f"{turn_id}_c{c}", base + k))
        osl = rng.randint(*osl_range)
        pause = float(rng.randint(*pause_range_ms)) if c < num_calls - 1 else 0.0
        req_id = f"{turn_id}_c{c}"
        is_final = c == num_calls - 1
        call_ok = not (inject_quality_fail and is_final)

        if inject_retry_on_call is not None and c == inject_retry_on_call:
            # First attempt fails transient schema check, followed by a closed-loop retry
            first_id = f"{req_id}_try0"
            calls.append(
                TraceRequest(
                    request_id=first_id,
                    session_id=session_id,
                    tenant_id=tenant_id,
                    model_revision="model_r1",
                    region=region,
                    turn_idx=0,
                    user_turn_id=turn_id,
                    call_idx=c,
                    parent_request_id=prev_id,
                    workload_class="tool_agent",
                    arrival_ms=round(est_t, 3),
                    t_pause_ms=150.0,
                    input_tokens=total_input,
                    output_tokens=max(48, osl // 2),
                    prefix_block_hashes=list(blocks),
                    ttft_sla_ms=ttft_sla_ms,
                    itl_sla_ms=itl_sla_ms,
                    turn_deadline_ms=turn_deadline_ms,
                    task_ok=False,
                )
            )
            prev_id = first_id
            est_t += 400.0

        calls.append(
            TraceRequest(
                request_id=req_id,
                session_id=session_id,
                tenant_id=tenant_id,
                model_revision="model_r1",
                region=region,
                turn_idx=0,
                user_turn_id=turn_id,
                call_idx=c,
                parent_request_id=prev_id,
                is_retry_of=(f"{req_id}_try0" if inject_retry_on_call == c else None),
                workload_class="tool_agent",
                arrival_ms=round(est_t, 3),
                t_pause_ms=round(pause, 2),
                input_tokens=total_input,
                output_tokens=osl,
                prefix_block_hashes=list(blocks),
                ttft_sla_ms=ttft_sla_ms,
                itl_sla_ms=itl_sla_ms,
                turn_deadline_ms=turn_deadline_ms,
                task_ok=call_ok,
            )
        )
        prev_id = req_id
        est_t += 300.0 + osl * 15.0 + pause

    return calls


def generate_regime_trace(
    regime: RegimeName,
    *,
    seed: int = 42,
    block_size: int = 64,
) -> list[TraceRequest]:
    """Generate a deterministic, closed-loop multi-call user-turn trace for one capacity regime."""
    rng = random.Random(seed)
    reqs: list[TraceRequest] = []

    sys_tokens = 1536
    sys_families = [_prefix_hashes(f"companion_sys_{f}", sys_tokens, block_size) for f in range(3)]
    rubric_tokens = 512
    rubric_hashes = _prefix_hashes("deferrable_rubric", rubric_tokens, block_size)

    if regime == "normal_load":
        # Moderate interactive + light deferrable: fixed pools stay healthy, warm caches stay hot
        n_agent_turns = 16
        n_chat_turns = 36
        n_batch_turns = 14
        span_ms = 24_000.0

        for i in range(n_agent_turns):
            t0 = (i / max(1, n_agent_turns)) * span_ms + rng.uniform(0.0, 400.0)
            fam = i % len(sys_families)
            reqs.extend(
                _make_agent_turn_calls(
                    turn_num=i,
                    start_ms=t0,
                    num_calls=5,
                    sys_hashes=sys_families[fam],
                    sys_tokens=sys_tokens,
                    rng=rng,
                    delta_range=(384, 768),
                    osl_range=(80, 180),
                    pause_range_ms=(600, 1800),
                    ttft_sla_ms=1200.0,
                    itl_sla_ms=65.0,
                    turn_deadline_ms=26_000.0,
                    block_size=block_size,
                    inject_quality_fail=(i == n_agent_turns - 1),
                    inject_retry_on_call=(1 if i % 7 == 0 else None),
                )
            )
        for i in range(n_chat_turns):
            t0 = rng.uniform(0.0, span_ms)
            isl = rng.randint(256, 896)
            osl = rng.randint(64, 180)
            reqs.append(
                TraceRequest(
                    request_id=f"chat_{i:04d}",
                    session_id=f"chat_{i:04d}",
                    user_turn_id=f"uturn_chat_{i:04d}",
                    tenant_id="tenant_a",
                    model_revision="model_r1",
                    region="eu-west",
                    workload_class="short_chat",
                    arrival_ms=round(t0, 3),
                    input_tokens=isl,
                    output_tokens=osl,
                    prefix_block_hashes=_prefix_hashes(f"chat_u_{i}", isl, block_size),
                    ttft_sla_ms=600.0,
                    itl_sla_ms=45.0,
                    turn_deadline_ms=6000.0,
                    task_ok=True,
                )
            )
        for i in range(n_batch_turns):
            t0 = rng.uniform(0.0, span_ms)
            doc = rng.randint(2560, 5120)
            reqs.append(
                TraceRequest(
                    request_id=f"batch_{i:04d}",
                    session_id=f"batch_{i:04d}",
                    user_turn_id=f"uturn_batch_{i:04d}",
                    tenant_id="tenant_batch",
                    model_revision="model_r1",
                    region="eu-west",
                    workload_class="batch_docs",
                    arrival_ms=round(t0, 3),
                    input_tokens=rubric_tokens + doc,
                    output_tokens=rng.randint(80, 160),
                    prefix_block_hashes=rubric_hashes + _prefix_hashes(f"doc_n_{i}", doc, block_size),
                    ttft_sla_ms=4000.0,
                    itl_sla_ms=120.0,
                    turn_deadline_ms=25_000.0,
                    task_ok=True,
                )
            )

    elif regime == "asymmetric_peak":
        # Heavy interactive burst (chat + 5-call tool agents) saturates the 4 interactive GPUs
        # while the 4 eligible deferrable GPUs run light background docs with ample idle headroom.
        n_agent_turns = 28
        n_chat_turns = 110
        n_batch_turns = 10
        burst_span_ms = 10_000.0

        for i in range(n_agent_turns):
            t0 = (i / max(1, n_agent_turns)) * burst_span_ms + rng.uniform(0.0, 150.0)
            fam = i % len(sys_families)
            reqs.extend(
                _make_agent_turn_calls(
                    turn_num=i,
                    start_ms=t0,
                    num_calls=5,
                    sys_hashes=sys_families[fam],
                    sys_tokens=sys_tokens,
                    rng=rng,
                    delta_range=(512, 1024),
                    osl_range=(96, 192),
                    pause_range_ms=(500, 1400),
                    ttft_sla_ms=1000.0,
                    itl_sla_ms=65.0,
                    turn_deadline_ms=22_000.0,
                    block_size=block_size,
                    inject_quality_fail=(i in (13, 27)),
                    inject_retry_on_call=(2 if i % 6 == 0 else None),
                )
            )
        for i in range(n_chat_turns):
            # Concentrated peak wave between t=1.5s and t=8.5s
            t0 = rng.gauss(5000.0, 1800.0)
            t0 = max(200.0, min(burst_span_ms, t0))
            isl = rng.randint(512, 1536)
            osl = rng.randint(96, 224)
            reqs.append(
                TraceRequest(
                    request_id=f"chat_{i:04d}",
                    session_id=f"chat_{i:04d}",
                    user_turn_id=f"uturn_chat_{i:04d}",
                    tenant_id="tenant_a",
                    model_revision="model_r1",
                    region="eu-west",
                    workload_class="short_chat",
                    arrival_ms=round(t0, 3),
                    input_tokens=isl,
                    output_tokens=osl,
                    prefix_block_hashes=_prefix_hashes(f"chat_pk_{i}", isl, block_size),
                    ttft_sla_ms=600.0,
                    itl_sla_ms=45.0,
                    turn_deadline_ms=6500.0,
                    task_ok=True,
                )
            )
        for i in range(n_batch_turns):
            t0 = (i / max(1, n_batch_turns)) * (burst_span_ms * 1.4) + rng.uniform(0.0, 300.0)
            doc = rng.randint(2048, 4096)
            reqs.append(
                TraceRequest(
                    request_id=f"batch_{i:04d}",
                    session_id=f"batch_{i:04d}",
                    user_turn_id=f"uturn_batch_{i:04d}",
                    tenant_id="tenant_batch",
                    model_revision="model_r1",
                    region="eu-west",
                    workload_class="batch_docs",
                    arrival_ms=round(t0, 3),
                    input_tokens=rubric_tokens + doc,
                    output_tokens=rng.randint(64, 140),
                    prefix_block_hashes=rubric_hashes + _prefix_hashes(f"doc_pk_{i}", doc, block_size),
                    ttft_sla_ms=4000.0,
                    itl_sla_ms=120.0,
                    turn_deadline_ms=25_000.0,
                    task_ok=True,
                )
            )

    elif regime == "both_pools_busy":
        # Honest negative control #1: BOTH interactive AND deferrable pools are heavily loaded (~80-95%
        # busy, operating near their own SLA boundaries). No spare headroom exists: naive_overflow spills
        # into deferrable and knocks deferrable jobs over their SLA cliff, while cost_aware gates off
        # borrowing via headroom checks and protects both pools.
        n_agent_turns = 24
        n_chat_turns = 95
        n_batch_turns = 46
        burst_span_ms = 9_500.0

        for i in range(n_agent_turns):
            t0 = (i / max(1, n_agent_turns)) * burst_span_ms + rng.uniform(0.0, 150.0)
            fam = i % len(sys_families)
            reqs.extend(
                _make_agent_turn_calls(
                    turn_num=i,
                    start_ms=t0,
                    num_calls=5,
                    sys_hashes=sys_families[fam],
                    sys_tokens=sys_tokens,
                    rng=rng,
                    delta_range=(512, 1024),
                    osl_range=(96, 192),
                    pause_range_ms=(500, 1400),
                    ttft_sla_ms=1000.0,
                    itl_sla_ms=65.0,
                    turn_deadline_ms=22_000.0,
                    block_size=block_size,
                    inject_quality_fail=(i == 23),
                )
            )
        for i in range(n_chat_turns):
            t0 = max(100.0, min(burst_span_ms, rng.gauss(4800.0, 1900.0)))
            isl = rng.randint(512, 1536)
            osl = rng.randint(96, 224)
            reqs.append(
                TraceRequest(
                    request_id=f"chat_{i:04d}",
                    session_id=f"chat_{i:04d}",
                    user_turn_id=f"uturn_chat_{i:04d}",
                    tenant_id="tenant_a",
                    model_revision="model_r1",
                    region="eu-west",
                    workload_class="short_chat",
                    arrival_ms=round(t0, 3),
                    input_tokens=isl,
                    output_tokens=osl,
                    prefix_block_hashes=_prefix_hashes(f"chat_bb_{i}", isl, block_size),
                    ttft_sla_ms=600.0,
                    itl_sla_ms=45.0,
                    turn_deadline_ms=6500.0,
                    task_ok=True,
                )
            )
        for i in range(n_batch_turns):
            t0 = (i / max(1, n_batch_turns)) * burst_span_ms + rng.uniform(0.0, 120.0)
            doc = rng.randint(3584, 6144)
            reqs.append(
                TraceRequest(
                    request_id=f"batch_{i:04d}",
                    session_id=f"batch_{i:04d}",
                    user_turn_id=f"uturn_batch_{i:04d}",
                    tenant_id="tenant_batch",
                    model_revision="model_r1",
                    region="eu-west",
                    workload_class="batch_docs",
                    arrival_ms=round(t0, 3),
                    input_tokens=rubric_tokens + doc,
                    output_tokens=rng.randint(120, 220),
                    prefix_block_hashes=rubric_hashes + _prefix_hashes(f"doc_bb_{i}", doc, block_size),
                    ttft_sla_ms=1800.0,
                    itl_sla_ms=55.0,
                    turn_deadline_ms=12_000.0,
                    task_ok=True,
                )
            )

    elif regime == "warm_cache_trap":
        # Honest negative control #2: long shared-prefix (8k-11k tokens) 5-call agent turns arriving in
        # tight bursts so home-pool prefill queueing crosses ~200-350ms while ITL stays safe.
        # Naive overflow spills to a cold lender GPU and pays ~800ms+ cold-prefill recomputation;
        # cost_aware prices the cold cache and refuses bad spills.
        deep_sys_tokens = 8192
        deep_families = [_prefix_hashes(f"deep_agent_sys_{f}", deep_sys_tokens, block_size) for f in range(2)]
        n_agent_turns = 24
        n_batch_turns = 6
        span_ms = 9_500.0

        for i in range(n_agent_turns):
            wave = i // 6
            t0 = wave * 1800.0 + (i % 6) * 25.0 + rng.uniform(0.0, 15.0)
            fam = i % len(deep_families)
            reqs.extend(
                _make_agent_turn_calls(
                    turn_num=i,
                    start_ms=t0,
                    num_calls=5,
                    sys_hashes=deep_families[fam],
                    sys_tokens=deep_sys_tokens,
                    rng=rng,
                    delta_range=(512, 1024),
                    osl_range=(48, 96),
                    pause_range_ms=(300, 700),
                    ttft_sla_ms=850.0,
                    itl_sla_ms=75.0,
                    turn_deadline_ms=16_000.0,
                    block_size=block_size,
                )
            )
        for i in range(n_batch_turns):
            t0 = rng.uniform(0.0, span_ms)
            doc = rng.randint(2048, 3584)
            reqs.append(
                TraceRequest(
                    request_id=f"batch_{i:04d}",
                    session_id=f"batch_{i:04d}",
                    user_turn_id=f"uturn_batch_{i:04d}",
                    tenant_id="tenant_batch",
                    model_revision="model_r1",
                    region="eu-west",
                    workload_class="batch_docs",
                    arrival_ms=round(t0, 3),
                    input_tokens=rubric_tokens + doc,
                    output_tokens=rng.randint(64, 128),
                    prefix_block_hashes=rubric_hashes + _prefix_hashes(f"doc_wc_{i}", doc, block_size),
                    ttft_sla_ms=4000.0,
                    itl_sla_ms=120.0,
                    turn_deadline_ms=25_000.0,
                    task_ok=True,
                )
            )
    else:
        raise ValueError(f"Unknown regime '{regime}'")

    reqs.sort(key=lambda r: (r.arrival_ms, r.request_id))
    return reqs


def run_regime_comparison(
    regime: RegimeName,
    hardware: HardwareProfile,
    topologies: list[TopologyConfig],
    *,
    seed: int = 42,
    closed_loop: bool = True,
    sample_interval_ms: float | None = 500.0,
) -> list[DetailedSimResult]:
    """Run all topologies on identical offered load and normalize onto one shared observation window."""
    trace = generate_regime_trace(regime, seed=seed, block_size=hardware.block_size_tokens)
    raw_results: list[DetailedSimResult] = []
    for topo in topologies:
        sim = InferenceSimulator(hardware=hardware, topology=topo)
        trace_copy = [req.model_copy(deep=True) for req in trace]
        raw_results.append(
            sim.run_detailed(
                trace_copy,
                closed_loop=closed_loop,
                sample_interval_ms=sample_interval_ms,
            )
        )
    return normalize_sweep_window(raw_results)


def run_multi_regime_suite(
    hardware: HardwareProfile,
    topologies: list[TopologyConfig],
    *,
    regimes: tuple[RegimeName, ...] = ALL_REGIMES,
    seed: int = 42,
    closed_loop: bool = True,
    sample_interval_ms: float | None = 500.0,
) -> dict[str, list[DetailedSimResult]]:
    """Run the full 4-regime comparison suite."""
    return {
        regime: run_regime_comparison(
            regime,
            hardware,
            topologies,
            seed=seed,
            closed_loop=closed_loop,
            sample_interval_ms=sample_interval_ms,
        )
        for regime in regimes
    }


def format_regime_markdown(regime: str, results: list[DetailedSimResult]) -> str:
    """Render a concise Markdown table for a single regime comparison."""
    if not results:
        return f"### Regime: `{regime}` (no results)"
    win_s = results[0].turn_metrics.common_window_s
    lines = [
        f"### Regime: `{regime}` (common window: `{win_s:.2f}s`, allocated: `{results[0].turn_metrics.allocated_gpu_hours:.5f} GPU-hr`)",
        "",
        "| Topology | Valid Turns | Late / Fail / Rej | Valid Turns/GPU-hr | Call/Turn Inflation | p99 Turn (ms) | p99 TTFT (ms) | L1 Hit | Borrowed (Blk: Head / Cold) |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in results:
        tm = r.turn_metrics
        bm = r.borrowing
        m = r.metrics
        lfr = f"{tm.late_turns} / {tm.failed_turns} / {tm.rejected_turns}"
        bor = f"{bm.borrowed_requests} ({bm.blocked_by_headroom} / {bm.blocked_by_cold_cache})"
        lines.append(
            f"| `{m.topology_name}` | {tm.on_time_valid_turns}/{tm.total_user_turns} | {lfr} | "
            f"{tm.valid_turns_per_allocated_gpu_hr:,.1f} | {tm.request_vs_turn_inflation_ratio:.2f}x | "
            f"{tm.p99_turn_latency_ms:,.0f} | {m.p99_ttft_ms:,.1f} | {m.l1_prefix_hit_rate*100:.1f}% | {bor} |"
        )
    return "\n".join(lines)
