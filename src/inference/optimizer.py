"""Single-lever A/B ablation ladder and fleet knapsack/topology optimizer (sybil + Hyperloom style)."""

from __future__ import annotations

from pydantic import BaseModel

from inference.ceiling import RooflineCeiling, TopologyEfficiency, compute_roofline_ceiling, score_against_ceiling
from inference.schema import DetailedSimResult, HardwareProfile, TopologyConfig, TraceRequest
from inference.simulator import InferenceSimulator, normalize_sweep_window


class AblationStep(BaseModel):
    """Marginal impact of flipping exactly one serving configuration lever."""

    step_name: str
    lever_changed: str
    valid_turns_per_allocated_gpu_hr: float
    delta_valid_turns_pct_vs_prev: float
    p99_ttft_ms: float
    delta_p99_ttft_pct_vs_prev: float
    p99_itl_ms: float
    max_itl_ms: float
    l1_prefix_hit_rate: float
    l2_prefix_hit_rate: float


class FleetOptimizationReport(BaseModel):
    """Joint roofline + knapsack/topology search report for a given workload trace and GPU budget."""

    hardware_name: str
    calibration_source: str
    num_gpus: int
    ceiling: RooflineCeiling
    recommended_topology: str
    baseline_topology: str
    efficiency_table: list[TopologyEfficiency]
    results: list[DetailedSimResult]


def run_single_lever_ablation_ladder(
    hardware: HardwareProfile,
    trace: list[TraceRequest],
    *,
    closed_loop: bool = False,
) -> list[AblationStep]:
    """De-confound serving levers by flipping strictly ONE variable per step over a shared window."""
    base = TopologyConfig(
        name="0_baseline_rr_unchunked",
        mode="monolithic",
        routing_policy="round_robin",
        num_gpus=hardware.num_gpus,
        max_num_seqs=64,
        max_num_batched_tokens=16384,
        chunked_prefill_tokens=0,
        prefix_caching=False,
        l2_ram_offload=False,
        prefix_weight=0.0,
    )
    s1 = base.model_copy(
        update={
            "name": "1_plus_chunked_prefill",
            "chunked_prefill_tokens": 2048,
            "max_num_batched_tokens": 4096,
        }
    )
    s2 = s1.model_copy(
        update={
            "name": "2_plus_prefix_cache_l1",
            "prefix_caching": True,
        }
    )
    s3 = s2.model_copy(
        update={
            "name": "3_plus_prefix_routing",
            "routing_policy": "prefix_aware",
            "prefix_weight": 0.65,
        }
    )
    s4 = s3.model_copy(
        update={
            "name": "4_plus_l2_ram_offload",
            "l2_ram_offload": True,
        }
    )

    ladder = [
        (base, "none (round-robin, unchunked, no cache)"),
        (s1, "chunked_prefill_tokens: 0 -> 2048 (batch cap 4096)"),
        (s2, "prefix_caching: false -> true (L1 HBM)"),
        (s3, "routing_policy: round_robin -> prefix_aware (w=0.65)"),
        (s4, "l2_ram_offload: false -> true (Host RAM tier)"),
    ]

    raw: list[DetailedSimResult] = []
    for topo, _ in ladder:
        sim = InferenceSimulator(hardware=hardware, topology=topo)
        raw.append(sim.run_detailed([r.model_copy(deep=True) for r in trace], closed_loop=closed_loop))
    norm = normalize_sweep_window(raw)

    steps: list[AblationStep] = []
    for idx, (res, (_, lever)) in enumerate(zip(norm, ladder)):
        vt = res.turn_metrics.valid_turns_per_allocated_gpu_hr
        ttft = res.metrics.p99_ttft_ms
        if idx == 0:
            d_vt = 0.0
            d_ttft = 0.0
        else:
            prev_vt = max(1e-9, norm[idx - 1].turn_metrics.valid_turns_per_allocated_gpu_hr)
            prev_ttft = max(1e-9, norm[idx - 1].metrics.p99_ttft_ms)
            d_vt = ((vt - prev_vt) / prev_vt) * 100.0
            d_ttft = ((ttft - prev_ttft) / prev_ttft) * 100.0
        steps.append(
            AblationStep(
                step_name=res.metrics.topology_name,
                lever_changed=lever,
                valid_turns_per_allocated_gpu_hr=vt,
                delta_valid_turns_pct_vs_prev=round(d_vt, 2),
                p99_ttft_ms=ttft,
                delta_p99_ttft_pct_vs_prev=round(d_ttft, 2),
                p99_itl_ms=res.metrics.p99_itl_ms,
                max_itl_ms=res.metrics.max_itl_ms,
                l1_prefix_hit_rate=res.metrics.l1_prefix_hit_rate,
                l2_prefix_hit_rate=res.metrics.l2_prefix_hit_rate,
            )
        )
    return steps


def optimize_fleet_topology(
    hardware: HardwareProfile,
    trace: list[TraceRequest],
    *,
    closed_loop: bool = True,
    borrow_queue_threshold_ms: float = 150.0,
    borrow_itl_pressure_ratio: float = 0.70,
    borrow_min_savings_ms: float = 60.0,
    lender_max_queue_ms: float = 80.0,
    lender_max_itl_ratio: float = 0.65,
) -> FleetOptimizationReport:
    """Search monolithic, P/D, fixed-pool, and borrowed-pool candidates against hardware roofline."""
    n = hardware.num_gpus
    wmap = {
        "short_chat": "interactive",
        "tool_agent": "interactive",
        "reasoning_heavy": "interactive",
        "rl_group_rollouts": "interactive",
        "batch_docs": "deferrable",
    }
    regions = sorted({r.region for r in trace})
    primary_region = regions[0] if len(regions) == 1 else "default"
    pool_regions = {"interactive": primary_region, "deferrable": primary_region} if len(regions) == 1 else {}

    candidates: list[TopologyConfig] = []

    # 1. Monolithic shared variants (chunk size sweep)
    for chunk in (1024, 2048):
        candidates.append(
            TopologyConfig(
                name=f"monolithic_apc_chunk{chunk}",
                mode="monolithic",
                routing_policy="prefix_aware",
                num_gpus=n,
                chunked_prefill_tokens=chunk,
                max_num_batched_tokens=max(4096, chunk * 2),
                prefix_caching=True,
                l2_ram_offload=True,
            )
        )

    # 2. Disaggregated P/D candidates (when n >= 4)
    if n >= 4:
        p_half = n // 2
        candidates.append(
            TopologyConfig(
                name=f"disagg_pd_{p_half}p_{n - p_half}d",
                mode="disaggregated",
                routing_policy="prefix_aware",
                num_gpus=n,
                prefill_gpus=p_half,
                decode_gpus=n - p_half,
                chunked_prefill_tokens=4096,
                max_num_batched_tokens=4096,
                prefix_caching=True,
                l2_ram_offload=True,
            )
        )

    # 3. Fixed vs cost-aware borrowed pool splits (knapsack partition search)
    splits = sorted({max(1, n // 4), max(1, n // 2), max(1, (3 * n) // 4)})
    splits = [s for s in splits if 0 < s < n]
    for inter_g in splits:
        def_g = n - inter_g
        fixed_cfg = TopologyConfig(
            name=f"fixed_pools_{inter_g}i_{def_g}d",
            mode="workload_shaped",
            routing_policy="prefix_aware",
            num_gpus=n,
            pool_allocation={"interactive": inter_g, "deferrable": def_g},
            pool_workload_map=wmap,
            pool_regions=pool_regions,
            borrowing_policy="none",
            chunked_prefill_tokens=2048,
            max_num_batched_tokens=4096,
            prefix_caching=True,
            l2_ram_offload=True,
        )
        candidates.append(fixed_cfg)
        candidates.append(
            fixed_cfg.model_copy(
                update={
                    "name": f"cost_aware_borrow_{inter_g}i_{def_g}d",
                    "borrowing_policy": "cost_aware",
                    "borrow_targets": {"interactive": ["deferrable"]},
                    "borrow_queue_threshold_ms": borrow_queue_threshold_ms,
                    "borrow_itl_pressure_ratio": borrow_itl_pressure_ratio,
                    "borrow_min_savings_ms": borrow_min_savings_ms,
                    "lender_max_queue_ms": lender_max_queue_ms,
                    "lender_max_itl_ratio": lender_max_itl_ratio,
                }
            )
        )

    raw = [
        InferenceSimulator(hardware=hardware, topology=cfg).run_detailed(
            [r.model_copy(deep=True) for r in trace],
            closed_loop=closed_loop,
        )
        for cfg in candidates
    ]
    norm = normalize_sweep_window(raw)
    ceiling = compute_roofline_ceiling(hardware, trace)

    baseline_name = f"fixed_pools_{n // 2}i_{n - n // 2}d" if n >= 2 else norm[0].metrics.topology_name
    eff = score_against_ceiling(ceiling, norm, baseline_name=baseline_name)
    best = max(
        norm,
        key=lambda r: (
            r.turn_metrics.valid_turns_per_allocated_gpu_hr,
            -r.turn_metrics.p99_turn_latency_ms,
            -r.metrics.p99_ttft_ms,
        ),
    )

    return FleetOptimizationReport(
        hardware_name=hardware.name,
        calibration_source=hardware.coeffs.calibration_source,
        num_gpus=n,
        ceiling=ceiling,
        recommended_topology=best.metrics.topology_name,
        baseline_topology=baseline_name,
        efficiency_table=eff,
        results=norm,
    )
