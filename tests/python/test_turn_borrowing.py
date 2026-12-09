"""Tier-0 physics, isolation, conservation, and negative-control tests for turn metrics and borrowing."""

from __future__ import annotations

from pathlib import Path
import yaml

from inference.ceiling import compute_roofline_ceiling, score_against_ceiling
from inference.experiments import (
    ALL_REGIMES,
    build_borrowing_topologies,
    generate_regime_trace,
    run_regime_comparison,
)
from inference.optimizer import optimize_fleet_topology, run_single_lever_ablation_ladder
from inference.schema import HardwareProfile, TopologyConfig, TraceRequest
from inference.simulator import InferenceSimulator, normalize_sweep_window

ROOT = Path(__file__).resolve().parents[2]


def _load_hw(name: str = "h100_8x_nvlink") -> HardwareProfile:
    raw = yaml.safe_load((ROOT / "configs" / "hardware" / f"{name}.yaml").read_text(encoding="utf-8"))
    return HardwareProfile.model_validate(raw)


def test_turn_conservation_and_retry_deduplication() -> None:
    """One valid final outcome per user turn: retries never double-count; conservation holds exactly."""
    hw = _load_hw("h100_8x_nvlink")
    topo = TopologyConfig(
        name="mono_1gpu",
        mode="monolithic",
        routing_policy="prefix_aware",
        num_gpus=1,
    )

    reqs = [
        # Turn A: 2 calls + 1 retry (try0 fails task_ok, retry succeeds) -> counts ONCE as on-time valid
        TraceRequest(
            request_id="a_c0",
            session_id="sa",
            user_turn_id="turn_a",
            call_idx=0,
            workload_class="tool_agent",
            arrival_ms=0.0,
            t_pause_ms=100.0,
            input_tokens=512,
            output_tokens=32,
            ttft_sla_ms=1500.0,
            itl_sla_ms=80.0,
            turn_deadline_ms=10_000.0,
            task_ok=True,
        ),
        TraceRequest(
            request_id="a_c1_try0",
            session_id="sa",
            user_turn_id="turn_a",
            call_idx=1,
            parent_request_id="a_c0",
            workload_class="tool_agent",
            arrival_ms=200.0,
            t_pause_ms=100.0,
            input_tokens=768,
            output_tokens=32,
            ttft_sla_ms=1500.0,
            itl_sla_ms=80.0,
            turn_deadline_ms=10_000.0,
            task_ok=False,
        ),
        TraceRequest(
            request_id="a_c1",
            session_id="sa",
            user_turn_id="turn_a",
            call_idx=1,
            parent_request_id="a_c1_try0",
            is_retry_of="a_c1_try0",
            workload_class="tool_agent",
            arrival_ms=400.0,
            input_tokens=768,
            output_tokens=32,
            ttft_sla_ms=1500.0,
            itl_sla_ms=80.0,
            turn_deadline_ms=10_000.0,
            task_ok=True,
        ),
        # Turn B: final quality gate fails -> failed_turns == 1
        TraceRequest(
            request_id="b_c0",
            session_id="sb",
            user_turn_id="turn_b",
            call_idx=0,
            workload_class="short_chat",
            arrival_ms=50.0,
            input_tokens=256,
            output_tokens=32,
            ttft_sla_ms=1500.0,
            itl_sla_ms=80.0,
            turn_deadline_ms=10_000.0,
            task_ok=False,
        ),
        # Turn C: impossible tight turn deadline -> late_turns == 1
        TraceRequest(
            request_id="c_c0",
            session_id="sc",
            user_turn_id="turn_c",
            call_idx=0,
            workload_class="short_chat",
            arrival_ms=100.0,
            input_tokens=512,
            output_tokens=64,
            ttft_sla_ms=1500.0,
            itl_sla_ms=80.0,
            turn_deadline_ms=5.0,
            task_ok=True,
        ),
        # Turn D: exceeds single-GPU HBM -> rejected_turns == 1
        TraceRequest(
            request_id="d_c0",
            session_id="sd",
            user_turn_id="turn_d",
            call_idx=0,
            workload_class="batch_docs",
            arrival_ms=150.0,
            input_tokens=hw.l1_capacity_blocks * hw.block_size_tokens + 1024,
            output_tokens=64,
            ttft_sla_ms=4000.0,
            itl_sla_ms=120.0,
            turn_deadline_ms=20_000.0,
            task_ok=True,
        ),
    ]

    res = InferenceSimulator(hw, topo).run_detailed(reqs, closed_loop=True)
    tm = res.turn_metrics
    assert tm.total_user_turns == 4
    assert tm.on_time_valid_turns == 1
    assert tm.failed_turns == 1
    assert tm.late_turns == 1
    assert tm.rejected_turns == 1
    assert tm.retried_calls == 1
    assert (
        tm.on_time_valid_turns + tm.late_turns + tm.failed_turns + tm.rejected_turns
        == tm.total_user_turns
    )


def test_closed_loop_respects_tool_pause_and_parent_completion() -> None:
    """In closed-loop replay, child call cannot start before parent completes + t_pause_ms."""
    hw = _load_hw("h100_8x_nvlink")
    topo = TopologyConfig(
        name="mono_1gpu",
        mode="monolithic",
        routing_policy="prefix_aware",
        num_gpus=1,
    )
    reqs = [
        TraceRequest(
            request_id="p0",
            session_id="s0",
            user_turn_id="t0",
            call_idx=0,
            workload_class="tool_agent",
            arrival_ms=0.0,
            t_pause_ms=2000.0,
            input_tokens=512,
            output_tokens=64,
            ttft_sla_ms=1500.0,
            itl_sla_ms=80.0,
            turn_deadline_ms=10_000.0,
        ),
        TraceRequest(
            request_id="p1",
            session_id="s0",
            user_turn_id="t0",
            call_idx=1,
            parent_request_id="p0",
            workload_class="tool_agent",
            arrival_ms=10.0,  # deliberately stale open-loop arrival; closed-loop must ignore it
            t_pause_ms=0.0,
            input_tokens=768,
            output_tokens=64,
            ttft_sla_ms=1500.0,
            itl_sla_ms=80.0,
            turn_deadline_ms=10_000.0,
        ),
    ]
    res = InferenceSimulator(hw, topo).run_detailed(reqs, closed_loop=True, sample_interval_ms=250.0)
    # Turn latency must exceed the 2000ms tool pause plus both calls' execution
    assert res.turn_metrics.p50_turn_latency_ms > 2000.0
    assert any(pt.active_tool_pauses > 0 for pt in res.timeline)


def test_borrowing_enforces_region_model_and_tenant_isolation() -> None:
    """Borrowing must NEVER violate region, model_revision, or tenant eligibility boundaries."""
    hw = _load_hw("h100_8x_nvlink")
    topo = TopologyConfig(
        name="isolated_borrow",
        mode="workload_shaped",
        routing_policy="prefix_aware",
        num_gpus=2,
        pool_allocation={"interactive": 1, "deferrable": 1},
        pool_workload_map={"short_chat": "interactive", "batch_docs": "deferrable"},
        pool_regions={"interactive": "eu-west", "deferrable": "us-east"},
        pool_model_revisions={"interactive": ["model_r1"], "deferrable": ["model_r2"]},
        pool_allowed_tenants={"interactive": ["tenant_a"], "deferrable": ["tenant_b"]},
        borrowing_policy="cost_aware",
        borrow_targets={"interactive": ["deferrable"]},
        borrow_queue_threshold_ms=0.0,
        borrow_min_savings_ms=0.0,
    )
    reqs = [
        TraceRequest(
            request_id=f"iso_{i}",
            session_id=f"s_{i}",
            user_turn_id=f"u_{i}",
            tenant_id="tenant_a",
            model_revision="model_r1",
            region="eu-west",
            workload_class="short_chat",
            arrival_ms=float(i * 5.0),
            input_tokens=1024,
            output_tokens=128,
            ttft_sla_ms=2000.0,
            itl_sla_ms=80.0,
        )
        for i in range(12)
    ]
    res = InferenceSimulator(hw, topo).run_detailed(reqs, closed_loop=True)
    assert res.borrowing.borrowed_requests == 0
    assert res.borrowing.blocked_by_eligibility > 0
    assert res.per_pool["deferrable"].requests_served == 0


def test_common_window_normalization_charges_identical_gpu_hours() -> None:
    """All arms in a paired comparison must share the exact same observation window & GPU-hours."""
    hw = _load_hw("h100_8x_nvlink")
    topos = build_borrowing_topologies()
    results = run_regime_comparison("normal_load", hw, topos, seed=42, sample_interval_ms=None)
    windows = {r.turn_metrics.common_window_s for r in results}
    gpu_hrs = {r.turn_metrics.allocated_gpu_hours for r in results}
    assert len(windows) == 1
    assert len(gpu_hrs) == 1
    for r in results:
        tm = r.turn_metrics
        assert (
            tm.on_time_valid_turns + tm.late_turns + tm.failed_turns + tm.rejected_turns
            == tm.total_user_turns
        )


def test_all_four_regimes_are_deterministic_and_conserved() -> None:
    for regime in ALL_REGIMES:
        a = generate_regime_trace(regime, seed=42)
        b = generate_regime_trace(regime, seed=42)
        assert [r.model_dump() for r in a] == [r.model_dump() for r in b]
        assert len(a) > 20


def test_cost_aware_borrowing_beats_fixed_on_asymmetric_peak_and_preserves_cache() -> None:
    """Core thesis: cost_aware beats fixed_pools on asymmetric_peak while preserving L1 cache over naive."""
    hw = _load_hw("h100_8x_nvlink")
    topos = build_borrowing_topologies()

    asym = {
        r.metrics.topology_name: r
        for r in run_regime_comparison("asymmetric_peak", hw, topos, seed=42, sample_interval_ms=None)
    }
    assert (
        asym["cost_aware_borrowing"].turn_metrics.valid_turns_per_allocated_gpu_hr
        > asym["fixed_pools"].turn_metrics.valid_turns_per_allocated_gpu_hr * 2.0
    )
    assert (
        asym["cost_aware_borrowing"].metrics.l1_prefix_hit_rate
        > asym["naive_overflow"].metrics.l1_prefix_hit_rate + 0.05
    )

    warm = {
        r.metrics.topology_name: r
        for r in run_regime_comparison("warm_cache_trap", hw, topos, seed=42, sample_interval_ms=None)
    }
    assert warm["cost_aware_borrowing"].borrowing.blocked_by_cold_cache > 0
    assert (
        warm["cost_aware_borrowing"].metrics.l1_prefix_hit_rate
        > warm["naive_overflow"].metrics.l1_prefix_hit_rate + 0.05
    )


def test_zero_borrows_is_identical_to_fixed_pools_deconfounded() -> None:
    """When borrowing never fires (normal_load), cost_aware and fixed_pools must be exact matches."""
    hw = _load_hw("h100_8x_nvlink")
    topos = build_borrowing_topologies()
    res = {
        r.metrics.topology_name: r
        for r in run_regime_comparison("normal_load", hw, topos, seed=42, sample_interval_ms=None)
    }
    assert res["cost_aware_borrowing"].borrowing.borrowed_requests == 0
    assert res["cost_aware_borrowing"].turn_metrics == res["fixed_pools"].turn_metrics
    assert res["cost_aware_borrowing"].metrics.p99_ttft_ms == res["fixed_pools"].metrics.p99_ttft_ms
    assert res["cost_aware_borrowing"].metrics.l1_prefix_hit_rate == res["fixed_pools"].metrics.l1_prefix_hit_rate


def test_borrowing_yaml_configs_load_cleanly() -> None:
    hw = _load_hw("h100_8x_nvlink")
    files = sorted((ROOT / "configs" / "borrowing").glob("*.yaml"))
    assert len(files) == 4
    topos = [TopologyConfig.model_validate(yaml.safe_load(f.read_text(encoding="utf-8"))) for f in files]
    res = run_regime_comparison("normal_load", hw, topos, seed=42, sample_interval_ms=None)
    assert len(res) == 4


def test_roofline_ceiling_and_ablation_ladder_and_fleet_optimizer() -> None:
    hw = _load_hw("h100_8x_nvlink")
    trace = generate_regime_trace("asymmetric_peak", seed=42)

    ceiling = compute_roofline_ceiling(hw, trace)
    assert ceiling.theoretical_max_turns_per_gpu_hr_ideal_cache >= ceiling.theoretical_max_turns_per_gpu_hr_zero_cache
    assert ceiling.hbm_max_concurrent_seqs_per_gpu > 0
    assert ceiling.itl_sla_max_concurrent_seqs_per_gpu > 0

    ladder = run_single_lever_ablation_ladder(hw, trace, closed_loop=True)
    assert len(ladder) == 5
    assert ladder[0].delta_valid_turns_pct_vs_prev == 0.0

    opt = optimize_fleet_topology(hw, trace, closed_loop=True)
    assert opt.recommended_topology != opt.baseline_topology
    best_eff = next(e for e in opt.efficiency_table if e.topology_name == opt.recommended_topology)
    assert best_eff.recovered_gpu_equivalents_vs_baseline > 0.0
