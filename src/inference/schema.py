"""Typed Pydantic schemas for traces, hardware calibration, topologies, metrics, and guardrails."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, model_validator

WorkloadClass = Literal[
    "short_chat",
    "tool_agent",
    "batch_docs",
    "reasoning_heavy",
    "rl_group_rollouts",
]


class TraceRequest(BaseModel):
    """Privacy-safe inference request trace record (no raw prompt text)."""

    request_id: str
    session_id: str
    tenant_id: str = "tenant_default"
    model_revision: str = "model_r1"
    region: str = "default"
    group_id: str | None = None
    turn_idx: int = Field(default=0, ge=0)
    user_turn_id: str | None = None
    call_idx: int = Field(default=0, ge=0)
    parent_request_id: str | None = None
    is_retry_of: str | None = None
    workload_class: WorkloadClass
    arrival_ms: float = Field(ge=0.0)
    t_pause_ms: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(gt=0)
    output_tokens: int = Field(gt=0)
    prefix_block_hashes: list[str] = Field(default_factory=list)
    ttft_sla_ms: float = Field(gt=0.0)
    itl_sla_ms: float = Field(gt=0.0)
    turn_deadline_ms: float | None = Field(default=None, gt=0.0)
    task_ok: bool = True


class LatencyCoeffs(BaseModel):
    """Non-negative step-latency regression coefficients (NNLS calibrated or analytical prior)."""

    alpha_0_ms: float = Field(ge=0.0)
    alpha_prefill_ms_per_tok: float = Field(ge=0.0)
    alpha_attn_quad_ms: float = Field(ge=0.0)
    alpha_decode_ms_per_tok: float = Field(ge=0.0)
    alpha_kv_ms_per_gb: float = Field(ge=0.0)
    calibration_source: str = "analytical_prior_uncalibrated"


class HardwareProfile(BaseModel):
    """Cluster GPU memory, PCIe, interconnect, and latency-coefficient profile."""

    name: str
    description: str = ""
    gpu_model: str = "H100-SXM-80GB"
    num_gpus: int = Field(gt=0)
    kv_hbm_gb_per_gpu: float = Field(gt=0.0)
    host_ram_kv_gb_per_gpu: float = Field(ge=0.0)
    pcie_bw_gbps: float = Field(gt=0.0)
    interconnect_name: str
    interconnect_bw_gbps: float = Field(gt=0.0)
    transfer_handshake_ms: float = Field(ge=0.0)
    kv_gb_per_token: float = Field(gt=0.0)
    block_size_tokens: int = Field(default=64, gt=0)
    coeffs: LatencyCoeffs

    @property
    def l1_capacity_blocks(self) -> int:
        """Number of KV cache blocks that fit in per-GPU L1 HBM."""
        gb_per_block = self.block_size_tokens * self.kv_gb_per_token
        return max(1, int(self.kv_hbm_gb_per_gpu / gb_per_block))

    @property
    def l2_capacity_blocks(self) -> int:
        """Number of KV cache blocks that fit in per-GPU L2 Host RAM."""
        if self.host_ram_kv_gb_per_gpu <= 0.0:
            return 0
        gb_per_block = self.block_size_tokens * self.kv_gb_per_token
        return max(0, int(self.host_ram_kv_gb_per_gpu / gb_per_block))


class TopologyConfig(BaseModel):
    """Candidate serving cluster topology, batching, routing, and tiering configuration."""

    name: str
    description: str = ""
    mode: Literal["monolithic", "disaggregated", "workload_shaped"]
    routing_policy: Literal["round_robin", "least_loaded", "prefix_aware"]
    num_gpus: int = Field(gt=0)
    prefill_gpus: int = Field(default=0, ge=0)
    decode_gpus: int = Field(default=0, ge=0)
    pool_allocation: dict[str, int] = Field(default_factory=dict)
    pool_workload_map: dict[str, str] = Field(default_factory=dict)
    pool_regions: dict[str, str] = Field(default_factory=dict)
    pool_model_revisions: dict[str, list[str]] = Field(default_factory=dict)
    pool_allowed_tenants: dict[str, list[str]] = Field(default_factory=dict)
    borrowing_policy: Literal["none", "naive_overflow", "cost_aware"] = "none"
    borrow_targets: dict[str, list[str]] = Field(default_factory=dict)
    borrow_queue_threshold_ms: float = Field(default=250.0, ge=0.0)
    borrow_itl_pressure_ratio: float = Field(default=0.70, ge=0.0, le=2.0)
    borrow_min_savings_ms: float = Field(default=75.0, ge=0.0)
    lender_max_queue_ms: float = Field(default=150.0, ge=0.0)
    lender_max_waiting_reqs: int = Field(default=1, ge=0)
    lender_max_seq_util: float = Field(default=0.65, ge=0.0, le=1.0)
    lender_max_hbm_util: float = Field(default=0.75, ge=0.0, le=1.0)
    lender_max_itl_ratio: float = Field(default=0.75, ge=0.0, le=2.0)
    max_num_seqs: int = Field(default=64, gt=0)
    max_num_batched_tokens: int = Field(default=4096, gt=0)
    chunked_prefill_tokens: int = Field(default=2048, ge=0)
    prefix_caching: bool = True
    l2_ram_offload: bool = False
    prefix_weight: float = Field(default=0.65, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_mode_allocations(self) -> "TopologyConfig":
        if self.mode == "disaggregated":
            if self.prefill_gpus <= 0 or self.decode_gpus <= 0:
                raise ValueError("Disaggregated topology requires prefill_gpus > 0 and decode_gpus > 0.")
            if self.prefill_gpus + self.decode_gpus != self.num_gpus:
                raise ValueError("prefill_gpus + decode_gpus must equal num_gpus.")
        elif self.mode == "workload_shaped":
            if not self.pool_allocation or sum(self.pool_allocation.values()) != self.num_gpus:
                raise ValueError("workload_shaped pool_allocation must sum to num_gpus.")
            if any(v <= 0 for v in self.pool_allocation.values()):
                raise ValueError("All pool allocations must be positive integers.")
        return self


class SimMetrics(BaseModel):
    """Summary serving, SLA, goodput, and cache-efficiency metrics from a simulation run."""

    topology_name: str
    hardware_name: str
    calibration_source: str
    total_requests: int
    completed_requests: int
    oom_rejected_requests: int = 0
    sla_compliant_requests: int
    zero_score_failed_requests: int
    p50_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    p50_itl_ms: float
    p95_itl_ms: float
    p99_itl_ms: float
    p999_itl_ms: float = 0.0
    max_itl_ms: float = 0.0
    total_output_tokens: int
    sim_duration_s: float
    gpu_hours: float
    aggregate_tok_per_s: float
    goodput_tasks_per_gpu_hr: float
    goodput_tokens_per_gpu_hr: float
    l1_prefix_hit_rate: float
    l2_prefix_hit_rate: float
    avg_kv_transfer_ms: float
    peak_hbm_utilization: float
    cost_per_completed_task_gpu_s: float


class GuardrailReport(BaseModel):
    """Quality, completeness, logprob-drift, and determinism guardrail verdict."""

    passed: bool
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    zero_score_violations: int
    mean_logprob_kl: float
    max_logprob_abs_diff: float
    greedy_determinism_rate: float
    failure_reasons: list[str] = Field(default_factory=list)


class TurnMetrics(BaseModel):
    """User-turn-level capacity metrics charged over a common allocated fleet window."""

    total_user_turns: int
    on_time_valid_turns: int
    late_turns: int
    failed_turns: int
    rejected_turns: int
    retried_calls: int = 0
    common_window_s: float
    allocated_gpu_hours: float
    valid_turns_per_allocated_gpu_hr: float
    p50_turn_latency_ms: float
    p95_turn_latency_ms: float
    p99_turn_latency_ms: float
    avg_calls_per_turn: float
    request_vs_turn_inflation_ratio: float


class BorrowingMetrics(BaseModel):
    """Cross-pool borrowing decisions, guardrail blocks, and cache impact."""

    borrowing_policy: str
    borrow_attempts: int = 0
    borrowed_requests: int = 0
    blocked_by_eligibility: int = 0
    blocked_by_headroom: int = 0
    blocked_by_cold_cache: int = 0
    borrowed_l1_hit_rate: float = 0.0
    home_l1_hit_rate: float = 0.0


class PoolMetrics(BaseModel):
    """Per-pool queue depth, utilization, and latency summary."""

    pool_name: str
    num_gpus: int
    requests_served: int
    borrowed_in_requests: int
    peak_waiting_prefill: int
    p99_ttft_ms: float
    mean_busy_fraction: float


class TimelinePoint(BaseModel):
    """Fleet state snapshot for queue/occupancy/cache-churn visualization."""

    time_ms: float
    pool_waiting_reqs: dict[str, int]
    pool_active_reqs: dict[str, int]
    pool_busy_gpus: dict[str, int]
    cumulative_borrows: int
    cumulative_evictions: int
    active_tool_pauses: int


class DetailedSimResult(BaseModel):
    """Full simulation output combining legacy request metrics with turn, borrowing, and timeline data."""

    metrics: SimMetrics
    turn_metrics: TurnMetrics
    borrowing: BorrowingMetrics
    per_pool: dict[str, PoolMetrics]
    timeline: list[TimelinePoint] = Field(default_factory=list)
