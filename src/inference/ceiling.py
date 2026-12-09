"""Theoretical hardware roofline ceiling calculator (sybil-style ceiling-first framing)."""

from __future__ import annotations

import math
from pydantic import BaseModel

from inference.calibration import ATTN_QUAD_SCALE
from inference.schema import DetailedSimResult, HardwareProfile, TraceRequest


class RooflineCeiling(BaseModel):
    """Theoretical hardware capacity bounds derived strictly from HardwareProfile and trace shape."""

    hardware_name: str
    calibration_source: str
    num_gpus: int
    total_user_turns: int
    total_calls: int
    avg_input_tokens: float
    avg_output_tokens: float
    hbm_max_concurrent_seqs_per_gpu: int
    itl_sla_max_concurrent_seqs_per_gpu: int
    min_zero_cache_gpu_seconds: float
    min_full_cache_gpu_seconds: float
    theoretical_max_turns_per_gpu_hr_zero_cache: float
    theoretical_max_turns_per_gpu_hr_ideal_cache: float


class TopologyEfficiency(BaseModel):
    """Achieved fraction of theoretical roofline ceiling and recovered GPU-equivalents."""

    topology_name: str
    valid_turns_per_allocated_gpu_hr: float
    pct_of_ideal_cache_ceiling: float
    effective_gpus_needed_at_baseline_rate: float
    recovered_gpu_equivalents_vs_baseline: float


def compute_roofline_ceiling(
    hardware: HardwareProfile,
    trace: list[TraceRequest],
) -> RooflineCeiling:
    """Compute theoretical HBM, decode-ITL, and compute roofline bounds for a workload trace."""
    if not trace:
        raise ValueError("Cannot compute roofline ceiling on an empty trace.")

    coeffs = hardware.coeffs
    turns = {r.user_turn_id or r.request_id for r in trace}
    avg_isl = sum(r.input_tokens for r in trace) / len(trace)
    avg_osl = sum(r.output_tokens for r in trace) / len(trace)
    avg_seq_len = avg_isl + 0.5 * avg_osl

    # 1. HBM capacity concurrency bound per GPU
    blocks_per_seq = max(1, math.ceil((avg_isl + avg_osl) / hardware.block_size_tokens))
    hbm_max_seqs = max(1, hardware.l1_capacity_blocks // blocks_per_seq)

    # 2. Decode ITL bandwidth bound per GPU at tightest workload ITL SLA
    tight_itl_sla = min(r.itl_sla_ms for r in trace)
    per_seq_decode_ms = (
        coeffs.alpha_decode_ms_per_tok
        + avg_seq_len * hardware.kv_gb_per_token * coeffs.alpha_kv_ms_per_gb
    )
    itl_headroom_ms = max(0.1, tight_itl_sla - coeffs.alpha_0_ms)
    itl_max_seqs = max(1, int(itl_headroom_ms / max(per_seq_decode_ms, 1e-6)))

    # 3. Minimum GPU-seconds required (work-conservation lower bound ignoring arrivals/tool pauses)
    #    - Zero cache: full prefill + batched decode bandwidth at optimal concurrency
    #    - Ideal cache: only unique unseen blocks computed + batched decode bandwidth
    eff_batch = max(1, min(hbm_max_seqs, itl_max_seqs))
    decode_ms_per_tok_batched = (
        (coeffs.alpha_0_ms / eff_batch)
        + coeffs.alpha_decode_ms_per_tok
        + avg_seq_len * hardware.kv_gb_per_token * coeffs.alpha_kv_ms_per_gb
    )

    zero_cache_ms = 0.0
    ideal_cache_ms = 0.0
    seen_blocks: set[tuple[str, str, str]] = set()
    for r in trace:
        prefill_full = (
            r.input_tokens * coeffs.alpha_prefill_ms_per_tok
            + (r.input_tokens * r.input_tokens / ATTN_QUAD_SCALE) * coeffs.alpha_attn_quad_ms
        )
        decode_work = r.output_tokens * decode_ms_per_tok_batched
        zero_cache_ms += prefill_full + decode_work

        if r.prefix_block_hashes:
            new_blocks = 0
            for bh in r.prefix_block_hashes:
                key = (r.tenant_id, r.model_revision, bh)
                if key not in seen_blocks:
                    seen_blocks.add(key)
                    new_blocks += 1
            uncached_toks = min(r.input_tokens, max(1, new_blocks * hardware.block_size_tokens))
        else:
            uncached_toks = r.input_tokens
        prefill_ideal = (
            uncached_toks * coeffs.alpha_prefill_ms_per_tok
            + (uncached_toks * r.input_tokens / ATTN_QUAD_SCALE) * coeffs.alpha_attn_quad_ms
        )
        ideal_cache_ms += prefill_ideal + decode_work

    zero_cache_gpu_s = max(0.001, zero_cache_ms / 1000.0)
    ideal_cache_gpu_s = max(0.001, ideal_cache_ms / 1000.0)

    max_turns_zero = len(turns) / (zero_cache_gpu_s / 3600.0)
    max_turns_ideal = len(turns) / (ideal_cache_gpu_s / 3600.0)

    return RooflineCeiling(
        hardware_name=hardware.name,
        calibration_source=coeffs.calibration_source,
        num_gpus=hardware.num_gpus,
        total_user_turns=len(turns),
        total_calls=len(trace),
        avg_input_tokens=round(avg_isl, 1),
        avg_output_tokens=round(avg_osl, 1),
        hbm_max_concurrent_seqs_per_gpu=hbm_max_seqs,
        itl_sla_max_concurrent_seqs_per_gpu=itl_max_seqs,
        min_zero_cache_gpu_seconds=round(zero_cache_gpu_s, 3),
        min_full_cache_gpu_seconds=round(ideal_cache_gpu_s, 3),
        theoretical_max_turns_per_gpu_hr_zero_cache=round(max_turns_zero, 1),
        theoretical_max_turns_per_gpu_hr_ideal_cache=round(max_turns_ideal, 1),
    )


def score_against_ceiling(
    ceiling: RooflineCeiling,
    results: list[DetailedSimResult],
    baseline_name: str = "fixed_pools",
) -> list[TopologyEfficiency]:
    """Express each topology's valid turns/GPU-hr as % of roofline ceiling and GPU-equivalents recovered."""
    by_name = {r.metrics.topology_name: r for r in results}
    base_res = by_name.get(baseline_name, results[0])
    base_rate = max(1e-9, base_res.turn_metrics.valid_turns_per_allocated_gpu_hr)

    scored: list[TopologyEfficiency] = []
    for r in results:
        vt = r.turn_metrics.valid_turns_per_allocated_gpu_hr
        pct = (vt / max(1e-9, ceiling.theoretical_max_turns_per_gpu_hr_ideal_cache)) * 100.0
        # Equivalent GPUs baseline would need to deliver this topology's valid-turn throughput
        equiv_gpus = ceiling.num_gpus * (vt / base_rate)
        recovered = equiv_gpus - ceiling.num_gpus
        scored.append(
            TopologyEfficiency(
                topology_name=r.metrics.topology_name,
                valid_turns_per_allocated_gpu_hr=round(vt, 2),
                pct_of_ideal_cache_ceiling=round(pct, 2),
                effective_gpus_needed_at_baseline_rate=round(equiv_gpus, 2),
                recovered_gpu_equivalents_vs_baseline=round(recovered, 2),
            )
        )
    return scored
