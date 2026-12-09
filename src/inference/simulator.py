"""Discrete-event continuous-batching, KV-tiering, P/D disaggregation, and borrowing simulator."""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from inference.calibration import ATTN_QUAD_SCALE
from inference.kv_cache import BlockKVCache
from inference.schema import (
    BorrowingMetrics,
    DetailedSimResult,
    HardwareProfile,
    PoolMetrics,
    SimMetrics,
    TimelinePoint,
    TopologyConfig,
    TraceRequest,
    TurnMetrics,
)

WorkerRole = Literal["mono", "prefill", "decode"]

WORKLOAD_TO_POOL: dict[str, str] = {
    "tool_agent": "context_reuse",
    "rl_group_rollouts": "context_reuse",
    "short_chat": "low_latency",
    "reasoning_heavy": "low_latency",
    "batch_docs": "batch_throughput",
}


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return float(ordered[idx])


@dataclass
class _RequestState:
    req: TraceRequest
    prompt_keys: list[str]
    all_keys: list[str]
    remaining_prefill: int
    actual_arrival_ms: float = 0.0
    cached_context_tokens: int = 0
    decoded_so_far: int = 0
    reserved_blocks: int = 0
    prefill_admitted: bool = False
    decode_admitted: bool = False
    pending_pcie_ms: float = 0.0
    ttft_ms: float | None = None
    completed_ms: float | None = None
    itl_samples: list[float] = field(default_factory=list)
    home_pool: str = ""
    assigned_pool: str = ""
    was_borrowed: bool = False
    oom_rejected: bool = False
    eligibility_rejected: bool = False
    aborted_by_parent: bool = False
    l1_hit_blocks: int = 0
    prompt_block_count: int = 0
    came_from_tool_pause: bool = False


class _Worker:
    def __init__(
        self,
        worker_id: str,
        role: WorkerRole,
        pool_name: str,
        hw: HardwareProfile,
        topo: TopologyConfig,
    ) -> None:
        self.worker_id = worker_id
        self.role = role
        self.pool_name = pool_name
        self.hw = hw
        self.topo = topo
        self.cache = BlockKVCache(
            l1_capacity_blocks=hw.l1_capacity_blocks,
            l2_capacity_blocks=hw.l2_capacity_blocks,
            l2_ram_offload=topo.l2_ram_offload if topo.prefix_caching else False,
        )
        self.waiting_prefill: deque[_RequestState] = deque()
        self.active_prefill: list[_RequestState] = []
        self.waiting_decode: deque[_RequestState] = deque()
        self.active_decode: list[_RequestState] = []
        self.stepping: bool = False
        self.busy_until_ms: float = 0.0
        self.total_busy_ms: float = 0.0
        self.peak_waiting_prefill: int = 0
        self.requests_served: int = 0
        self.borrowed_in_requests: int = 0
        self.ttft_samples: list[float] = []

    def queued_and_active_tokens(self) -> int:
        waiting = sum(r.remaining_prefill for r in self.waiting_prefill) + sum(
            r.req.output_tokens for r in self.waiting_decode
        )
        active = sum(r.remaining_prefill for r in self.active_prefill) + sum(
            max(0, r.req.output_tokens - r.decoded_so_far) for r in self.active_decode
        )
        return waiting + active

    def active_count(self) -> int:
        return len(self.active_prefill) + len(self.active_decode)


class InferenceSimulator:
    """Calibrated discrete-event inference simulator with continuous batching, KV tiering, and borrowing."""

    def __init__(self, hardware: HardwareProfile, topology: TopologyConfig) -> None:
        self.hw = hardware
        self.topo = topology
        self.workers: list[_Worker] = []
        self.prefill_workers: list[_Worker] = []
        self.decode_workers: list[_Worker] = []
        self.pools: dict[str, list[_Worker]] = {}
        self._rr_cursors: dict[str, int] = {}
        self._init_workers()

    def _init_workers(self) -> None:
        if self.topo.mode == "monolithic":
            for i in range(self.topo.num_gpus):
                w = _Worker(f"gpu-{i}", "mono", "mono", self.hw, self.topo)
                self.workers.append(w)
            self.pools["mono"] = self.workers
        elif self.topo.mode == "disaggregated":
            for i in range(self.topo.prefill_gpus):
                w = _Worker(f"prefill-{i}", "prefill", "prefill", self.hw, self.topo)
                self.workers.append(w)
                self.prefill_workers.append(w)
            for j in range(self.topo.decode_gpus):
                w = _Worker(f"decode-{j}", "decode", "decode", self.hw, self.topo)
                self.workers.append(w)
                self.decode_workers.append(w)
            self.pools["prefill"] = self.prefill_workers
            self.pools["decode"] = self.decode_workers
        elif self.topo.mode == "workload_shaped":
            idx = 0
            for pool_name, count in self.topo.pool_allocation.items():
                pool_list: list[_Worker] = []
                for _ in range(count):
                    w = _Worker(f"{pool_name}-{idx}", "mono", pool_name, self.hw, self.topo)
                    self.workers.append(w)
                    pool_list.append(w)
                    idx += 1
                self.pools[pool_name] = pool_list

    def _build_keys(self, req: TraceRequest) -> tuple[list[str], list[str]]:
        if self.topo.prefix_caching and req.prefix_block_hashes:
            prompt_keys = list(req.prefix_block_hashes)
        else:
            n_prompt_blocks = max(1, math.ceil(req.input_tokens / self.hw.block_size_tokens))
            prompt_keys = [f"nocache:{req.request_id}:p:{i}" for i in range(n_prompt_blocks)]

        n_out_blocks = max(1, math.ceil(req.output_tokens / self.hw.block_size_tokens))
        out_keys = [f"out:{req.request_id}:d:{i}" for i in range(n_out_blocks)]
        return prompt_keys, prompt_keys + out_keys

    def _pool_is_eligible(self, pool_name: str, req: TraceRequest) -> bool:
        """Enforce region, model_revision, and tenant isolation rules for a pool."""
        pool_region = self.topo.pool_regions.get(pool_name, "default")
        if pool_region != req.region:
            return False
        allowed_models = self.topo.pool_model_revisions.get(pool_name)
        if allowed_models and req.model_revision not in allowed_models:
            return False
        allowed_tenants = self.topo.pool_allowed_tenants.get(pool_name)
        if allowed_tenants and req.tenant_id not in allowed_tenants:
            return False
        return True

    def _eligible_pool(self, req: TraceRequest) -> tuple[str, list[_Worker]]:
        if self.topo.mode == "monolithic":
            return "mono", self.pools["mono"]
        if self.topo.mode == "disaggregated":
            return "prefill", self.pools["prefill"]
        target_pool = self.topo.pool_workload_map.get(
            req.workload_class,
            WORKLOAD_TO_POOL.get(req.workload_class, "low_latency"),
        )
        if target_pool in self.pools:
            return target_pool, self.pools[target_pool]
        fallback_name = max(self.pools, key=lambda k: len(self.pools[k]))
        return fallback_name, self.pools[fallback_name]

    def _select_worker(
        self,
        pool_key: str,
        candidates: list[_Worker],
        req: TraceRequest,
        prompt_keys: list[str],
        now_ms: float,
    ) -> _Worker:
        if self.topo.routing_policy == "round_robin":
            cursor = self._rr_cursors.get(pool_key, 0)
            chosen = candidates[cursor % len(candidates)]
            self._rr_cursors[pool_key] = cursor + 1
            return chosen

        if self.topo.routing_policy == "least_loaded" or not self.topo.prefix_caching:
            return min(candidates, key=lambda w: (w.queued_and_active_tokens(), w.worker_id))

        coeffs = self.hw.coeffs
        pw = self.topo.prefix_weight

        def _estimated_cost_ms(w: _Worker) -> tuple[float, str]:
            rem_step_ms = max(0.0, w.busy_until_ms - now_ms)
            queued_prefill_toks = sum(r.remaining_prefill for r in w.waiting_prefill) + sum(
                r.remaining_prefill for r in w.active_prefill
            )
            est_queue_ms = rem_step_ms + queued_prefill_toks * coeffs.alpha_prefill_ms_per_tok
            decode_step_cost = sum(
                coeffs.alpha_decode_ms_per_tok
                + (r.req.input_tokens + r.decoded_so_far)
                * self.hw.kv_gb_per_token
                * coeffs.alpha_kv_ms_per_gb
                for r in w.active_decode
            )
            decode_wait_penalty = (1.0 - pw) * decode_step_cost * 8.0 + len(w.waiting_decode) * 25.0

            l1_hits, l2_hits = w.cache.lookup_prefix(req.tenant_id, req.model_revision, prompt_keys)
            cached_toks = min(req.input_tokens - 1, (l1_hits + l2_hits) * self.hw.block_size_tokens)
            uncached_toks = max(1, req.input_tokens - cached_toks)
            est_own_prefill_ms = (
                uncached_toks * coeffs.alpha_prefill_ms_per_tok
                + (uncached_toks * req.input_tokens / ATTN_QUAD_SCALE) * coeffs.alpha_attn_quad_ms
            )
            est_pcie_ms = (
                (l2_hits * self.hw.block_size_tokens * self.hw.kv_gb_per_token)
                / self.hw.pcie_bw_gbps
            ) * 1000.0
            total_cost = est_queue_ms + decode_wait_penalty + est_own_prefill_ms + est_pcie_ms
            return (total_cost, w.worker_id)

        return min(candidates, key=_estimated_cost_ms)

    def _effective_worker_itl_sla(self, w: _Worker, req: TraceRequest) -> float:
        """Tightest ITL SLA across the incoming request and all currently active/waiting sequences on w."""
        slas = [req.itl_sla_ms]
        for r in w.active_decode:
            slas.append(r.req.itl_sla_ms)
        for r in w.active_prefill:
            slas.append(r.req.itl_sla_ms)
        for r in w.waiting_prefill:
            slas.append(r.req.itl_sla_ms)
        return min(slas)

    def _estimate_worker_borrowing_cost(
        self,
        w: _Worker,
        req: TraceRequest,
        prompt_keys: list[str],
        all_keys: list[str],
        now_ms: float,
    ) -> tuple[float, float, float, float, float]:
        """Estimate (sla_score_ms, queue_wait_ms, est_itl_ms, own_prefill_ms, eff_itl_sla) using arrival-observable state only."""
        coeffs = self.hw.coeffs
        rem_step_ms = max(0.0, w.busy_until_ms - now_ms)
        active_kv_gb = sum(
            (r.req.input_tokens + r.decoded_so_far) * self.hw.kv_gb_per_token
            for r in w.active_decode
        ) + sum(
            r.req.input_tokens * self.hw.kv_gb_per_token
            for r in w.active_prefill
        ) + sum(
            r.req.input_tokens * self.hw.kv_gb_per_token
            for r in w.waiting_prefill
        )
        projected_decode_seqs = len(w.active_decode) + len(w.active_prefill) + len(w.waiting_prefill) + 1
        projected_kv_gb = active_kv_gb + req.input_tokens * self.hw.kv_gb_per_token
        est_itl_ms = (
            coeffs.alpha_0_ms
            + coeffs.alpha_decode_ms_per_tok * projected_decode_seqs
            + coeffs.alpha_kv_ms_per_gb * projected_kv_gb
        )

        decode_step_cost = sum(
            coeffs.alpha_decode_ms_per_tok
            + (r.req.input_tokens + r.decoded_so_far)
            * self.hw.kv_gb_per_token
            * coeffs.alpha_kv_ms_per_gb
            for r in w.active_decode
        )
        per_step_overhead = coeffs.alpha_0_ms + decode_step_cost

        queued_prefill_toks = sum(r.remaining_prefill for r in w.waiting_prefill) + sum(
            r.remaining_prefill for r in w.active_prefill
        )
        chunk_cap = (
            self.topo.chunked_prefill_tokens
            if self.topo.chunked_prefill_tokens > 0
            else max(1, self.topo.max_num_batched_tokens)
        )
        est_prefill_steps = math.ceil(queued_prefill_toks / chunk_cap) if queued_prefill_toks > 0 else 0
        est_queue_ms = (
            rem_step_ms
            + queued_prefill_toks * coeffs.alpha_prefill_ms_per_tok
            + est_prefill_steps * per_step_overhead
        )

        # Model HBM or max_num_seqs admission stall using arrival-observable prompt blocks only
        reserve_blocks = len(set(prompt_keys))
        hbm_blocked = not w.cache.can_reserve_uncomputed(reserve_blocks)
        seq_blocked = (w.active_count() + len(w.waiting_prefill)) >= self.topo.max_num_seqs
        if (hbm_blocked or seq_blocked) and w.active_decode:
            est_queue_ms += 32.0 * per_step_overhead

        if self.topo.prefix_caching:
            l1_hits, l2_hits = w.cache.lookup_prefix(req.tenant_id, req.model_revision, prompt_keys)
        else:
            l1_hits, l2_hits = 0, 0

        cached_toks = min(req.input_tokens - 1, (l1_hits + l2_hits) * self.hw.block_size_tokens)
        uncached_toks = max(1, req.input_tokens - cached_toks)
        own_chunks = math.ceil(uncached_toks / chunk_cap)
        own_prefill_compute_ms = (
            uncached_toks * coeffs.alpha_prefill_ms_per_tok
            + (uncached_toks * req.input_tokens / ATTN_QUAD_SCALE) * coeffs.alpha_attn_quad_ms
        )
        est_own_prefill_ms = own_prefill_compute_ms + own_chunks * per_step_overhead
        est_pcie_ms = (
            (l2_hits * self.hw.block_size_tokens * self.hw.kv_gb_per_token)
            / self.hw.pcie_bw_gbps
        ) * 1000.0
        own_cost_ms = est_own_prefill_ms + est_pcie_ms

        eff_itl_sla = self._effective_worker_itl_sla(w, req)
        itl_budget_ms = self.topo.borrow_itl_pressure_ratio * eff_itl_sla
        itl_excess_penalty_ms = 64.0 * max(0.0, est_itl_ms - itl_budget_ms)

        # Prefill-on-decode interference externality: placing an uncached prefill onto a GPU
        # that is actively decoding N_dec sequences stalls every active decode step by a chunk.
        n_active_dec = len(w.active_decode)
        single_chunk_ms = own_prefill_compute_ms / max(1, own_chunks)
        chunk_step_ms = est_itl_ms + single_chunk_ms
        interference_excess_ms = max(0.0, chunk_step_ms - eff_itl_sla)
        prefill_interference_ms = n_active_dec * interference_excess_ms

        sla_score_ms = est_queue_ms + own_cost_ms + itl_excess_penalty_ms + prefill_interference_ms
        return (sla_score_ms, est_queue_ms, est_itl_ms, own_cost_ms, eff_itl_sla)

    def _lender_has_headroom(
        self,
        w: _Worker,
        est_queue_ms: float,
        est_itl_ms: float,
        eff_itl_sla: float,
    ) -> bool:
        if len(w.waiting_prefill) > self.topo.lender_max_waiting_reqs:
            return False
        if est_queue_ms > self.topo.lender_max_queue_ms:
            return False
        if est_itl_ms > self.topo.lender_max_itl_ratio * eff_itl_sla:
            return False
        seq_util = w.active_count() / max(1, self.topo.max_num_seqs)
        if seq_util > self.topo.lender_max_seq_util:
            return False
        if w.cache.reserved_hbm_utilization > self.topo.lender_max_hbm_util:
            return False
        return True

    def _select_worker_with_borrowing(
        self,
        primary_pool: str,
        primary_candidates: list[_Worker],
        req: TraceRequest,
        prompt_keys: list[str],
        all_keys: list[str],
        now_ms: float,
        borrow_stats: dict[str, int],
    ) -> tuple[_Worker, bool]:
        """Select a worker in primary_pool or spill to an eligible lending pool when policy permits."""
        primary_worker = self._select_worker(primary_pool, primary_candidates, req, prompt_keys, now_ms)
        if self.topo.mode != "workload_shaped" or self.topo.borrowing_policy == "none":
            return primary_worker, False

        target_pools = self.topo.borrow_targets.get(primary_pool, [])
        if not target_pools:
            return primary_worker, False

        # Keep intra-pool primary worker selection IDENTICAL to fixed_pools so cross-pool
        # borrowing is cleanly de-confounded (0 borrows => byte-identical to fixed_pools).
        chosen_primary = primary_worker
        (primary_score_ms, primary_queue_ms, primary_itl_ms, primary_own_ms, primary_eff_sla) = (
            self._estimate_worker_borrowing_cost(
                chosen_primary, req, prompt_keys, all_keys, now_ms
            )
        )

        eligible_lender_workers: list[_Worker] = []
        eligibility_blocked_here = 0
        for lp in target_pools:
            if lp not in self.pools:
                continue
            if not self._pool_is_eligible(lp, req):
                eligibility_blocked_here += 1
                continue
            eligible_lender_workers.extend(self.pools[lp])

        queue_pressure = primary_queue_ms >= self.topo.borrow_queue_threshold_ms
        itl_pressure = (
            self.topo.borrow_itl_pressure_ratio > 0.0
            and primary_itl_ms >= self.topo.borrow_itl_pressure_ratio * primary_eff_sla
        )
        # Interference pressure: home worker has active decodes AND incoming prefill would stall them past SLA
        interference_pressure = (
            len(chosen_primary.active_decode) >= 2
            and (primary_score_ms - primary_queue_ms - primary_own_ms) >= self.topo.borrow_min_savings_ms
        )

        # Sticky warm-lender affinity: if a prior call of this turn was borrowed and left a warm KV prefix
        # on an eligible lender that is meaningfully warmer than home, consider continuing on that lender.
        warm_lender_stickiness = False
        if (
            self.topo.borrowing_policy == "cost_aware"
            and self.topo.prefix_caching
            and eligible_lender_workers
        ):
            p_l1, _ = chosen_primary.cache.lookup_prefix(req.tenant_id, req.model_revision, prompt_keys)
            best_lender_l1 = max(
                (lw.cache.lookup_prefix(req.tenant_id, req.model_revision, prompt_keys)[0] for lw in eligible_lender_workers),
                default=0,
            )
            if best_lender_l1 > p_l1 + 16:
                warm_lender_stickiness = True

        if not (queue_pressure or itl_pressure or interference_pressure or warm_lender_stickiness):
            return chosen_primary, False

        borrow_stats["borrow_attempts"] += 1
        borrow_stats["blocked_by_eligibility"] += eligibility_blocked_here

        if not eligible_lender_workers:
            return chosen_primary, False

        if self.topo.borrowing_policy == "naive_overflow":
            lender_worker = min(
                eligible_lender_workers,
                key=lambda w: (w.queued_and_active_tokens(), w.worker_id),
            )
            borrow_stats["borrowed_requests"] += 1
            return lender_worker, True

        # cost_aware policy: enforce pool-wide + per-GPU lender headroom AND savings > cold-cache + margin
        headroom_candidates: list[tuple[float, str, _Worker]] = []
        pool_waiting_counts = {
            lp: sum(len(w.waiting_prefill) for w in self.pools[lp])
            for lp in target_pools
            if lp in self.pools
        }
        for lw in eligible_lender_workers:
            if pool_waiting_counts.get(lw.pool_name, 0) > self.topo.lender_max_waiting_reqs:
                continue
            lw_score_ms, lw_queue_ms, lw_itl_ms, _, lw_eff_sla = self._estimate_worker_borrowing_cost(
                lw, req, prompt_keys, all_keys, now_ms
            )
            if self._lender_has_headroom(lw, lw_queue_ms, lw_itl_ms, lw_eff_sla):
                headroom_candidates.append((lw_score_ms, lw.worker_id, lw))

        if not headroom_candidates:
            borrow_stats["blocked_by_headroom"] += 1
            return chosen_primary, False

        headroom_candidates.sort(key=lambda item: (item[0], item[1]))
        best_lender_score_ms, _, best_lender = headroom_candidates[0]

        if primary_score_ms > best_lender_score_ms + self.topo.borrow_min_savings_ms:
            borrow_stats["borrowed_requests"] += 1
            return best_lender, True

        borrow_stats["blocked_by_cold_cache"] += 1
        return chosen_primary, False

    def run(self, trace: list[TraceRequest]) -> SimMetrics:
        """Replay a trace deterministically across the configured topology and hardware."""
        return self.run_detailed(trace).metrics

    def run_detailed(
        self,
        trace: list[TraceRequest],
        *,
        observation_window_s: float | None = None,
        enforce_window_cutoff: bool = False,
        closed_loop: bool = False,
        sample_interval_ms: float | None = None,
    ) -> DetailedSimResult:
        """Replay a trace and return request metrics, user-turn metrics, borrowing telemetry, and timeline."""
        requests = sorted(trace, key=lambda r: (r.arrival_ms, r.request_id))
        if not requests:
            raise ValueError("Cannot simulate an empty trace.")

        event_heap: list[tuple[float, int, str, object]] = []
        seq_counter = 0

        def push_event(at_ms: float, kind: str, payload: object) -> None:
            nonlocal seq_counter
            heapq.heappush(event_heap, (at_ms, seq_counter, kind, payload))
            seq_counter += 1

        states_by_id: dict[str, _RequestState] = {}
        children_by_parent: dict[str, list[_RequestState]] = {}
        oom_rejected = 0
        total_prompt_blocks_checked = 0
        total_l1_hit_blocks = 0
        total_l2_hit_blocks = 0
        kv_transfers_ms: list[float] = []
        borrow_stats: dict[str, int] = {
            "borrow_attempts": 0,
            "borrowed_requests": 0,
            "blocked_by_eligibility": 0,
            "blocked_by_headroom": 0,
            "blocked_by_cold_cache": 0,
        }
        active_tool_pauses = 0
        timeline: list[TimelinePoint] = []
        min_arrival = min(r.arrival_ms for r in requests)
        next_sample_ms: float | None = min_arrival if (sample_interval_ms and sample_interval_ms > 0) else None

        for req in requests:
            prompt_keys, all_keys = self._build_keys(req)
            st = _RequestState(
                req=req,
                prompt_keys=prompt_keys,
                all_keys=all_keys,
                remaining_prefill=req.input_tokens,
                actual_arrival_ms=req.arrival_ms,
            )
            states_by_id[req.request_id] = st

        if closed_loop:
            for st in states_by_id.values():
                pid = st.req.parent_request_id
                if pid and pid != st.req.request_id and pid in states_by_id:
                    children_by_parent.setdefault(pid, []).append(st)
                else:
                    push_event(st.actual_arrival_ms, "ARRIVE", st)
        else:
            for req in requests:
                st = states_by_id[req.request_id]
                push_event(st.actual_arrival_ms, "ARRIVE", st)

        def record_samples_up_to(target_ms: float) -> None:
            nonlocal next_sample_ms
            if next_sample_ms is None or sample_interval_ms is None:
                return
            while next_sample_ms <= target_ms:
                pool_waiting: dict[str, int] = {}
                pool_active: dict[str, int] = {}
                pool_busy: dict[str, int] = {}
                total_evictions = 0
                for pname, plist in self.pools.items():
                    pool_waiting[pname] = sum(len(w.waiting_prefill) + len(w.waiting_decode) for w in plist)
                    pool_active[pname] = sum(w.active_count() for w in plist)
                    pool_busy[pname] = sum(1 for w in plist if w.stepping)
                    total_evictions += sum(w.cache.l1_evictions for w in plist)
                timeline.append(
                    TimelinePoint(
                        time_ms=round(next_sample_ms, 2),
                        pool_waiting_reqs=pool_waiting,
                        pool_active_reqs=pool_active,
                        pool_busy_gpus=pool_busy,
                        cumulative_borrows=borrow_stats["borrowed_requests"],
                        cumulative_evictions=total_evictions,
                        active_tool_pauses=active_tool_pauses,
                    )
                )
                next_sample_ms += sample_interval_ms

        def abort_descendants(parent_id: str) -> None:
            for child in children_by_parent.get(parent_id, []):
                child.aborted_by_parent = True
                abort_descendants(child.req.request_id)

        def release_children(parent_st: _RequestState, done_ms: float) -> None:
            nonlocal active_tool_pauses
            if not closed_loop:
                return
            for child in children_by_parent.get(parent_st.req.request_id, []):
                pause_ms = parent_st.req.t_pause_ms
                child.actual_arrival_ms = done_ms + pause_ms
                if pause_ms > 0:
                    active_tool_pauses += 1
                    child.came_from_tool_pause = True
                push_event(child.actual_arrival_ms, "ARRIVE", child)

        def start_worker_step(w: _Worker, now_ms: float) -> None:
            nonlocal oom_rejected, total_prompt_blocks_checked, total_l1_hit_blocks, total_l2_hit_blocks

            # Admit waiting prefill requests by reserving uncomputed HBM capacity without exposing blocks early
            while w.waiting_prefill and w.active_count() < self.topo.max_num_seqs:
                cand = w.waiting_prefill[0]
                reserve_count = len(set(cand.prompt_keys if w.role == "prefill" else cand.all_keys))
                if not w.cache.can_reserve_uncomputed(reserve_count):
                    if w.active_count() == 0:
                        w.waiting_prefill.popleft()
                        cand.oom_rejected = True
                        oom_rejected += 1
                        abort_descendants(cand.req.request_id)
                        continue
                    break

                w.waiting_prefill.popleft()
                if self.topo.prefix_caching:
                    l1_hits, l2_hits = w.cache.lookup_prefix(
                        cand.req.tenant_id, cand.req.model_revision, cand.prompt_keys
                    )
                else:
                    l1_hits, l2_hits = 0, 0

                total_prompt_blocks_checked += len(cand.prompt_keys)
                total_l1_hit_blocks += l1_hits
                total_l2_hit_blocks += l2_hits
                cand.l1_hit_blocks = l1_hits
                cand.prompt_block_count = len(cand.prompt_keys)

                cached_tokens = min(
                    cand.req.input_tokens - 1,
                    (l1_hits + l2_hits) * self.hw.block_size_tokens,
                )
                cand.cached_context_tokens = cached_tokens
                cand.remaining_prefill = max(1, cand.req.input_tokens - cached_tokens)
                cand.pending_pcie_ms = (
                    (l2_hits * self.hw.block_size_tokens * self.hw.kv_gb_per_token)
                    / self.hw.pcie_bw_gbps
                ) * 1000.0
                cand.reserved_blocks = reserve_count
                cand.prefill_admitted = True
                w.cache.reserve_uncomputed(reserve_count)
                w.active_prefill.append(cand)

            # Admit waiting decode requests (only in disaggregated decode role)
            while w.waiting_decode and w.active_count() < self.topo.max_num_seqs:
                cand = w.waiting_decode[0]
                if not w.cache.available_l1_capacity_for_pinning(
                    cand.req.tenant_id, cand.req.model_revision, cand.all_keys
                ):
                    if w.active_count() == 0:
                        w.waiting_decode.popleft()
                        cand.oom_rejected = True
                        oom_rejected += 1
                        abort_descendants(cand.req.request_id)
                        continue
                    break
                w.waiting_decode.popleft()
                cand.decode_admitted = True
                w.cache.pin_and_insert(cand.req.tenant_id, cand.req.model_revision, cand.all_keys)
                w.active_decode.append(cand)

            if not w.active_prefill and not w.active_decode:
                w.stepping = False
                return

            decode_tokens_step = len(w.active_decode)
            kv_read_gb = 0.0
            for d_st in w.active_decode:
                seq_len = d_st.req.input_tokens + d_st.decoded_so_far
                kv_read_gb += seq_len * self.hw.kv_gb_per_token

            prefill_tokens_step = 0
            attn_quad_work = 0.0
            pcie_ms_step = 0.0
            prefill_allocs: list[tuple[_RequestState, int]] = []

            if self.topo.chunked_prefill_tokens == 0:
                for p_st in w.active_prefill:
                    chunk = p_st.remaining_prefill
                    ctx = p_st.cached_context_tokens + chunk
                    prefill_tokens_step += chunk
                    attn_quad_work += (chunk * ctx) / ATTN_QUAD_SCALE
                    pcie_ms_step += p_st.pending_pcie_ms
                    p_st.pending_pcie_ms = 0.0
                    prefill_allocs.append((p_st, chunk))
            else:
                budget = max(
                    1,
                    min(
                        self.topo.chunked_prefill_tokens,
                        self.topo.max_num_batched_tokens - decode_tokens_step,
                    ),
                )
                for p_st in w.active_prefill:
                    if budget <= 0:
                        break
                    chunk = min(p_st.remaining_prefill, budget)
                    ctx = p_st.cached_context_tokens + chunk
                    prefill_tokens_step += chunk
                    attn_quad_work += (chunk * ctx) / ATTN_QUAD_SCALE
                    pcie_ms_step += p_st.pending_pcie_ms
                    p_st.pending_pcie_ms = 0.0
                    prefill_allocs.append((p_st, chunk))
                    budget -= chunk

            coeffs = self.hw.coeffs
            step_ms = (
                coeffs.alpha_0_ms
                + coeffs.alpha_prefill_ms_per_tok * prefill_tokens_step
                + coeffs.alpha_attn_quad_ms * attn_quad_work
                + coeffs.alpha_decode_ms_per_tok * decode_tokens_step
                + coeffs.alpha_kv_ms_per_gb * kv_read_gb
                + pcie_ms_step
            )
            step_end_ms = now_ms + step_ms
            w.stepping = True
            w.busy_until_ms = step_end_ms
            w.total_busy_ms += step_ms
            push_event(step_end_ms, "STEP_DONE", (w, prefill_allocs, list(w.active_decode), step_ms))

        while event_heap:
            now_ms, _, kind, payload = heapq.heappop(event_heap)
            record_samples_up_to(now_ms)

            if kind == "ARRIVE":
                st: _RequestState = payload  # type: ignore[assignment]
                if st.came_from_tool_pause:
                    active_tool_pauses = max(0, active_tool_pauses - 1)
                    st.came_from_tool_pause = False

                if len(set(st.all_keys)) > self.hw.l1_capacity_blocks:
                    st.oom_rejected = True
                    oom_rejected += 1
                    abort_descendants(st.req.request_id)
                    continue

                pool_key, candidates = self._eligible_pool(st.req)
                st.home_pool = pool_key

                # Enforce primary pool eligibility when pool constraints are explicitly configured
                if (
                    self.topo.pool_regions
                    or self.topo.pool_model_revisions
                    or self.topo.pool_allowed_tenants
                ) and not self._pool_is_eligible(pool_key, st.req):
                    st.eligibility_rejected = True
                    borrow_stats["blocked_by_eligibility"] += 1
                    abort_descendants(st.req.request_id)
                    continue

                worker, was_borrowed = self._select_worker_with_borrowing(
                    pool_key, candidates, st.req, st.prompt_keys, st.all_keys, now_ms, borrow_stats
                )
                st.assigned_pool = worker.pool_name
                st.was_borrowed = was_borrowed
                worker.requests_served += 1
                if was_borrowed:
                    worker.borrowed_in_requests += 1

                worker.waiting_prefill.append(st)
                if len(worker.waiting_prefill) > worker.peak_waiting_prefill:
                    worker.peak_waiting_prefill = len(worker.waiting_prefill)
                if not worker.stepping:
                    start_worker_step(worker, now_ms)

            elif kind == "KV_TRANSFER_DONE":
                d_worker, st = payload  # type: ignore[misc]
                d_worker.waiting_decode.append(st)
                if not d_worker.stepping:
                    start_worker_step(d_worker, now_ms)

            elif kind == "STEP_DONE":
                w, prefill_allocs, decoded_list, step_ms = payload  # type: ignore[misc]

                next_active_decode: list[_RequestState] = []
                decoded_set = set(id(s) for s in decoded_list)
                for d_st in w.active_decode:
                    if id(d_st) not in decoded_set:
                        next_active_decode.append(d_st)
                        continue
                    if d_st.ttft_ms is None:
                        d_st.ttft_ms = now_ms - d_st.actual_arrival_ms
                        w.ttft_samples.append(d_st.ttft_ms)
                    else:
                        d_st.itl_samples.append(step_ms)
                    d_st.decoded_so_far += 1
                    if d_st.decoded_so_far >= d_st.req.output_tokens:
                        d_st.completed_ms = now_ms
                        w.cache.unpin(d_st.req.tenant_id, d_st.req.model_revision, d_st.all_keys)
                        release_children(d_st, now_ms)
                    else:
                        next_active_decode.append(d_st)
                w.active_decode = next_active_decode

                still_prefilling: list[_RequestState] = []
                alloc_map = {id(s): chunk for s, chunk in prefill_allocs}
                for p_st in w.active_prefill:
                    chunk = alloc_map.get(id(p_st), 0)
                    p_st.remaining_prefill -= chunk
                    p_st.cached_context_tokens += chunk
                    if p_st.remaining_prefill > 0:
                        still_prefilling.append(p_st)
                        continue

                    w.cache.release_uncomputed(p_st.reserved_blocks)
                    p_st.reserved_blocks = 0

                    if w.role == "prefill":
                        # Prefill complete: insert computed prompt blocks into prefill cache and unpin
                        w.cache.pin_and_insert(
                            p_st.req.tenant_id, p_st.req.model_revision, p_st.prompt_keys
                        )
                        w.cache.unpin(
                            p_st.req.tenant_id, p_st.req.model_revision, p_st.prompt_keys
                        )
                        d_worker = self._select_worker(
                            "decode", self.decode_workers, p_st.req, p_st.prompt_keys, now_ms
                        )
                        if self.topo.prefix_caching:
                            d_l1, _ = d_worker.cache.lookup_prefix(
                                p_st.req.tenant_id, p_st.req.model_revision, p_st.prompt_keys
                            )
                        else:
                            d_l1 = 0
                        transfer_tokens = max(
                            self.hw.block_size_tokens,
                            p_st.req.input_tokens - d_l1 * self.hw.block_size_tokens,
                        )
                        transfer_ms = (
                            self.hw.transfer_handshake_ms
                            + ((transfer_tokens * self.hw.kv_gb_per_token) / self.hw.interconnect_bw_gbps)
                            * 1000.0
                        )
                        kv_transfers_ms.append(transfer_ms)
                        push_event(now_ms + transfer_ms, "KV_TRANSFER_DONE", (d_worker, p_st))
                    else:
                        # Monolithic / workload_shaped: pin computed blocks on entry to decode
                        w.cache.pin_and_insert(
                            p_st.req.tenant_id, p_st.req.model_revision, p_st.all_keys
                        )
                        p_st.ttft_ms = now_ms - p_st.actual_arrival_ms
                        w.ttft_samples.append(p_st.ttft_ms)
                        p_st.decoded_so_far = 1
                        if p_st.decoded_so_far >= p_st.req.output_tokens:
                            p_st.completed_ms = now_ms
                            w.cache.unpin(
                                p_st.req.tenant_id, p_st.req.model_revision, p_st.all_keys
                            )
                            release_children(p_st, now_ms)
                        else:
                            w.active_decode.append(p_st)
                w.active_prefill = still_prefilling

                start_worker_step(w, now_ms)

        completed_states = [s for s in states_by_id.values() if s.completed_ms is not None]
        ttfts = [s.ttft_ms for s in completed_states if s.ttft_ms is not None]
        all_itls = [itl for s in completed_states for itl in s.itl_samples]

        sla_compliant = 0
        sla_output_tokens = 0
        total_output_tokens = 0
        for s in completed_states:
            total_output_tokens += s.req.output_tokens
            req_p95_itl = _percentile(s.itl_samples, 0.95) if s.itl_samples else 0.0
            if (
                s.req.task_ok
                and s.ttft_ms is not None
                and s.ttft_ms <= s.req.ttft_sla_ms
                and req_p95_itl <= s.req.itl_sla_ms
            ):
                sla_compliant += 1
                sla_output_tokens += s.req.output_tokens

        max_done = max(
            (s.completed_ms for s in completed_states if s.completed_ms is not None),
            default=min_arrival + 1.0,
        )
        record_samples_up_to(max_done)
        sim_duration_s = max(0.001, (max_done - min_arrival) / 1000.0)
        gpu_hours = (self.topo.num_gpus * sim_duration_s) / 3600.0

        peak_hbm = max(w.cache.peak_l1_blocks / w.cache.l1_capacity_blocks for w in self.workers)
        zero_score_failed = len(requests) - sla_compliant

        legacy_metrics = SimMetrics(
            topology_name=self.topo.name,
            hardware_name=self.hw.name,
            calibration_source=self.hw.coeffs.calibration_source,
            total_requests=len(requests),
            completed_requests=len(completed_states),
            oom_rejected_requests=oom_rejected,
            sla_compliant_requests=sla_compliant,
            zero_score_failed_requests=zero_score_failed,
            p50_ttft_ms=round(_percentile(ttfts, 0.50), 2),
            p95_ttft_ms=round(_percentile(ttfts, 0.95), 2),
            p99_ttft_ms=round(_percentile(ttfts, 0.99), 2),
            p50_itl_ms=round(_percentile(all_itls, 0.50), 2),
            p95_itl_ms=round(_percentile(all_itls, 0.95), 2),
            p99_itl_ms=round(_percentile(all_itls, 0.99), 2),
            p999_itl_ms=round(_percentile(all_itls, 0.999), 2),
            max_itl_ms=round(max(all_itls), 2) if all_itls else 0.0,
            total_output_tokens=total_output_tokens,
            sim_duration_s=round(sim_duration_s, 3),
            gpu_hours=round(gpu_hours, 6),
            aggregate_tok_per_s=round(total_output_tokens / sim_duration_s, 2),
            goodput_tasks_per_gpu_hr=round(sla_compliant / max(gpu_hours, 1e-9), 2),
            goodput_tokens_per_gpu_hr=round(sla_output_tokens / max(gpu_hours, 1e-9), 2),
            l1_prefix_hit_rate=round(
                total_l1_hit_blocks / max(1, total_prompt_blocks_checked), 4
            ),
            l2_prefix_hit_rate=round(
                total_l2_hit_blocks / max(1, total_prompt_blocks_checked), 4
            ),
            avg_kv_transfer_ms=round(
                sum(kv_transfers_ms) / max(1, len(kv_transfers_ms)), 3
            ),
            peak_hbm_utilization=round(min(1.0, peak_hbm), 4),
            cost_per_completed_task_gpu_s=round(
                (self.topo.num_gpus * sim_duration_s) / max(1, sla_compliant), 4
            ),
        )

        # User-turn accounting (one final valid on-time outcome per user turn, retries deduplicated)
        common_window_s = (
            max(0.001, observation_window_s) if observation_window_s is not None else sim_duration_s
        )
        window_end_ms = (
            min_arrival + common_window_s * 1000.0
            if (observation_window_s is not None and enforce_window_cutoff)
            else None
        )
        turn_metrics = self._compute_turn_metrics(
            states=list(states_by_id.values()),
            legacy_metrics=legacy_metrics,
            common_window_s=common_window_s,
            window_end_ms=window_end_ms,
        )

        borrowed_blocks = sum(s.prompt_block_count for s in states_by_id.values() if s.was_borrowed)
        borrowed_l1 = sum(s.l1_hit_blocks for s in states_by_id.values() if s.was_borrowed)
        home_blocks = sum(s.prompt_block_count for s in states_by_id.values() if not s.was_borrowed)
        home_l1 = sum(s.l1_hit_blocks for s in states_by_id.values() if not s.was_borrowed)

        borrowing_metrics = BorrowingMetrics(
            borrowing_policy=self.topo.borrowing_policy,
            borrow_attempts=borrow_stats["borrow_attempts"],
            borrowed_requests=borrow_stats["borrowed_requests"],
            blocked_by_eligibility=borrow_stats["blocked_by_eligibility"],
            blocked_by_headroom=borrow_stats["blocked_by_headroom"],
            blocked_by_cold_cache=borrow_stats["blocked_by_cold_cache"],
            borrowed_l1_hit_rate=round(borrowed_l1 / max(1, borrowed_blocks), 4),
            home_l1_hit_rate=round(home_l1 / max(1, home_blocks), 4),
        )

        per_pool: dict[str, PoolMetrics] = {}
        denom_ms = max(1.0, common_window_s * 1000.0)
        for pname, plist in self.pools.items():
            pool_ttfts = [t for w in plist for t in w.ttft_samples]
            mean_busy = sum(w.total_busy_ms for w in plist) / max(1.0, len(plist) * denom_ms)
            per_pool[pname] = PoolMetrics(
                pool_name=pname,
                num_gpus=len(plist),
                requests_served=sum(w.requests_served for w in plist),
                borrowed_in_requests=sum(w.borrowed_in_requests for w in plist),
                peak_waiting_prefill=max((w.peak_waiting_prefill for w in plist), default=0),
                p99_ttft_ms=round(_percentile(pool_ttfts, 0.99), 2),
                mean_busy_fraction=round(min(1.0, mean_busy), 4),
            )

        return DetailedSimResult(
            metrics=legacy_metrics,
            turn_metrics=turn_metrics,
            borrowing=borrowing_metrics,
            per_pool=per_pool,
            timeline=timeline,
        )

    def _compute_turn_metrics(
        self,
        states: list[_RequestState],
        legacy_metrics: SimMetrics,
        common_window_s: float,
        window_end_ms: float | None,
    ) -> TurnMetrics:
        turns: dict[str, list[_RequestState]] = {}
        for st in states:
            tkey = st.req.user_turn_id or st.req.request_id
            turns.setdefault(tkey, []).append(st)

        on_time_valid = 0
        late_turns = 0
        failed_turns = 0
        rejected_turns = 0
        retried_calls = 0
        turn_latencies: list[float] = []

        for turn_states in turns.values():
            superseded_ids = {
                st.req.is_retry_of for st in turn_states if st.req.is_retry_of is not None
            }
            retried_calls += sum(1 for st in turn_states if st.req.is_retry_of is not None)
            effective = [st for st in turn_states if st.req.request_id not in superseded_ids]
            if not effective:
                effective = turn_states

            # 1. Rejected turns: any effective call OOM-rejected, eligibility-rejected, or aborted by parent
            if any(
                st.oom_rejected or st.eligibility_rejected or st.aborted_by_parent
                for st in effective
            ):
                rejected_turns += 1
                continue

            # 2. Failed turns: incomplete or final quality gate failed (task_ok=False)
            if any(st.completed_ms is None or not st.req.task_ok for st in effective):
                failed_turns += 1
                continue

            t_start = min(st.actual_arrival_ms for st in turn_states)
            t_end = max(st.completed_ms for st in effective if st.completed_ms is not None)
            turn_lat_ms = max(0.0, t_end - t_start)
            turn_latencies.append(turn_lat_ms)

            explicit_deadlines = [
                st.req.turn_deadline_ms for st in turn_states if st.req.turn_deadline_ms is not None
            ]
            if explicit_deadlines:
                deadline_ms = min(explicit_deadlines)
            else:
                deadline_ms = sum(
                    st.req.ttft_sla_ms + st.req.output_tokens * st.req.itl_sla_ms + st.req.t_pause_ms
                    for st in effective
                )

            call_sla_breached = False
            for st in effective:
                req_p95_itl = _percentile(st.itl_samples, 0.95) if st.itl_samples else 0.0
                if (
                    st.ttft_ms is None
                    or st.ttft_ms > st.req.ttft_sla_ms
                    or req_p95_itl > st.req.itl_sla_ms
                ):
                    call_sla_breached = True
                    break

            window_breached = window_end_ms is not None and t_end > window_end_ms

            # 3. Late turns: valid final outcome, but missed turn deadline, call latency SLA, or window
            if turn_lat_ms > deadline_ms or call_sla_breached or window_breached:
                late_turns += 1
            else:
                # 4. On-time valid user turn (counted strictly once regardless of calls/retries)
                on_time_valid += 1

        allocated_gpu_hours = (self.topo.num_gpus * common_window_s) / 3600.0
        valid_turns_per_gpu_hr = on_time_valid / max(allocated_gpu_hours, 1e-9)
        inflation = (
            legacy_metrics.goodput_tasks_per_gpu_hr / valid_turns_per_gpu_hr
            if valid_turns_per_gpu_hr > 0
            else 0.0
        )
        total_turns = len(turns)

        return TurnMetrics(
            total_user_turns=total_turns,
            on_time_valid_turns=on_time_valid,
            late_turns=late_turns,
            failed_turns=failed_turns,
            rejected_turns=rejected_turns,
            retried_calls=retried_calls,
            common_window_s=round(common_window_s, 3),
            allocated_gpu_hours=round(allocated_gpu_hours, 6),
            valid_turns_per_allocated_gpu_hr=round(valid_turns_per_gpu_hr, 2),
            p50_turn_latency_ms=round(_percentile(turn_latencies, 0.50), 2),
            p95_turn_latency_ms=round(_percentile(turn_latencies, 0.95), 2),
            p99_turn_latency_ms=round(_percentile(turn_latencies, 0.99), 2),
            avg_calls_per_turn=round(len(states) / max(1, total_turns), 2),
            request_vs_turn_inflation_ratio=round(inflation, 2),
        )


def normalize_sweep_window(
    results: list[DetailedSimResult],
    fixed_window_s: float | None = None,
) -> list[DetailedSimResult]:
    """Re-normalize all DetailedSimResult arms onto a single shared observation/drain window."""
    if not results:
        return results
    common_s = (
        max(0.001, fixed_window_s)
        if fixed_window_s is not None
        else max(r.metrics.sim_duration_s for r in results)
    )
    normalized: list[DetailedSimResult] = []
    for res in results:
        num_gpus = sum(p.num_gpus for p in res.per_pool.values())
        alloc_gpu_hr = (num_gpus * common_s) / 3600.0
        vt_per_gpu_hr = res.turn_metrics.on_time_valid_turns / max(alloc_gpu_hr, 1e-9)
        inflation = (
            res.metrics.goodput_tasks_per_gpu_hr / vt_per_gpu_hr if vt_per_gpu_hr > 0 else 0.0
        )
        new_tm = res.turn_metrics.model_copy(
            update={
                "common_window_s": round(common_s, 3),
                "allocated_gpu_hours": round(alloc_gpu_hr, 6),
                "valid_turns_per_allocated_gpu_hr": round(vt_per_gpu_hr, 2),
                "request_vs_turn_inflation_ratio": round(inflation, 2),
            }
        )
        normalized.append(res.model_copy(update={"turn_metrics": new_tm}))
    return normalized
