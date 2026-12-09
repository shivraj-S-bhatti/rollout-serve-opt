#!/usr/bin/env python3
"""Run paired CPU policy comparisons on real public Harvard FreeInference slices (Burst 1 + Held-Out Burst 2)
and export schema-validated BLIS v0.22.0 (TraceV4) + AIPerf v0.14.0 (mooncake_trace) artifacts.

Provenance:
- Real public workload shapes: harvardMadsys/freeinference_agentic_trace (CC BY 4.0),
  release/2026-08-30_2026-09-05/traces/{2026-08-29,2026-09-05}.jsonl.zst
- Hardware timings: analytical_prior_uncalibrated (h100_8x_nvlink.yaml) — NOT live GPU measurements.
- Quality oracle: Harvard trace carries no final-answer correctness oracle (task_ok=True);
  reported turn metrics are on-time completion rates, kept strictly separate from quality-gated fixtures.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import yaml
import zstandard

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inference.experiments import build_borrowing_topologies  # noqa: E402
from inference.harvard_trace import PROVENANCE, load_harvard_agentic_jsonl  # noqa: E402
from inference.schema import HardwareProfile, TraceRequest  # noqa: E402
from inference.simulator import InferenceSimulator, normalize_sweep_window  # noqa: E402
from inference.upstream_adapters import (  # noqa: E402
    export_aiperf_mooncake_jsonl,
    export_blis_trace_v4,
    inspect_upstream_adapter_gaps,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_fit_sessions(
    zst_path: Path,
    *,
    cache_jsonl: Path | None = None,
    max_prompt_tokens: int = 32_768,
    min_calls: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Scan a Harvard .jsonl.zst day file (caching extracted sessions) and return <= max_prompt_tokens."""
    stats_path = Path(f"{cache_jsonl}.stats.json") if cache_jsonl else None
    if cache_jsonl and cache_jsonl.exists() and stats_path and stats_path.exists():
        fit = [json.loads(line) for line in cache_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        return fit, stats

    fit: list[dict[str, Any]] = []
    stats = {"total_sessions": 0, "fit_sessions": 0, "oversize_sessions": 0, "single_call_sessions": 0}
    with zst_path.open("rb") as raw:
        fh = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8")
        for line in fh:
            if not line.strip():
                continue
            stats["total_sessions"] += 1
            s = json.loads(line)
            reqs = s.get("requests") or []
            if len(reqs) < min_calls:
                stats["single_call_sessions"] += 1
                continue
            mx = max(((r.get("provider_tokens") or {}).get("prompt") or 0) for r in reqs)
            if 64 <= mx <= max_prompt_tokens:
                fit.append(s)
                stats["fit_sessions"] += 1
            else:
                stats["oversize_sessions"] += 1
    fit.sort(key=lambda s: (s.get("start_ms", 0), str(s.get("session_id", ""))))
    if cache_jsonl and stats_path:
        cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
        cache_jsonl.write_text("".join(json.dumps(s) + "\n" for s in fit), encoding="utf-8")
        stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return fit, stats


def _pack_burst_sessions(
    sessions: list[dict[str, Any]],
    tmp_jsonl: Path,
    *,
    burst_span_ms: float = 10_000.0,
    max_tool_pause_ms: float = 1_500.0,
    ttft_sla_ms: float = 1_800.0,
    itl_sla_ms: float = 65.0,
) -> list[TraceRequest]:
    """Load real Harvard sessions and pack root turn starts into a concurrent peak window.

    Preserves exact real input_tokens, output_tokens, 64-tok prefix_block_hashes, user_turn_id,
    parent_request_id chains, and bounded inter-call tool pauses.
    """
    tmp_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp_jsonl.write_text("".join(json.dumps(s) + "\n" for s in sessions), encoding="utf-8")
    raw_reqs = load_harvard_agentic_jsonl(
        tmp_jsonl,
        ttft_sla_ms=ttft_sla_ms,
        itl_sla_ms=itl_sla_ms,
        region="eu-west",
        model_revision="model_r1",
    )

    # Identify unique user turns in chronological order and pack their root arrivals across burst_span_ms
    turns_order: list[str] = []
    seen_turns: set[str] = set()
    for r in raw_reqs:
        tid = r.user_turn_id or r.request_id
        if tid not in seen_turns:
            seen_turns.add(tid)
            turns_order.append(tid)

    # Offset each turn's root arrival evenly across [0, burst_span_ms] while preserving internal call offsets
    turn_root_origin: dict[str, float] = {}
    for r in raw_reqs:
        tid = r.user_turn_id or r.request_id
        if tid not in turn_root_origin or r.arrival_ms < turn_root_origin[tid]:
            turn_root_origin[tid] = r.arrival_ms

    n_turns = max(1, len(turns_order))
    turn_target_start = {
        tid: (idx / n_turns) * burst_span_ms for idx, tid in enumerate(turns_order)
    }

    packed: list[TraceRequest] = []
    for r in raw_reqs:
        tid = r.user_turn_id or r.request_id
        rel_ms = max(0.0, r.arrival_ms - turn_root_origin[tid])
        capped_pause = min(r.t_pause_ms, max_tool_pause_ms)
        packed.append(
            r.model_copy(
                update={
                    "arrival_ms": round(turn_target_start[tid] + rel_ms, 3),
                    "t_pause_ms": round(capped_pause, 2),
                }
            )
        )
    packed.sort(key=lambda r: (r.arrival_ms, r.request_id))
    return packed


def _make_background_batch(
    *,
    count: int,
    span_ms: float,
    seed: int,
    heavy: bool,
) -> list[TraceRequest]:
    """Synthetic competing deferrable batch_docs load to test uneven peak vs both-pools-busy."""
    rng = random.Random(seed)
    rubric = [f"bg_rubric_{k}" for k in range(8)]
    out: list[TraceRequest] = []
    for i in range(count):
        t0 = (i / max(1, count)) * span_ms + rng.uniform(0.0, 100.0)
        doc_toks = rng.randint(4096, 7168) if heavy else rng.randint(1536, 3072)
        n_doc_blks = max(1, math.ceil(doc_toks / 64))
        out.append(
            TraceRequest(
                request_id=f"bg_batch_{'heavy' if heavy else 'light'}_{i:04d}",
                session_id=f"bg_sess_{i:04d}",
                user_turn_id=f"bg_turn_{i:04d}",
                tenant_id="tenant_batch",
                model_revision="model_r1",
                region="eu-west",
                workload_class="batch_docs",
                arrival_ms=round(t0, 3),
                input_tokens=512 + doc_toks,
                output_tokens=rng.randint(120, 220) if heavy else rng.randint(64, 128),
                prefix_block_hashes=rubric + [f"bg_{seed}_{i}_{k}" for k in range(n_doc_blks)],
                ttft_sla_ms=2200.0 if heavy else 4000.0,
                itl_sla_ms=60.0 if heavy else 120.0,
                turn_deadline_ms=14_000.0 if heavy else 25_000.0,
                task_ok=True,
            )
        )
    return out


def _run_paired(
    trace: list[TraceRequest],
    hw: HardwareProfile,
    topos: list,
) -> list[dict[str, Any]]:
    raw = [
        InferenceSimulator(hw, topo).run_detailed(
            [r.model_copy(deep=True) for r in trace],
            closed_loop=True,
            sample_interval_ms=None,
        )
        for topo in topos
    ]
    norm = normalize_sweep_window(raw)
    rows = []
    for res in norm:
        tm = res.turn_metrics
        bm = res.borrowing
        m = res.metrics
        rows.append(
            {
                "topology": m.topology_name,
                "on_time_turns": tm.on_time_valid_turns,
                "total_turns": tm.total_user_turns,
                "late_turns": tm.late_turns,
                "failed_turns": tm.failed_turns,
                "rejected_turns": tm.rejected_turns,
                "turns_per_gpu_hr": tm.valid_turns_per_allocated_gpu_hr,
                "common_window_s": tm.common_window_s,
                "allocated_gpu_hours": tm.allocated_gpu_hours,
                "p99_ttft_ms": m.p99_ttft_ms,
                "p99_itl_ms": m.p99_itl_ms,
                "l1_hit_rate": m.l1_prefix_hit_rate,
                "borrowed": bm.borrowed_requests,
                "blocked_headroom": bm.blocked_by_headroom,
                "blocked_cold_cache": bm.blocked_by_cold_cache,
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--day-zst",
        default=str(ROOT / ".artifacts/harvard_public/2026-09-05.jsonl.zst"),
    )
    ap.add_argument(
        "--oom-zst",
        default=str(ROOT / ".artifacts/harvard_public/2026-08-29.jsonl.zst"),
    )
    ap.add_argument(
        "--hardware",
        default=str(ROOT / "configs/hardware/h100_8x_nvlink.yaml"),
    )
    ap.add_argument(
        "--out-dir",
        default=str(ROOT / ".artifacts/upstream_eval"),
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = HardwareProfile.model_validate(
        yaml.safe_load(Path(args.hardware).read_text(encoding="utf-8"))
    )
    topos = build_borrowing_topologies()

    day_zst = Path(args.day_zst)
    oom_zst = Path(args.oom_zst)

    fit_sessions, scan_stats = _extract_fit_sessions(
        day_zst,
        cache_jsonl=out_dir / "harvard_2026-09-05_fit32k_19sessions.jsonl",
        max_prompt_tokens=32_768,
        min_calls=2,
    )
    half = len(fit_sessions) // 2
    burst1_sessions = fit_sessions[:half]
    burst2_sessions = fit_sessions[half:]

    burst1_agent = _pack_burst_sessions(
        burst1_sessions,
        out_dir / "harvard_burst1_raw.jsonl",
        burst_span_ms=45_000.0,
        ttft_sla_ms=3_000.0,
        itl_sla_ms=65.0,
    )
    burst2_agent = _pack_burst_sessions(
        burst2_sessions,
        out_dir / "harvard_burst2_heldout_raw.jsonl",
        burst_span_ms=45_000.0,
        ttft_sla_ms=3_000.0,
        itl_sla_ms=65.0,
    )

    # Export validated BLIS v0.22.0 TraceV4 + AIPerf v0.14.0 Mooncake JSONL for both real bursts
    blis_b1 = export_blis_trace_v4(burst1_agent, out_dir / "blis_v4_harvard_burst1")
    blis_b2 = export_blis_trace_v4(burst2_agent, out_dir / "blis_v4_harvard_burst2_heldout")
    aiperf_b1_mt = export_aiperf_mooncake_jsonl(
        burst1_agent, out_dir / "aiperf_v14_harvard_burst1_multiturn.jsonl", mode="multiturn"
    )
    aiperf_b1_fx = export_aiperf_mooncake_jsonl(
        burst1_agent, out_dir / "aiperf_v14_harvard_burst1_fixed.jsonl", mode="fixed_schedule"
    )
    gaps_b1 = inspect_upstream_adapter_gaps(burst1_agent)

    # Paired CPU policy comparisons on Burst 1 (primary) and Burst 2 (held-out)
    b1_uneven = sorted(
        burst1_agent + _make_background_batch(count=12, span_ms=55_000.0, seed=42, heavy=False),
        key=lambda r: (r.arrival_ms, r.request_id),
    )
    b2_uneven = sorted(
        burst2_agent + _make_background_batch(count=12, span_ms=55_000.0, seed=101, heavy=False),
        key=lambda r: (r.arrival_ms, r.request_id),
    )
    b1_both_busy = sorted(
        burst1_agent + _make_background_batch(count=120, span_ms=45_000.0, seed=42, heavy=True),
        key=lambda r: (r.arrival_ms, r.request_id),
    )
    b2_both_busy = sorted(
        burst2_agent + _make_background_batch(count=120, span_ms=45_000.0, seed=101, heavy=True),
        key=lambda r: (r.arrival_ms, r.request_id),
    )

    # Honest unfiltered long-context OOM cliff on 2026-08-29.jsonl.zst (no filtering!)
    oom_raw = load_harvard_agentic_jsonl(oom_zst, max_sessions=20)
    oom_packed = [
        r.model_copy(update={"t_pause_ms": min(r.t_pause_ms, 1500.0)})
        for r in oom_raw
    ]
    hw_h200_tp4_equiv = hw.model_copy(
        update={
            "name": "h200_large_kv_80gb_prior",
            "kv_hbm_gb_per_gpu": 80.0,
        }
    )
    mono_topo = next(t for t in topos if t.name == "monolithic_shared")
    oom_14gb = InferenceSimulator(hw, mono_topo).run_detailed(oom_packed, closed_loop=True)
    oom_80gb = InferenceSimulator(hw_h200_tp4_equiv, mono_topo).run_detailed(oom_packed, closed_loop=True)

    report = {
        "provenance": {
            "trace_dataset": PROVENANCE,
            "day_file": str(day_zst.name),
            "day_sha256": _sha256_file(day_zst),
            "oom_file": str(oom_zst.name),
            "oom_sha256": _sha256_file(oom_zst),
            "hardware": hw.name,
            "calibration_source": hw.coeffs.calibration_source,
            "note": "Public trace shapes replayed under uncalibrated analytical H100 priors. Harvard trace has no final-answer quality oracle (task_ok=True); counts represent on-time completions only.",
        },
        "scan_stats_2026_09_05": scan_stats,
        "burst_slices": {
            "burst1_primary": {
                "sessions": len(burst1_sessions),
                "calls": len(burst1_agent),
                "turns": len({r.user_turn_id for r in burst1_agent}),
            },
            "burst2_heldout": {
                "sessions": len(burst2_sessions),
                "calls": len(burst2_agent),
                "turns": len({r.user_turn_id for r in burst2_agent}),
            },
        },
        "comparisons": {
            "burst1_uneven_peak": _run_paired(b1_uneven, hw, topos),
            "burst2_heldout_uneven_peak": _run_paired(b2_uneven, hw, topos),
            "burst1_both_busy_loss_case": _run_paired(b1_both_busy, hw, topos),
            "burst2_heldout_both_busy_loss_case": _run_paired(b2_both_busy, hw, topos),
        },
        "unfiltered_oom_cliff_2026_08_29": {
            "total_calls": len(oom_packed),
            "total_turns": oom_14gb.turn_metrics.total_user_turns,
            "single_h100_14gb_kv": {
                "on_time": oom_14gb.turn_metrics.on_time_valid_turns,
                "late": oom_14gb.turn_metrics.late_turns,
                "failed": oom_14gb.turn_metrics.failed_turns,
                "rejected": oom_14gb.turn_metrics.rejected_turns,
            },
            "large_kv_80gb_kv": {
                "on_time": oom_80gb.turn_metrics.on_time_valid_turns,
                "late": oom_80gb.turn_metrics.late_turns,
                "failed": oom_80gb.turn_metrics.failed_turns,
                "rejected": oom_80gb.turn_metrics.rejected_turns,
            },
        },
        "upstream_exports": {
            "blis_v4_burst1": blis_b1.model_dump(),
            "blis_v4_burst2_heldout": blis_b2.model_dump(),
            "aiperf_v14_burst1_multiturn": aiperf_b1_mt.model_dump(),
            "aiperf_v14_burst1_fixed": aiperf_b1_fx.model_dump(),
        },
        "adapter_gaps_burst1": gaps_b1.model_dump(),
    }

    out_json = out_dir / "harvard_upstream_eval.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for name, rows in report["comparisons"].items():
        print(f"\n=== {name} ===")
        for r in rows:
            print(
                f"  {r['topology']:22s} on_time={r['on_time_turns']:2d}/{r['total_turns']:2d} "
                f"L/F/R={r['late_turns']:2d}/{r['failed_turns']:1d}/{r['rejected_turns']:1d} "
                f"turns/gpu-hr={r['turns_per_gpu_hr']:7.1f} p99_ttft={r['p99_ttft_ms']:7.1f}ms "
                f"L1={r['l1_hit_rate']*100:5.1f}% bor={r['borrowed']:2d} (H:{r['blocked_headroom']:2d} C:{r['blocked_cold_cache']:2d})"
            )
    print("\n=== unfiltered_oom_cliff_2026_08_29 ===")
    print(json.dumps(report["unfiltered_oom_cliff_2026_08_29"], indent=2))
    print("\nBLIS v4 validation errors:", blis_b1.validation_errors, blis_b2.validation_errors)
    print(f"Wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
