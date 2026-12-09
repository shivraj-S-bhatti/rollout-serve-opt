"""Export the inference-capacity video data pack (Beat 1-5 CSVs + numbers summary) from pinned reports.

Every row carries ``provenance`` and ``calibration_source`` so no synthetic number can be quoted as a
live-GPU result. Inputs are read only; nothing is re-simulated here.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

SYNTHETIC = "Synthetic simulation"
PUBLIC_REPLAY = "Public trace replay"

ARM_ORDER = ["fixed_pools", "naive_overflow", "cost_aware_borrowing", "monolithic_shared"]
REGIME_ORDER = ["normal_load", "asymmetric_peak", "both_pools_busy", "warm_cache_trap"]


def _load(path: str | Path | None) -> Any:
    if path is None or not Path(path).exists():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _pct(new: float, old: float) -> float:
    return round((new - old) / old * 100.0, 2) if old else 0.0


def _arms(regime_results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by = {r["metrics"]["topology_name"]: r for r in regime_results}
    return {k: by[k] for k in ARM_ORDER if k in by} | {k: v for k, v in by.items() if k not in ARM_ORDER}


def beat1_rows(sweep: dict[str, Any], baseline: str = "monolithic_rr", candidate: str = "monolithic_apc_prefix"):
    by = {r["topology_name"]: r for r in sweep["results"]}
    b, c = by[baseline], by[candidate]
    tag = {"provenance": SYNTHETIC, "calibration_source": sweep["calibration_source"], "hardware": sweep["hardware"]}
    return [
        {"metric": "p99_ttft_ms", "unit": "ms", baseline: b["p99_ttft_ms"], candidate: c["p99_ttft_ms"],
         "change_pct": _pct(c["p99_ttft_ms"], b["p99_ttft_ms"]), **tag},
        {"metric": "sla_qualified_output_tokens_per_gpu_hr", "unit": "tokens/GPU-hr",
         baseline: b["goodput_tokens_per_gpu_hr"], candidate: c["goodput_tokens_per_gpu_hr"],
         "change_pct": _pct(c["goodput_tokens_per_gpu_hr"], b["goodput_tokens_per_gpu_hr"]), **tag},
    ]


def _turn_row(regime: str, res: dict[str, Any], provenance: str, cal: str) -> dict[str, Any]:
    tm, m = res["turn_metrics"], res["metrics"]
    return {
        "regime": regime,
        "topology": m["topology_name"],
        "total_user_turns": tm["total_user_turns"],
        "on_time_valid_turns": tm["on_time_valid_turns"],
        "late_turns": tm["late_turns"],
        "failed_turns": tm["failed_turns"],
        "rejected_turns": tm["rejected_turns"],
        "retried_calls": tm["retried_calls"],
        "total_calls": m["total_requests"],
        "avg_calls_per_turn": tm["avg_calls_per_turn"],
        "request_goodput_per_gpu_hr": m["goodput_tasks_per_gpu_hr"],
        "valid_turns_per_allocated_gpu_hr": tm["valid_turns_per_allocated_gpu_hr"],
        "request_vs_turn_inflation_ratio": tm["request_vs_turn_inflation_ratio"],
        "common_window_s": tm["common_window_s"],
        "allocated_gpu_hours": tm["allocated_gpu_hours"],
        "p50_turn_latency_ms": tm["p50_turn_latency_ms"],
        "p99_turn_latency_ms": tm["p99_turn_latency_ms"],
        "provenance": provenance,
        "calibration_source": cal,
    }


def beat2_rows(turn: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        _turn_row(regime, res, SYNTHETIC, turn["calibration_source"])
        for regime in REGIME_ORDER if regime in turn["regimes"]
        for res in _arms(turn["regimes"][regime]).values()
    ]


def beat3_rows(turn: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for regime in REGIME_ORDER:
        if regime not in turn["regimes"]:
            continue
        arms = _arms(turn["regimes"][regime])
        base = arms.get("fixed_pools", {}).get("turn_metrics", {}).get("valid_turns_per_allocated_gpu_hr", 0.0)
        for name, res in arms.items():
            tm, m, b = res["turn_metrics"], res["metrics"], res["borrowing"]
            rows.append({
                "regime": regime,
                "topology": name,
                "on_time_valid_turns": tm["on_time_valid_turns"],
                "total_user_turns": tm["total_user_turns"],
                "valid_turns_per_allocated_gpu_hr": tm["valid_turns_per_allocated_gpu_hr"],
                "vs_fixed_pools_x": round(tm["valid_turns_per_allocated_gpu_hr"] / base, 2) if base else "",
                "p99_ttft_ms": m["p99_ttft_ms"],
                "l1_prefix_hit_rate": m["l1_prefix_hit_rate"],
                "borrowed_requests": b["borrowed_requests"],
                "blocked_by_headroom": b["blocked_by_headroom"],
                "blocked_by_cold_cache": b["blocked_by_cold_cache"],
                "blocked_by_eligibility": b["blocked_by_eligibility"],
                "provenance": SYNTHETIC,
                "calibration_source": turn["calibration_source"],
            })
    return rows


def timeline_rows(regime: str, regime_results: list[dict[str, Any]], provenance: str, cal: str):
    rows = []
    for name, res in _arms(regime_results).items():
        for p in res.get("timeline", []):
            row: dict[str, Any] = {"regime": regime, "topology": name, "time_s": round(p["time_ms"] / 1000.0, 3)}
            for key, label in (("pool_waiting_reqs", "waiting"), ("pool_active_reqs", "active"),
                               ("pool_busy_gpus", "busy_gpus")):
                for pool, v in sorted(p[key].items()):
                    row[f"{pool}_{label}"] = v
            row |= {
                "cumulative_borrows": p["cumulative_borrows"],
                "cumulative_evictions": p["cumulative_evictions"],
                "active_tool_pauses": p["active_tool_pauses"],
                "provenance": provenance,
                "calibration_source": cal,
            }
            rows.append(row)
    return rows


def beat5_rows(turn: dict[str, Any]) -> list[dict[str, Any]]:
    """Where borrowing loses or stays off: the two negative-control regimes plus isolation blocks."""
    why = {
        ("both_pools_busy", "cost_aware_borrowing"): "Lender pool has no spare headroom, so most spills are gated off.",
        ("warm_cache_trap", "cost_aware_borrowing"): "Spills that would recompute a long cold prefix on the lender are gated off.",
        ("both_pools_busy", "naive_overflow"): "Spills on queue delay alone, with no headroom or cache check.",
        ("warm_cache_trap", "naive_overflow"): "Spills on queue delay alone, with no headroom or cache check.",
    }
    rows = []
    for regime in ("both_pools_busy", "warm_cache_trap", "asymmetric_peak", "normal_load"):
        if regime not in turn["regimes"]:
            continue
        arms = _arms(turn["regimes"][regime])
        base = arms.get("fixed_pools")
        for name in ("naive_overflow", "cost_aware_borrowing"):
            if name not in arms or base is None:
                continue
            res = arms[name]
            v, b0 = res["turn_metrics"]["valid_turns_per_allocated_gpu_hr"], base["turn_metrics"]["valid_turns_per_allocated_gpu_hr"]
            rows.append({
                "regime": regime,
                "topology": name,
                "valid_turns_per_allocated_gpu_hr": v,
                "fixed_pools_valid_turns_per_allocated_gpu_hr": b0,
                "change_vs_fixed_pools_pct": _pct(v, b0),
                "p99_ttft_ms": res["metrics"]["p99_ttft_ms"],
                "fixed_pools_p99_ttft_ms": base["metrics"]["p99_ttft_ms"],
                "borrowed_requests": res["borrowing"]["borrowed_requests"],
                "blocked_by_headroom": res["borrowing"]["blocked_by_headroom"],
                "blocked_by_cold_cache": res["borrowing"]["blocked_by_cold_cache"],
                "blocked_by_eligibility": res["borrowing"]["blocked_by_eligibility"],
                "why": why.get((regime, name), ""),
                "provenance": SYNTHETIC,
                "calibration_source": turn["calibration_source"],
            })
    return rows


def _summary_md(sweep, turn, b1, b3, b5, replay, ablation) -> str:
    L = [
        "# Video numbers summary",
        "",
        f"Every number below is **{SYNTHETIC}** on hardware `{sweep['hardware']}` with "
        f"`{sweep['calibration_source']}` coefficients unless a line says **{PUBLIC_REPLAY}**. "
        "None of these are live-GPU measurements.",
        "",
        "## Beat 1: the first token got faster, capacity did not",
        "",
    ]
    for r in b1:
        L.append(f"- `{r['metric']}`: monolithic_rr {r['monolithic_rr']} -> monolithic_apc_prefix "
                 f"{r['monolithic_apc_prefix']} {r['unit']} ({r['change_pct']:+.2f}%). {SYNTHETIC}.")
    L += ["", "## Beat 2-3: on-time valid user turns per allocated GPU-hour", "",
          "| Regime | Arm | On-time / total turns | Turns per GPU-hr | vs fixed pools | p99 TTFT (ms) | L1 hit | Borrowed |",
          "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in b3:
        L.append(f"| {r['regime']} | {r['topology']} | {r['on_time_valid_turns']}/{r['total_user_turns']} | "
                 f"{r['valid_turns_per_allocated_gpu_hr']:,} | {r['vs_fixed_pools_x']}x | {r['p99_ttft_ms']:,} | "
                 f"{r['l1_prefix_hit_rate']:.1%} | {r['borrowed_requests']} |")
    L += ["", f"Seed {turn.get('seed')}, closed loop = {turn.get('closed_loop')}. {SYNTHETIC}.", "",
          "## Beat 5: where borrowing loses or stays off", ""]
    for r in b5:
        if r["regime"] in ("both_pools_busy", "warm_cache_trap"):
            L.append(f"- {r['regime']} / {r['topology']}: {r['change_vs_fixed_pools_pct']:+.2f}% turns/GPU-hr vs fixed pools; "
                     f"p99 TTFT {r['fixed_pools_p99_ttft_ms']:,} -> {r['p99_ttft_ms']:,} ms; "
                     f"blocked by headroom {r['blocked_by_headroom']}, by cold cache {r['blocked_by_cold_cache']}. "
                     f"{r['why']} {SYNTHETIC}.")
    if ablation:
        L += ["", "## Single-lever ablation ladder", ""]
        for s in ablation:
            L.append(f"- {s['lever_changed']}: p99 TTFT {s['p99_ttft_ms']} ms ({s['delta_p99_ttft_pct_vs_prev']:+.2f}% vs previous), "
                     f"max ITL {s['max_itl_ms']} ms. {SYNTHETIC}.")
    L += ["", "## Beat 4: replay method", ""]
    if replay:
        label = PUBLIC_REPLAY if replay.get("provenance", "").startswith(PUBLIC_REPLAY) else replay.get("provenance")
        L.append(f"- Trace `{replay['trace_source']}`: {replay['num_requests']} calls in {replay['num_user_turns']} user turns, "
                 f"replayed closed-loop on `{replay['hardware']}` ({replay['calibration_source']}). **{label}** timing "
                 f"through a synthetic hardware model.")
    else:
        L.append(f"- No public trace replay supplied. The Beat 4 timeline CSV is {SYNTHETIC} (asymmetric_peak).")
    L += ["", "Illustrative-only figures (e.g. a 20% goodput gain implying 16.7% fewer GPU-hours at fixed work) "
          "must be labeled **Illustration** on screen.", ""]
    return "\n".join(L)


def export_video_pack(
    out_dir: str | Path,
    *,
    sweep_path: str | Path = "reports/sweep_nvlink.json",
    turn_path: str | Path = "reports/turn_capacity_h100.json",
    ablation_path: str | Path | None = ".artifacts/ablation_h100.json",
    replay_path: str | Path | None = None,
) -> list[Path]:
    """Write the Beat 1-5 CSVs and video_numbers_summary.md into ``out_dir``; return written paths."""
    sweep, turn = _load(sweep_path), _load(turn_path)
    if sweep is None or turn is None:
        raise FileNotFoundError(f"Need both {sweep_path} and {turn_path}.")
    ablation, replay = _load(ablation_path), _load(replay_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    b1, b2, b3, b5 = beat1_rows(sweep), beat2_rows(turn), beat3_rows(turn), beat5_rows(turn)
    b4 = timeline_rows("asymmetric_peak", turn["regimes"]["asymmetric_peak"], SYNTHETIC, turn["calibration_source"])
    files = {
        "beat1_h100_negative_control.csv": b1,
        "beat2_turn_vs_call_inflation.csv": b2,
        "beat3_borrowing_four_regimes.csv": b3,
        "beat4_timeline_asymmetric_peak.csv": b4,
        "beat5_where_it_loses.csv": b5,
    }
    if replay:
        label = PUBLIC_REPLAY if str(replay.get("provenance", "")).startswith(PUBLIC_REPLAY) else "Schema fixture smoke run"
        files["beat4_public_trace_replay.csv"] = [
            _turn_row("public_trace", r, label, replay["calibration_source"]) for r in replay["results"]
        ]
    if ablation:
        files["extra_ablation_ladder.csv"] = [
            {**s, "provenance": SYNTHETIC, "calibration_source": sweep["calibration_source"]} for s in ablation
        ]

    written = []
    for name, rows in files.items():
        _write_csv(out / name, rows)
        written.append(out / name)
    md = out / "video_numbers_summary.md"
    md.write_text(_summary_md(sweep, turn, b1, b3, b5, replay, ablation), encoding="utf-8")
    written.append(md)
    return written
