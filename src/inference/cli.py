"""CLI entrypoint for trace generation, NNLS calibration, topology sweeps, and guardrails."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from inference.calibration import fit_latency_coeffs, read_observations_jsonl
from inference.experiments import (
    ALL_REGIMES,
    build_borrowing_topologies,
    format_regime_markdown,
    generate_regime_trace,
    run_multi_regime_suite,
)
from inference.guardrails import evaluate_guardrails, read_eval_samples_jsonl
from inference.optimizer import optimize_fleet_topology, run_single_lever_ablation_ladder
from inference.pareto import format_sweep_markdown, pareto_frontier, run_topology_sweep
from inference.schema import HardwareProfile, TopologyConfig
from inference.workloads import (
    ALL_WORKLOAD_TYPES,
    generate_workload,
    read_trace_jsonl,
    write_trace_jsonl,
)


def _load_hardware(path: str | Path) -> HardwareProfile:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return HardwareProfile.model_validate(raw)


def _load_topologies(target: str | Path) -> list[TopologyConfig]:
    p = Path(target)
    files = sorted(p.glob("*.yaml")) + sorted(p.glob("*.yml")) if p.is_dir() else [p]
    topos: list[TopologyConfig] = []
    for f in files:
        raw = yaml.safe_load(f.read_text(encoding="utf-8"))
        topos.append(TopologyConfig.model_validate(raw))
    if not topos:
        raise FileNotFoundError(f"No topology YAML files found at {target}")
    return topos


def _cmd_generate_traces(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = (
        list(ALL_WORKLOAD_TYPES)
        if args.workload == "all"
        else [args.workload]
    )
    for idx, wname in enumerate(targets):
        reqs = generate_workload(wname, count=args.count, seed=args.seed + idx * 100)
        dest = out_dir / f"{wname}.jsonl"
        write_trace_jsonl(dest, reqs)
        print(f"wrote {len(reqs)} requests -> {dest}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    obs = read_observations_jsonl(args.observations)
    coeffs, stats = fit_latency_coeffs(obs, source_label=args.source_label)
    hw_out = Path(args.hardware_out)
    if args.hardware_template:
        hw = _load_hardware(args.hardware_template)
        hw = hw.model_copy(update={"coeffs": coeffs})
        payload = hw.model_dump()
    else:
        payload = coeffs.model_dump()

    hw_out.parent.mkdir(parents=True, exist_ok=True)
    hw_out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(f"calibrated coeffs saved -> {hw_out}")
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    trace = read_trace_jsonl(args.trace)
    hw = _load_hardware(args.hardware)
    topos = _load_topologies(args.topologies)
    metrics_list = run_topology_sweep(trace=trace, hardware=hw, topologies=topos)
    frontier = pareto_frontier(metrics_list)

    print(format_sweep_markdown(metrics_list, frontier))

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hardware": hw.name,
            "calibration_source": hw.coeffs.calibration_source,
            "pareto_frontier": frontier,
            "results": [m.model_dump() for m in metrics_list],
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def _cmd_guardrail(args: argparse.Namespace) -> int:
    base = read_eval_samples_jsonl(args.baseline)
    cand = read_eval_samples_jsonl(args.candidate)
    report = evaluate_guardrails(
        baseline_samples=base,
        candidate_samples=cand,
        max_pass_rate_drop=args.max_pass_rate_drop,
        max_mean_kl=args.max_mean_kl,
        min_determinism_rate=args.min_determinism_rate,
    )
    output = json.dumps(report.model_dump(), indent=2)
    print(output)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output + "\n", encoding="utf-8")
    return 0 if report.passed else 2


def _cmd_turn_experiment(args: argparse.Namespace) -> int:
    hw = _load_hardware(args.hardware)
    topos = (
        _load_topologies(args.topologies)
        if args.topologies
        else build_borrowing_topologies(
            num_gpus=hw.num_gpus,
            interactive_gpus=args.interactive_gpus,
            deferrable_gpus=hw.num_gpus - args.interactive_gpus,
            borrow_queue_threshold_ms=args.borrow_queue_threshold_ms,
            borrow_itl_pressure_ratio=args.borrow_itl_pressure_ratio,
            borrow_min_savings_ms=args.borrow_min_savings_ms,
            lender_max_queue_ms=args.lender_max_queue_ms,
            lender_max_waiting_reqs=args.lender_max_waiting_reqs,
            lender_max_seq_util=args.lender_max_seq_util,
            lender_max_hbm_util=args.lender_max_hbm_util,
            lender_max_itl_ratio=args.lender_max_itl_ratio,
        )
    )
    regimes = ALL_REGIMES if args.regime == "all" else (args.regime,)
    suite = run_multi_regime_suite(
        hardware=hw,
        topologies=topos,
        regimes=regimes,
        seed=args.seed,
        closed_loop=not args.open_loop,
        sample_interval_ms=args.sample_interval_ms if args.sample_interval_ms > 0 else None,
    )
    for rname, results in suite.items():
        print(format_regime_markdown(rname, results))
        print()

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hardware": hw.name,
            "calibration_source": hw.coeffs.calibration_source,
            "seed": args.seed,
            "closed_loop": not args.open_loop,
            "regimes": {
                rname: [res.model_dump() for res in results]
                for rname, results in suite.items()
            },
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def _cmd_ablation_ladder(args: argparse.Namespace) -> int:
    trace = read_trace_jsonl(args.trace)
    hw = _load_hardware(args.hardware)
    steps = run_single_lever_ablation_ladder(hw, trace, closed_loop=args.closed_loop)
    print(f"### Single-Lever Ablation Ladder — `{hw.name}` (`{hw.coeffs.calibration_source}`)\n")
    print("| Step | Lever Changed | Valid Turns/GPU-hr (Δ%) | p99 TTFT ms (Δ%) | p99 / max ITL (ms) | L1 / L2 Hit |")
    print("| :--- | :--- | ---: | ---: | :---: | :---: |")
    for st in steps:
        print(
            f"| `{st.step_name}` | {st.lever_changed} | "
            f"{st.valid_turns_per_allocated_gpu_hr:,.1f} ({st.delta_valid_turns_pct_vs_prev:+.1f}%) | "
            f"{st.p99_ttft_ms:,.1f} ({st.delta_p99_ttft_pct_vs_prev:+.1f}%) | "
            f"{st.p99_itl_ms:.1f} / {st.max_itl_ms:.1f} | "
            f"{st.l1_prefix_hit_rate*100:.1f}% / {st.l2_prefix_hit_rate*100:.1f}% |"
        )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps([s.model_dump() for s in steps], indent=2) + "\n", encoding="utf-8"
        )
    return 0


def _cmd_optimize_fleet(args: argparse.Namespace) -> int:
    hw = _load_hardware(args.hardware)
    trace = (
        read_trace_jsonl(args.trace)
        if args.trace
        else generate_regime_trace(args.regime, seed=args.seed, block_size=hw.block_size_tokens)
    )
    report = optimize_fleet_topology(hw, trace, closed_loop=not args.open_loop)
    c = report.ceiling
    print(
        f"### Fleet Roofline & Topology Optimization — `{hw.name}` ({c.num_gpus} GPUs, `{c.calibration_source}`)\n"
        f"- Hardware HBM concurrency bound: `{c.hbm_max_concurrent_seqs_per_gpu} seqs/GPU` | "
        f"ITL-SLA decode bound: `{c.itl_sla_max_concurrent_seqs_per_gpu} seqs/GPU`\n"
        f"- Theoretical ideal-cache roofline ceiling: `{c.theoretical_max_turns_per_gpu_hr_ideal_cache:,.1f} turns/GPU-hr` "
        f"(zero-cache: `{c.theoretical_max_turns_per_gpu_hr_zero_cache:,.1f}`)\n"
        f"- Recommended topology: **`{report.recommended_topology}`** (baseline: `{report.baseline_topology}`)\n"
    )
    print("| Topology | Valid Turns/GPU-hr | % of Roofline | Equiv GPUs at Baseline Rate | Recovered GPU-Equivalents |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for row in sorted(report.efficiency_table, key=lambda x: x.valid_turns_per_allocated_gpu_hr, reverse=True):
        print(
            f"| `{row.topology_name}` | {row.valid_turns_per_allocated_gpu_hr:,.1f} | "
            f"{row.pct_of_ideal_cache_ceiling:.1f}% | {row.effective_gpus_needed_at_baseline_rate:.2f} | "
            f"{row.recovered_gpu_equivalents_vs_baseline:+.2f} |"
        )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inference-workbench",
        description="Calibrated workload-shaped LLM inference topology workbench.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-traces", help="Generate privacy-safe JSONL workload traces.")
    p_gen.add_argument(
        "--workload",
        choices=["all", *ALL_WORKLOAD_TYPES],
        default="all",
    )
    p_gen.add_argument("--count", type=int, default=120)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--out", required=True)
    p_gen.set_defaults(func=_cmd_generate_traces)

    p_cal = sub.add_parser("calibrate", help="Fit step-latency NNLS coefficients from observations.")
    p_cal.add_argument("--observations", required=True)
    p_cal.add_argument("--hardware-template", default=None)
    p_cal.add_argument("--hardware-out", required=True)
    p_cal.add_argument("--source-label", default="nnls_trace_calibrated")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_sweep = sub.add_parser("sweep", help="Sweep candidate topologies and compute Pareto frontier.")
    p_sweep.add_argument("--trace", required=True)
    p_sweep.add_argument("--hardware", required=True)
    p_sweep.add_argument("--topologies", required=True)
    p_sweep.add_argument("--out", default=None)
    p_sweep.set_defaults(func=_cmd_sweep)

    p_guard = sub.add_parser("guardrail", help="Run Zero-Score completeness, KL, and determinism gates.")
    p_guard.add_argument("--baseline", required=True)
    p_guard.add_argument("--candidate", required=True)
    p_guard.add_argument("--max-pass-rate-drop", type=float, default=0.01)
    p_guard.add_argument("--max-mean-kl", type=float, default=0.02)
    p_guard.add_argument("--min-determinism-rate", type=float, default=0.99)
    p_guard.add_argument("--out", default=None)
    p_guard.set_defaults(func=_cmd_guardrail)

    p_exp = sub.add_parser(
        "turn-experiment",
        help="Run paired multi-regime turn-capacity and queue-triggered borrowing experiments.",
    )
    p_exp.add_argument("--hardware", default="configs/hardware/h100_8x_nvlink.yaml")
    p_exp.add_argument("--topologies", default=None)
    p_exp.add_argument("--regime", choices=["all", *ALL_REGIMES], default="all")
    p_exp.add_argument("--seed", type=int, default=42)
    p_exp.add_argument("--interactive-gpus", type=int, default=4)
    p_exp.add_argument("--borrow-queue-threshold-ms", type=float, default=150.0)
    p_exp.add_argument("--borrow-itl-pressure-ratio", type=float, default=0.60)
    p_exp.add_argument("--borrow-min-savings-ms", type=float, default=60.0)
    p_exp.add_argument("--lender-max-queue-ms", type=float, default=40.0)
    p_exp.add_argument("--lender-max-waiting-reqs", type=int, default=0)
    p_exp.add_argument("--lender-max-seq-util", type=float, default=0.65)
    p_exp.add_argument("--lender-max-hbm-util", type=float, default=0.75)
    p_exp.add_argument("--lender-max-itl-ratio", type=float, default=0.50)
    p_exp.add_argument("--sample-interval-ms", type=float, default=500.0)
    p_exp.add_argument("--open-loop", action="store_true")
    p_exp.add_argument("--out", default=None)
    p_exp.set_defaults(func=_cmd_turn_experiment)

    p_abl = sub.add_parser(
        "ablation-ladder",
        help="One-variable-at-a-time serving lever ablation over a shared observation window.",
    )
    p_abl.add_argument("--trace", required=True)
    p_abl.add_argument("--hardware", default="configs/hardware/h100_8x_nvlink.yaml")
    p_abl.add_argument("--closed-loop", action="store_true")
    p_abl.add_argument("--out", default=None)
    p_abl.set_defaults(func=_cmd_ablation_ladder)

    p_opt = sub.add_parser(
        "optimize-fleet",
        help="Compute hardware roofline ceiling and search optimal fleet topology for a trace.",
    )
    p_opt.add_argument("--trace", default=None)
    p_opt.add_argument("--regime", choices=[*ALL_REGIMES], default="asymmetric_peak")
    p_opt.add_argument("--seed", type=int, default=42)
    p_opt.add_argument("--hardware", default="configs/hardware/h100_8x_nvlink.yaml")
    p_opt.add_argument("--open-loop", action="store_true")
    p_opt.add_argument("--out", default=None)
    p_opt.set_defaults(func=_cmd_optimize_fleet)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
