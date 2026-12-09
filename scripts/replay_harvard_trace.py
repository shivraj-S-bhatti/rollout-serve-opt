#!/usr/bin/env python3
"""Replay a Harvard MaDSys agentic trace slice through the simulator in closed loop.

Example (one downloaded day, first 200 sessions):
  python scripts/replay_harvard_trace.py \
    --trace freeinference_trace/release/2026-08-30_2026-09-05/traces/2026-08-30.jsonl.zst \
    --max-sessions 200 --out .artifacts/harvard_replay.json

Without --trace it replays the built-in schema-faithful fixture (offline smoke run).
Every arm is charged the same allocated GPUs over one shared observation window.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inference.cli import _load_hardware, _load_topologies  # noqa: E402
from inference.experiments import build_borrowing_topologies  # noqa: E402
from inference.harvard_trace import (  # noqa: E402
    PROVENANCE,
    load_harvard_agentic_jsonl,
    load_harvard_tabular,
    write_sample_harvard_fixture,
)
from inference.simulator import InferenceSimulator, normalize_sweep_window  # noqa: E402


def replay(trace, hardware, topologies, *, sample_interval_ms: float = 500.0) -> list:
    results = [
        InferenceSimulator(hardware, topo).run_detailed(
            trace, closed_loop=True, sample_interval_ms=sample_interval_ms
        )
        for topo in topologies
    ]
    return normalize_sweep_window(results)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", help="Nested session .jsonl/.jsonl.zst, or flattened .csv/.parquet rows")
    ap.add_argument("--max-sessions", type=int, default=None)
    ap.add_argument("--hardware", default=str(ROOT / "configs/hardware/h100_8x_nvlink.yaml"))
    ap.add_argument("--topologies", default="borrowing",
                    help="'borrowing' for the four paired pool policies, or a topology YAML file/dir")
    ap.add_argument("--sample-interval-ms", type=float, default=500.0)
    ap.add_argument("--out", default=str(ROOT / ".artifacts/harvard_replay.json"))
    args = ap.parse_args(argv)

    if args.trace:
        path = Path(args.trace)
        tabular = path.suffix in (".csv", ".parquet")
        loader = load_harvard_tabular if tabular else load_harvard_agentic_jsonl
        trace = loader(path, max_sessions=args.max_sessions)
        source = str(path)
    else:
        with tempfile.TemporaryDirectory() as td:
            trace = load_harvard_agentic_jsonl(write_sample_harvard_fixture(Path(td) / "sample.jsonl"))
        source = "built-in schema fixture (not real trace data)"

    hw = _load_hardware(args.hardware)
    topos = build_borrowing_topologies() if args.topologies == "borrowing" else _load_topologies(args.topologies)
    results = replay(trace, hw, topos, sample_interval_ms=args.sample_interval_ms)

    payload = {
        "provenance": PROVENANCE if args.trace else "Schema fixture smoke run",
        "trace_source": source,
        "hardware": hw.name,
        "calibration_source": hw.coeffs.calibration_source,
        "closed_loop": True,
        "num_requests": len(trace),
        "num_user_turns": len({r.user_turn_id for r in trace}),
        "results": [r.model_dump() for r in results],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for r in results:
        tm = r.turn_metrics
        print(f"{r.metrics.topology_name:28s} on-time turns {tm.on_time_valid_turns}/{tm.total_user_turns}"
              f"  {tm.valid_turns_per_allocated_gpu_hr:>10.1f} turns/GPU-hr")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
