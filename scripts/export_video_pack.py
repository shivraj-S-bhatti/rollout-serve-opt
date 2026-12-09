#!/usr/bin/env python3
"""Write the inference-capacity video data pack (Beat 1-5 CSVs + video_numbers_summary.md)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inference.reporting import export_video_pack  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / ".artifacts/video_pack"))
    ap.add_argument("--sweep", default=str(ROOT / "reports/sweep_nvlink.json"))
    ap.add_argument("--turn-capacity", default=str(ROOT / "reports/turn_capacity_h100.json"))
    ap.add_argument("--ablation", default=str(ROOT / ".artifacts/ablation_h100.json"))
    ap.add_argument("--replay", default=None, help="JSON written by scripts/replay_harvard_trace.py")
    args = ap.parse_args(argv)
    for p in export_video_pack(args.out, sweep_path=args.sweep, turn_path=args.turn_capacity,
                               ablation_path=args.ablation, replay_path=args.replay):
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
