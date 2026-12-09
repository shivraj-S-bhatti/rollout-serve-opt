import csv
from pathlib import Path

from inference.reporting import SYNTHETIC, export_video_pack

ROOT = Path(__file__).resolve().parents[2]


def _rows(p):
    with p.open() as fh:
        return list(csv.DictReader(fh))


def test_video_pack_numbers_and_provenance(tmp_path):
    written = export_video_pack(
        tmp_path,
        sweep_path=ROOT / "reports/sweep_nvlink.json",
        turn_path=ROOT / "reports/turn_capacity_h100.json",
        ablation_path=None,
    )
    names = {p.name for p in written}
    assert {"beat1_h100_negative_control.csv", "beat2_turn_vs_call_inflation.csv",
            "beat3_borrowing_four_regimes.csv", "beat4_timeline_asymmetric_peak.csv",
            "beat5_where_it_loses.csv", "video_numbers_summary.md"} <= names

    b1 = {r["metric"]: r for r in _rows(tmp_path / "beat1_h100_negative_control.csv")}
    assert b1["p99_ttft_ms"]["change_pct"] == "-13.59"
    assert b1["sla_qualified_output_tokens_per_gpu_hr"]["change_pct"] == "-0.36"

    b2 = _rows(tmp_path / "beat2_turn_vs_call_inflation.csv")
    for r in b2:
        parts = sum(int(r[k]) for k in ("on_time_valid_turns", "late_turns", "failed_turns", "rejected_turns"))
        assert parts == int(r["total_user_turns"])

    for name in names - {"video_numbers_summary.md"}:
        for r in _rows(tmp_path / name):
            assert r["provenance"] == SYNTHETIC
            assert r["calibration_source"] == "analytical_prior_uncalibrated"

    md = (tmp_path / "video_numbers_summary.md").read_text()
    assert "None of these are live-GPU measurements" in md
    assert "No public trace replay supplied" in md
