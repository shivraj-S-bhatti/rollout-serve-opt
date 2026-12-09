import csv
import json

from inference.experiments import build_borrowing_topologies
from inference.harvard_trace import load_harvard_agentic_jsonl, load_harvard_tabular, write_sample_harvard_fixture
from inference.schema import HardwareProfile
from inference.simulator import InferenceSimulator, normalize_sweep_window

import yaml
from pathlib import Path

HW = Path(__file__).resolve().parents[2] / "configs/hardware/h100_8x_nvlink.yaml"


def _by_id(reqs):
    return {r.request_id: r for r in reqs}


def test_nested_sessions_turns_pauses_and_rebase(tmp_path):
    reqs = load_harvard_agentic_jsonl(write_sample_harvard_fixture(tmp_path / "s.jsonl"))
    by = _by_id(reqs)
    # 2 top-level sessions + 1 flattened subagent; sessA has turns 0 and 1
    assert {r.user_turn_id for r in reqs} == {"sessA:t0", "sessA:t1", "sessB:t0", "sessA/sub0:t0"}
    assert min(r.arrival_ms for r in reqs) == 0.0
    a0, a1, a2 = by["sessA:t0:s0"], by["sessA:t0:s1"], by["sessA:t0:s2"]
    assert [a0.call_idx, a1.call_idx, a2.call_idx] == [0, 1, 2]
    assert a1.parent_request_id == a0.request_id and a2.parent_request_id == a1.request_id
    assert (a0.t_pause_ms, a1.t_pause_ms, a2.t_pause_ms) == (1500.0, 2500.0, 0.0)
    assert by["sessA:t1:s3"].parent_request_id is None  # a new user turn is not chained
    assert a0.input_tokens == 2048 and a0.output_tokens == 120
    # 16-token chained blocks -> 64-token sim blocks; the shared turn prefix is preserved
    assert len(a0.prefix_block_hashes) == 128 // 4
    assert a1.prefix_block_hashes[: len(a0.prefix_block_hashes)] == a0.prefix_block_hashes
    assert all(r.task_ok for r in reqs)


def test_tabular_rows_match_nested(tmp_path):
    nested = load_harvard_agentic_jsonl(write_sample_harvard_fixture(tmp_path / "s.jsonl"), include_subagents=False)
    rows = []
    for line in (tmp_path / "s.jsonl").read_text().splitlines():
        s = json.loads(line)
        for r in s["requests"]:
            rows.append({"session_id": s["session_id"], "week": s["week"], "step": r["step"],
                         "turn_index": r["turn_index"], "start_ms": r["start_ms"], "end_ms": r["end_ms"],
                         "prompt_tokens": r["provider_tokens"]["prompt"],
                         "completion_tokens": r["provider_tokens"]["completion"],
                         "block_ids": json.dumps(r["block_ids"])})
    with (tmp_path / "rows.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    flat = load_harvard_tabular(tmp_path / "rows.csv")
    key = lambda r: (r.request_id, r.arrival_ms, r.t_pause_ms, r.parent_request_id, r.input_tokens,
                     r.output_tokens, tuple(r.prefix_block_hashes))
    assert sorted(map(key, flat)) == sorted(map(key, nested))


def test_closed_loop_replay_end_to_end(tmp_path):
    reqs = load_harvard_agentic_jsonl(write_sample_harvard_fixture(tmp_path / "s.jsonl"))
    hw = HardwareProfile(**yaml.safe_load(HW.read_text()))
    results = normalize_sweep_window(
        [InferenceSimulator(hw, t).run_detailed(reqs, closed_loop=True, sample_interval_ms=500.0)
         for t in build_borrowing_topologies()]
    )
    windows = {r.turn_metrics.common_window_s for r in results}
    assert len(windows) == 1
    for r in results:
        tm = r.turn_metrics
        assert tm.total_user_turns == 4
        assert tm.on_time_valid_turns + tm.late_turns + tm.failed_turns + tm.rejected_turns == 4
        assert r.metrics.completed_requests == len(reqs)
        assert any(p.active_tool_pauses > 0 for p in r.timeline)
