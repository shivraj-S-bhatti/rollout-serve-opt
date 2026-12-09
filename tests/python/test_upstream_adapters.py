"""Unit tests for BLIS v0.22.0 TraceV4 and AIPerf v0.14.0 Mooncake adapters and gap auditing."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from inference.harvard_trace import load_harvard_agentic_jsonl, write_sample_harvard_fixture
from inference.schema import TraceRequest
from inference.upstream_adapters import (
    export_aiperf_mooncake_jsonl,
    export_blis_trace_v4,
    inspect_upstream_adapter_gaps,
    validate_blis_trace_v4,
)


def test_blis_v4_export_and_validation_on_harvard_fixture(tmp_path: Path) -> None:
    fx = write_sample_harvard_fixture(tmp_path / "harvard.jsonl")
    reqs = load_harvard_agentic_jsonl(fx)

    summary = export_blis_trace_v4(reqs, tmp_path / "blis_v4")
    assert summary.validation_errors == []
    assert summary.num_records == len(reqs)
    assert summary.records_with_think_time > 0
    assert validate_blis_trace_v4(summary.header_path, summary.data_path) == []

    # Verify think_time_us shifted from parent call onto child call
    with Path(summary.data_path).open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(reqs)
    sess_a_rows = [r for r in rows if r["session_id"] == "sessA"]
    assert [int(r["round_index"]) for r in sess_a_rows] == [0, 1, 2, 3]
    # sessA turn 0 call 0 had 1500 ms gap to call 1 -> child row 1 carries 1_500_000 us
    assert int(sess_a_rows[1]["think_time_us"]) == 1_500_000


def test_blis_v4_handles_context_compaction_with_input_tokens_reset(tmp_path: Path) -> None:
    reqs = [
        TraceRequest(
            request_id="c0",
            session_id="s_comp",
            user_turn_id="t0",
            call_idx=0,
            workload_class="tool_agent",
            arrival_ms=0.0,
            t_pause_ms=500.0,
            input_tokens=4000,
            output_tokens=200,
            ttft_sla_ms=1200.0,
            itl_sla_ms=65.0,
        ),
        TraceRequest(
            request_id="c1",
            session_id="s_comp",
            user_turn_id="t0",
            call_idx=1,
            parent_request_id="c0",
            workload_class="tool_agent",
            arrival_ms=800.0,
            t_pause_ms=0.0,
            input_tokens=1500,  # compacted smaller than 4000 + 200
            output_tokens=100,
            ttft_sla_ms=1200.0,
            itl_sla_ms=65.0,
        ),
    ]
    summary = export_blis_trace_v4(reqs, tmp_path / "compact")
    assert summary.validation_errors == []
    assert summary.context_compactions == 1
    with Path(summary.data_path).open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["input_tokens_reset"] == ""
    assert int(rows[1]["input_tokens_reset"]) == 1500


def test_aiperf_mooncake_fixed_and_multiturn_exports(tmp_path: Path) -> None:
    fx = write_sample_harvard_fixture(tmp_path / "harvard.jsonl")
    reqs = load_harvard_agentic_jsonl(fx)

    fixed = export_aiperf_mooncake_jsonl(reqs, tmp_path / "mc_fixed.jsonl", mode="fixed_schedule")
    assert fixed.num_records == len(reqs)
    assert fixed.unique_hash_ids > 0
    rows_fixed = [json.loads(line) for line in Path(fixed.output_path).read_text().splitlines()]
    assert all(isinstance(r["timestamp"], int) and isinstance(r["input_length"], int) for r in rows_fixed)
    assert all(isinstance(h, int) for r in rows_fixed for h in r.get("hash_ids", []))

    mt = export_aiperf_mooncake_jsonl(reqs, tmp_path / "mc_mt.jsonl", mode="multiturn")
    assert mt.num_sessions == 3  # sessA, sessA/sub0, sessB
    rows_mt = [json.loads(line) for line in Path(mt.output_path).read_text().splitlines()]
    delayed = [r for r in rows_mt if "delay" in r]
    assert any(r["delay"] == 1500 for r in delayed)


def test_adapter_gap_audit_detects_subagents_and_multicall_turns(tmp_path: Path) -> None:
    fx = write_sample_harvard_fixture(tmp_path / "harvard.jsonl")
    reqs = load_harvard_agentic_jsonl(fx)
    report = inspect_upstream_adapter_gaps(reqs)
    assert report.total_requests == 7
    assert report.subagent_sessions == 1
    assert report.multi_call_turns == 2
    assert len(report.blis_v022_gaps) >= 4
    assert len(report.aiperf_v014_gaps) >= 3
