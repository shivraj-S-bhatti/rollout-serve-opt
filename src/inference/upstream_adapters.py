"""Schema-validated exporters and gap auditors for pinned BLIS v0.22.0 (TraceV4) and AIPerf v0.14.0."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from inference.schema import TraceRequest

BLIS_PIN = "inference-sim/inference-sim@v0.22.0 (3e95d7f8)"
AIPERF_PIN = "ai-dynamo/aiperf@v0.14.0"

# Exact required column order from BLIS v0.22.0 sim/workload/tracev2.go
BLIS_V4_REQUIRED_COLUMNS: tuple[str, ...] = (
    "request_id",
    "client_id",
    "tenant_id",
    "slo_class",
    "session_id",
    "round_index",
    "prefix_group",
    "prefix_length",
    "streaming",
    "input_tokens",
    "output_tokens",
    "text_tokens",
    "image_tokens",
    "audio_tokens",
    "video_tokens",
    "reason_ratio",
    "model",
    "deadline_us",
    "arrival_time_us",
    "first_chunk_time_us",
    "last_chunk_time_us",
    "status",
)
BLIS_V4_OPTIONAL_COLUMNS: tuple[str, ...] = (
    "slo_target_us",
    "adapter",
    "think_time_us",
    "input_tokens_reset",
    "phase",
)
BLIS_V4_VALID_STATUSES = frozenset({"ok", "error", "timeout", "incomplete"})
BLIS_V4_FORBIDDEN_CONVERTED_KEYS = frozenset({"kv_offload", "max_nodes_spanned", "router"})


class BlisExportSummary(BaseModel):
    """Summary of an exported BLIS v0.22.0 TraceV4 pair."""

    upstream_pin: str = BLIS_PIN
    header_path: str
    data_path: str
    num_records: int
    num_sessions: int
    context_compactions: int
    records_with_think_time: int
    validation_errors: list[str]


class AiperfExportSummary(BaseModel):
    """Summary of an exported AIPerf v0.14.0 mooncake_trace JSONL file."""

    upstream_pin: str = AIPERF_PIN
    mode: Literal["fixed_schedule", "multiturn"]
    output_path: str
    num_records: int
    num_sessions: int
    unique_hash_ids: int
    block_size_tokens: int


class AdapterGapReport(BaseModel):
    """Empirical inventory of trace semantics preserved vs dropped by upstream formats."""

    total_requests: int
    total_sessions: int
    total_user_turns: int
    multi_call_turns: int
    subagent_sessions: int
    requests_with_tool_pause: int
    requests_with_prefix_blocks: int
    cross_session_shared_block_requests: int
    context_shrink_events: int
    retry_requests: int
    non_default_regions: int
    task_quality_failures: int
    blis_v022_gaps: list[str]
    aiperf_v014_gaps: list[str]


def _common_prefix_len(a: list[str], b: list[str]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def inspect_upstream_adapter_gaps(
    requests: list[TraceRequest],
    *,
    block_size_tokens: int = 64,
) -> AdapterGapReport:
    """Measure exact trace properties and report concrete adapter gaps for BLIS v0.22.0 and AIPerf v0.14.0."""
    by_session: dict[str, list[TraceRequest]] = defaultdict(list)
    by_turn: dict[str, list[TraceRequest]] = defaultdict(list)
    block_owners: dict[str, set[str]] = defaultdict(set)

    for r in sorted(requests, key=lambda x: (x.arrival_ms, x.request_id)):
        by_session[r.session_id].append(r)
        by_turn[r.user_turn_id or r.request_id].append(r)
        for bh in r.prefix_block_hashes:
            block_owners[bh].add(r.session_id)

    cross_sess_reqs = sum(
        1
        for r in requests
        if any(len(block_owners[bh]) > 1 for bh in r.prefix_block_hashes)
    )

    shrink_events = 0
    for sess_reqs in by_session.values():
        prev_total = 0
        for idx, r in enumerate(sess_reqs):
            if idx > 0 and r.input_tokens < prev_total:
                shrink_events += 1
            prev_total = r.input_tokens + r.output_tokens

    subagent_sessions = sum(1 for sid in by_session if "/sub" in sid)
    multi_call_turns = sum(1 for calls in by_turn.values() if len(calls) > 1)
    retry_requests = sum(1 for r in requests if r.is_retry_of is not None)
    non_default_regions = len({r.region for r in requests if r.region != "default"})
    quality_failures = sum(1 for r in requests if not r.task_ok)

    blis_gaps = [
        "No native Harvard FreeInference converter in BLIS v0.22.0 (ships convert weka and convert otel only); requires TraceV4 YAML+CSV adapter.",
        f"TraceV4 enforces unique round_index per session_id: Harvard (turn_index, step) pairs ({multi_call_turns} multi-call turns) must be flattened into sequential session rounds, losing explicit user-turn grouping inside BLIS metrics.",
        f"Chained block_ids[] prefix trees flatten to a single (prefix_group, prefix_length) or linear context_growth=accumulate; cross-session shared prefixes ({cross_sess_reqs} reqs) lose exact multi-branch block reuse fidelity.",
        f"BLIS convert weka skips/refuses nested subagent fan-out ({subagent_sessions} subagent sessions observed here) — flattened as independent sessions by our adapter.",
        f"No built-in user_turn_id retry deduplication ({retry_requests} retries), final-answer task_ok quality oracle ({quality_failures} failures), or multi-pool region/tenant borrowing gates.",
        f"Real Harvard context lengths often exceed single-GPU 32k-43k KV budgets (same caveat BLIS convert_weka.go notes at p50~110k); requires explicit max_model_len/TP sizing or honest unservable rejection counts.",
    ]
    aiperf_gaps = [
        "AIPerf v0.14.0 tracelab loader expects flat uw-syfi rows (input_tokens_total, prefix_tokens, newly_append_tokens, timing_events), not Harvard nested session JSONL.",
        f"AIPerf mooncake_trace fixed_schedule defaults to block_size=512 (32x coarser than Harvard's 16-tok block_ids, 8x coarser than {block_size_tokens}-tok sim blocks) and requires integer hash_ids; pass --isl-block-size {block_size_tokens} when replaying.",
        "AIPerf mooncake_trace multiturn mode carries session_id + inter-turn delay (ms) cleanly, but does not preserve arbitrary subagent spawn/join trees without converting to WekaTrace format.",
        "AIPerf replays against a live endpoint (staging stopwatch), not an offline CPU policy twin; it still requires an external task-quality oracle and user-turn outcome joiner.",
    ]

    return AdapterGapReport(
        total_requests=len(requests),
        total_sessions=len(by_session),
        total_user_turns=len(by_turn),
        multi_call_turns=multi_call_turns,
        subagent_sessions=subagent_sessions,
        requests_with_tool_pause=sum(1 for r in requests if r.t_pause_ms > 0),
        requests_with_prefix_blocks=sum(1 for r in requests if r.prefix_block_hashes),
        cross_session_shared_block_requests=cross_sess_reqs,
        context_shrink_events=shrink_events,
        retry_requests=retry_requests,
        non_default_regions=non_default_regions,
        task_quality_failures=quality_failures,
        blis_v022_gaps=blis_gaps,
        aiperf_v014_gaps=aiperf_gaps,
    )


def export_blis_trace_v4(
    requests: list[TraceRequest],
    out_prefix: str | Path,
    *,
    session_context_growth: Literal["accumulate", "independent"] = "accumulate",
    model: str = "",
    block_size_tokens: int = 64,
    max_think_time_ms: float | None = 30_000.0,
) -> BlisExportSummary:
    """Export TraceRequests into a validated BLIS v0.22.0 TraceV4 pair (<prefix>.yaml + <prefix>.csv).

    Follows substrate/contracts/spec/trace/trace.go & validate.go:
    - trace_version: 4, time_unit: us, mode: converted (no deployment keys)
    - Unique integer request_id; unique sequential round_index per session_id
    - Parent's t_pause_ms shifts onto the child row's think_time_us column (BLIS convention)
    - In 'accumulate' mode, input_tokens stores new round delta and input_tokens_reset marks compactions
    """
    if not requests:
        raise ValueError("Cannot export empty trace to BLIS TraceV4.")

    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    header_path = Path(f"{prefix}.yaml")
    data_path = Path(f"{prefix}.csv")

    ordered = sorted(requests, key=lambda r: (r.arrival_ms, r.request_id))
    by_id = {r.request_id: r for r in ordered}
    by_session: dict[str, list[TraceRequest]] = defaultdict(list)
    for r in ordered:
        by_session[r.session_id].append(r)

    # Pre-compute per-session sequential round indices and context accumulation deltas
    round_meta: dict[str, dict[str, object]] = {}
    compactions = 0
    think_count = 0

    for sid, sess_reqs in by_session.items():
        prev_total_ctx = 0
        prev_hashes: list[str] = []
        for round_idx, r in enumerate(sess_reqs):
            # BLIS think_time_us sits on the child round (time waiting before this round starts)
            think_us: int | None = None
            if r.parent_request_id and r.parent_request_id in by_id:
                pause_ms = max(0.0, by_id[r.parent_request_id].t_pause_ms)
                if max_think_time_ms is not None:
                    pause_ms = min(pause_ms, max_think_time_ms)
                think_us = int(round(pause_ms * 1000.0))
                think_count += 1
            elif round_idx > 0:
                prev_r = sess_reqs[round_idx - 1]
                pause_ms = max(0.0, prev_r.t_pause_ms)
                if max_think_time_ms is not None:
                    pause_ms = min(pause_ms, max_think_time_ms)
                think_us = int(round(pause_ms * 1000.0))
                think_count += 1

            reset_toks: int | None = None
            prefix_group = ""
            prefix_length = 0

            if session_context_growth == "accumulate":
                if round_idx == 0:
                    in_toks = r.input_tokens
                elif r.input_tokens < prev_total_ctx:
                    # Context compacted/reset: BLIS uses input_tokens_reset to restart session buffer
                    compactions += 1
                    reset_toks = r.input_tokens
                    in_toks = r.input_tokens
                else:
                    in_toks = max(1, r.input_tokens - prev_total_ctx)
                prev_total_ctx = r.input_tokens + r.output_tokens
            else:
                if round_idx > 0 and r.prefix_block_hashes and prev_hashes:
                    shared_blks = _common_prefix_len(prev_hashes, r.prefix_block_hashes)
                    prefix_length = min(r.input_tokens - 1, shared_blks * block_size_tokens)
                    if prefix_length > 0:
                        prefix_group = f"pg_{sid}"
                in_toks = max(1, r.input_tokens - prefix_length)
                prev_hashes = r.prefix_block_hashes

            round_meta[r.request_id] = {
                "round_index": round_idx,
                "prefix_group": prefix_group,
                "prefix_length": prefix_length,
                "input_tokens": in_toks,
                "think_time_us": think_us,
                "input_tokens_reset": reset_toks,
            }

    # Build BLIS v4 YAML header (mode: converted forbids kv_offload/max_nodes_spanned/router)
    slo_targets: dict[str, dict[str, float]] = {}
    for r in ordered:
        if r.workload_class not in slo_targets:
            slo_targets[r.workload_class] = {
                "ttft_ms": float(r.ttft_sla_ms),
                "itl_ms": float(r.itl_sla_ms),
            }

    header: dict[str, object] = {
        "trace_version": 4,
        "time_unit": "us",
        "mode": "converted",
        "goodput_slo_targets": slo_targets,
    }
    if session_context_growth == "accumulate":
        header["session_context_growth"] = "accumulate"

    header_path.write_text(yaml.safe_dump(header, sort_keys=False), encoding="utf-8")

    # Determine which optional columns are present (BLIS rule: omit unused optional columns)
    has_slo_target = True
    has_think = think_count > 0
    has_reset = compactions > 0
    columns = list(BLIS_V4_REQUIRED_COLUMNS)
    if has_slo_target:
        columns.append("slo_target_us")
    if has_think:
        columns.append("think_time_us")
    if has_reset:
        columns.append("input_tokens_reset")

    with data_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for req_num, r in enumerate(ordered):
            meta = round_meta[r.request_id]
            arrival_us = int(round(r.arrival_ms * 1000.0))
            deadline_us = (
                arrival_us + int(round(r.turn_deadline_ms * 1000.0))
                if r.turn_deadline_ms is not None
                else 0
            )
            row: dict[str, object] = {
                "request_id": req_num,
                "client_id": r.tenant_id,
                "tenant_id": r.tenant_id,
                "slo_class": r.workload_class,
                "session_id": r.session_id,
                "round_index": meta["round_index"],
                "prefix_group": meta["prefix_group"],
                "prefix_length": meta["prefix_length"],
                "streaming": "true",
                "input_tokens": meta["input_tokens"],
                "output_tokens": r.output_tokens,
                "text_tokens": meta["input_tokens"],
                "image_tokens": 0,
                "audio_tokens": 0,
                "video_tokens": 0,
                "reason_ratio": 0.0,
                "model": model,
                "deadline_us": deadline_us,
                "arrival_time_us": arrival_us,
                "first_chunk_time_us": 0,
                "last_chunk_time_us": 0,
                "status": "ok" if r.task_ok else "error",
            }
            if has_slo_target:
                row["slo_target_us"] = int(round(r.ttft_sla_ms * 1000.0))
            if has_think:
                row["think_time_us"] = "" if meta["think_time_us"] is None else meta["think_time_us"]
            if has_reset:
                row["input_tokens_reset"] = (
                    "" if meta["input_tokens_reset"] is None else meta["input_tokens_reset"]
                )
            writer.writerow(row)

    errors = validate_blis_trace_v4(header_path, data_path)
    return BlisExportSummary(
        header_path=str(header_path),
        data_path=str(data_path),
        num_records=len(ordered),
        num_sessions=len(by_session),
        context_compactions=compactions,
        records_with_think_time=think_count,
        validation_errors=errors,
    )


def validate_blis_trace_v4(header_path: str | Path, data_path: str | Path) -> list[str]:
    """Validate a BLIS v0.22.0 TraceV4 YAML+CSV pair against substrate/contracts/spec/trace/validate.go."""
    errors: list[str] = []
    header = yaml.safe_load(Path(header_path).read_text(encoding="utf-8")) or {}

    if header.get("trace_version") != 4:
        errors.append(f"header.trace_version must be 4, got {header.get('trace_version')}")
    if header.get("time_unit") not in ("ns", "nanoseconds", "us", "microseconds", "ms", "milliseconds", "s", "seconds"):
        errors.append(f"header.time_unit invalid: {header.get('time_unit')}")
    mode = header.get("mode")
    if mode not in ("generated", "replayed", "converted"):
        errors.append(f"header.mode invalid: {mode}")
    if mode == "converted":
        for forbidden in sorted(BLIS_V4_FORBIDDEN_CONVERTED_KEYS):
            if forbidden in header and header[forbidden] is not None:
                errors.append(f"header.{forbidden} forbidden when mode=converted")
    growth = header.get("session_context_growth")
    if growth not in (None, "", "accumulate"):
        errors.append(f"header.session_context_growth invalid: {growth}")

    seen_ids: set[int] = set()
    session_rounds: dict[str, set[int]] = defaultdict(set)

    with Path(data_path).open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cols = tuple(reader.fieldnames or ())
        if cols[: len(BLIS_V4_REQUIRED_COLUMNS)] != BLIS_V4_REQUIRED_COLUMNS:
            errors.append("CSV required columns do not match BLIS v4 exact column order")

        for idx, row in enumerate(reader):
            try:
                rid = int(row["request_id"])
                ridx = int(row["round_index"])
                arr = int(row["arrival_time_us"])
                dl = int(row["deadline_us"])
                inp = int(row["input_tokens"])
                out = int(row["output_tokens"])
                plen = int(row["prefix_length"])
            except (KeyError, ValueError) as exc:
                errors.append(f"row {idx}: parse error {exc}")
                continue

            if rid < 0 or rid in seen_ids:
                errors.append(f"row {idx}: invalid or duplicate request_id {rid}")
            seen_ids.add(rid)

            if ridx < 0 or inp < 0 or out < 0 or plen < 0 or arr < 0 or dl < 0:
                errors.append(f"row {idx}: negative integer field")
            if dl > 0 and arr > 0 and dl < arr:
                errors.append(f"row {idx}: deadline_us {dl} < arrival_time_us {arr}")
            if row.get("status") not in BLIS_V4_VALID_STATUSES:
                errors.append(f"row {idx}: invalid status {row.get('status')!r}")

            sid = row.get("session_id", "")
            if sid:
                if ridx in session_rounds[sid]:
                    errors.append(f"row {idx}: duplicate round_index {ridx} in session {sid!r}")
                session_rounds[sid].add(ridx)

            for opt_int in ("think_time_us", "input_tokens_reset", "slo_target_us"):
                val = row.get(opt_int)
                if val not in (None, ""):
                    if int(val) < 0:
                        errors.append(f"row {idx}: negative {opt_int} {val}")

    return errors


def export_aiperf_mooncake_jsonl(
    requests: list[TraceRequest],
    out_path: str | Path,
    *,
    mode: Literal["fixed_schedule", "multiturn"] = "multiturn",
    block_size_tokens: int = 64,
    max_delay_ms: float | None = 30_000.0,
) -> AiperfExportSummary:
    """Export TraceRequests into AIPerf v0.14.0 MooncakeTraceDatasetLoader JSONL format.

    - fixed_schedule: {"timestamp": <int ms>, "input_length": <int>, "output_length": <int>, "hash_ids": [<int>, ...]}
    - multiturn: {"session_id": <str>, "input_length": <int>, "output_length": <int>, "hash_ids": [<int>, ...], "delay": <int ms>}
    """
    if not requests:
        raise ValueError("Cannot export empty trace to AIPerf mooncake_trace JSONL.")

    ordered = sorted(requests, key=lambda r: (r.arrival_ms, r.request_id))
    by_id = {r.request_id: r for r in ordered}
    hash_to_int: dict[str, int] = {}

    def map_hashes(hashes: list[str]) -> list[int]:
        out: list[int] = []
        for h in hashes:
            if h not in hash_to_int:
                hash_to_int[h] = len(hash_to_int)
            out.append(hash_to_int[h])
        return out

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    seen_sessions: set[str] = set()
    first_in_session: set[str] = set()

    with dest.open("w", encoding="utf-8") as fh:
        for r in ordered:
            seen_sessions.add(r.session_id)
            int_hashes = map_hashes(r.prefix_block_hashes)
            if mode == "fixed_schedule":
                rec: dict[str, object] = {
                    "timestamp": int(round(r.arrival_ms)),
                    "input_length": r.input_tokens,
                    "output_length": r.output_tokens,
                }
                if int_hashes:
                    rec["hash_ids"] = int_hashes
            else:
                rec = {
                    "session_id": r.session_id,
                    "input_length": r.input_tokens,
                    "output_length": r.output_tokens,
                }
                if int_hashes:
                    rec["hash_ids"] = int_hashes
                if r.session_id not in first_in_session:
                    first_in_session.add(r.session_id)
                    rec["timestamp"] = int(round(r.arrival_ms))
                else:
                    delay_ms = 0.0
                    if r.parent_request_id and r.parent_request_id in by_id:
                        delay_ms = max(0.0, by_id[r.parent_request_id].t_pause_ms)
                    if max_delay_ms is not None:
                        delay_ms = min(delay_ms, max_delay_ms)
                    rec["delay"] = int(round(delay_ms))
            fh.write(json.dumps(rec) + "\n")

    return AiperfExportSummary(
        mode=mode,
        output_path=str(dest),
        num_records=len(ordered),
        num_sessions=len(seen_sessions),
        unique_hash_ids=len(hash_to_int),
        block_size_tokens=block_size_tokens,
    )
