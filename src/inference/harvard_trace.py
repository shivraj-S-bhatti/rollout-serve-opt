"""Load the public Harvard MaDSys FreeInference agentic trace into TraceRequest records.

Source: https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace (CC BY 4.0).
Release files are ``release/<week>/traces/<day>.jsonl.zst`` with one agent session per line:
``{session_id, user_id, harness, start_ms, end_ms, requests: [{step, turn_index, step_trigger,
start_ms, end_ms, ttft_ms, model, provider_tokens: {prompt, completion, cached}, block_ids,
tool_calls: [{latency_ms, subagent, ...}], ...}]}``.

Mapping onto the simulator schema:
- ``(session_id, turn_index)`` -> ``user_turn_id``; requests of one turn chain via ``parent_request_id``.
- ``t_pause_ms`` on a call = ``max(0, next.start_ms - this.end_ms)`` within the same turn (the tool gap
  the simulator waits after this call completes in closed-loop replay). The last call of a turn gets 0.
- ``block_ids`` are chained 16-token blocks local to one week. The simulator caches 64-token blocks, so
  every 4th chained id is kept (id ``4k+3`` identifies the whole prefix up to ``64(k+1)`` tokens) and
  prefixed with the week so ids stay globally unique.
- Subagent sessions nested under a tool call are flattened as their own sessions.
- The trace has no final-answer quality oracle, so ``task_ok`` is always True: turn "validity" from a
  replay means on-time completion only.
"""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator

from inference.schema import TraceRequest

HARVARD_BLOCK_TOKENS = 16
SIM_BLOCK_TOKENS = 64
PROVENANCE = "Public trace replay (harvardMadsys/freeinference_agentic_trace, CC BY 4.0)"


def _open_text(path: Path) -> io.TextIOBase:
    if path.suffix == ".zst":
        try:
            import zstandard
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise RuntimeError("Reading .zst traces needs `pip install zstandard`.") from exc
        raw = path.open("rb")
        return io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _iter_sessions(path: Path) -> Iterator[dict[str, Any]]:
    with _open_text(path) as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _flatten_subagents(session: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield session
    n = 0
    for req in session.get("requests") or []:
        for call in req.get("tool_calls") or []:
            sub = call.get("subagent") if isinstance(call, dict) else None
            if isinstance(sub, dict) and sub.get("requests"):
                sub = dict(sub)
                sub.setdefault("session_id", f"{session.get('session_id')}/sub{n}")
                sub.setdefault("week", session.get("week"))
                n += 1
                yield from _flatten_subagents(sub)


def _tokens(req: dict[str, Any]) -> tuple[int, int]:
    pt = req.get("provider_tokens") or {}
    inp = pt.get("prompt", req.get("input_tokens"))
    out = pt.get("completion", req.get("output_tokens"))
    if inp is None:
        inp = len(req.get("block_ids") or []) * HARVARD_BLOCK_TOKENS
    return max(1, int(inp or 1)), max(1, int(out or 1))


def _sim_blocks(req: dict[str, Any], week: str) -> list[str]:
    ids = req.get("block_ids", req.get("hash_ids", req.get("prefix_blocks"))) or []
    if isinstance(ids, str):  # the HF viewer redacts block ids to a string
        return []
    step = SIM_BLOCK_TOKENS // HARVARD_BLOCK_TOKENS
    return [f"hv:{week}:{b}" for b in ids[step - 1 :: step]]


def _session_to_requests(
    session: dict[str, Any],
    *,
    ttft_sla_ms: float,
    itl_sla_ms: float,
    region: str,
    model_revision: str,
    turn_deadline_ms: float | None,
) -> list[TraceRequest]:
    sid = str(session["session_id"])
    week = str(session.get("week") or "w")
    turns: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for req in sorted(session.get("requests") or [], key=lambda r: (r.get("start_ms", 0), r.get("step", 0))):
        turns[int(req.get("turn_index", 0))].append(req)

    out: list[TraceRequest] = []
    for turn_index, calls in sorted(turns.items()):
        turn_id = f"{sid}:t{turn_index}"
        prev_id: str | None = None
        for i, req in enumerate(calls):
            nxt = calls[i + 1] if i + 1 < len(calls) else None
            pause = max(0.0, float(nxt["start_ms"]) - float(req["end_ms"])) if nxt else 0.0
            inp, osl = _tokens(req)
            rid = f"{turn_id}:s{req.get('step', i)}"
            out.append(
                TraceRequest(
                    request_id=rid,
                    session_id=sid,
                    model_revision=model_revision,
                    region=region,
                    turn_idx=turn_index,
                    user_turn_id=turn_id,
                    call_idx=i,
                    parent_request_id=prev_id,
                    workload_class="tool_agent",
                    arrival_ms=float(req["start_ms"]),
                    t_pause_ms=round(pause, 3),
                    input_tokens=inp,
                    output_tokens=osl,
                    prefix_block_hashes=_sim_blocks(req, week),
                    ttft_sla_ms=ttft_sla_ms,
                    itl_sla_ms=itl_sla_ms,
                    turn_deadline_ms=turn_deadline_ms,
                )
            )
            prev_id = rid
    return out


def _rebase(reqs: list[TraceRequest]) -> list[TraceRequest]:
    if not reqs:
        return reqs
    t0 = min(r.arrival_ms for r in reqs)
    return sorted(
        (r.model_copy(update={"arrival_ms": round(r.arrival_ms - t0, 3)}) for r in reqs),
        key=lambda r: (r.arrival_ms, r.request_id),
    )


def load_harvard_agentic_jsonl(
    path: str | Path,
    *,
    max_sessions: int | None = None,
    ttft_sla_ms: float = 1200.0,
    itl_sla_ms: float = 65.0,
    region: str = "eu-west",
    model_revision: str = "model_r1",
    turn_deadline_ms: float | None = None,
    include_subagents: bool = True,
) -> list[TraceRequest]:
    """Parse nested session JSONL (optionally ``.zst``) into closed-loop TraceRequests, rebased to t=0."""
    reqs: list[TraceRequest] = []
    for n, top in enumerate(_iter_sessions(Path(path))):
        if max_sessions is not None and n >= max_sessions:
            break
        sessions: Iterable[dict[str, Any]] = _flatten_subagents(top) if include_subagents else [top]
        for s in sessions:
            reqs.extend(
                _session_to_requests(
                    s,
                    ttft_sla_ms=ttft_sla_ms,
                    itl_sla_ms=itl_sla_ms,
                    region=region,
                    model_revision=model_revision,
                    turn_deadline_ms=turn_deadline_ms,
                )
            )
    return _rebase(reqs)


def _read_rows(path: Path) -> list[dict[str, Any]]:
    name = path.name
    if name.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("Reading Parquet needs `pip install pyarrow`; or export the rows to CSV/JSONL.") from exc
        return pq.read_table(path).to_pylist()
    if name.endswith(".csv"):
        with path.open(newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    return list(_iter_sessions(path))


def load_harvard_tabular(
    path: str | Path,
    *,
    max_sessions: int | None = None,
    ttft_sla_ms: float = 1200.0,
    itl_sla_ms: float = 65.0,
    region: str = "eu-west",
    model_revision: str = "model_r1",
    turn_deadline_ms: float | None = None,
) -> list[TraceRequest]:
    """Parse flattened request rows (one LLM request per row: CSV, JSONL or Parquet).

    Each row needs ``session_id``, ``turn_index``, ``start_ms``, ``end_ms`` and token counts as either
    ``prompt_tokens``/``completion_tokens``, ``input_tokens``/``output_tokens`` or a ``provider_tokens``
    mapping. ``block_ids`` (list or JSON string) is optional.
    """
    by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _read_rows(Path(path)):
        r = dict(row)
        if "provider_tokens" not in r and "prompt_tokens" in r:
            r["provider_tokens"] = {"prompt": r["prompt_tokens"], "completion": r.get("completion_tokens")}
        if isinstance(r.get("block_ids"), str) and r["block_ids"].startswith("["):
            r["block_ids"] = json.loads(r["block_ids"])
        for k in ("turn_index", "step"):
            if k in r and r[k] not in (None, ""):
                r[k] = int(r[k])
        by_session[str(r["session_id"])].append(r)

    reqs: list[TraceRequest] = []
    for n, (sid, rows) in enumerate(by_session.items()):
        if max_sessions is not None and n >= max_sessions:
            break
        week = str(rows[0].get("week") or "w")
        reqs.extend(
            _session_to_requests(
                {"session_id": sid, "week": week, "requests": rows},
                ttft_sla_ms=ttft_sla_ms,
                itl_sla_ms=itl_sla_ms,
                region=region,
                model_revision=model_revision,
                turn_deadline_ms=turn_deadline_ms,
            )
        )
    return _rebase(reqs)


def write_sample_harvard_fixture(path: str | Path) -> Path:
    """Write a tiny deterministic fixture in the real release schema (2 sessions, 1 nested subagent)."""

    def blocks(ns: int, n16: int) -> list[int]:
        return [ns * 100_000 + i for i in range(n16)]

    def req(step, turn, trig, start, end, prompt, completion, n16, ns, tools=()):
        return {
            "step": step,
            "turn_index": turn,
            "step_trigger": trig,
            "link_reason": None if step == 0 else ("tool_call_id" if trig == "tool" else "assistant_message"),
            "start_ms": start,
            "end_ms": end,
            "ttft_ms": 400,
            "model": "model-x",
            "provider": "A",
            "stream": True,
            "provider_tokens": {"prompt": prompt, "completion": completion, "cached": 0},
            "finish_reason": "tool_calls" if tools else "stop",
            "mutation": None if step == 0 else {"transition": "append", "cause": None},
            "block_ids": blocks(ns, n16),
            "tool_calls": list(tools),
        }

    def tool(latency, subagent=None):
        return {"call_index": 0, "name": "terminal", "category": "*Interpreter", "outcome": "success",
                "result_tokens": 120, "latency_ms": latency, "subagent": subagent}

    t0 = 1_788_000_000_000
    sub = {
        "session_id": "sessA/sub0",
        "harness": "claude-code",
        "start_ms": t0 + 2_100,
        "end_ms": t0 + 3_000,
        "requests": [req(0, 0, "user", t0 + 2_100, t0 + 2_600, 900, 60, 56, 3)],
    }
    sessions = [
        {
            "week": "2026-08-30_2026-09-05", "day": "2026-08-30", "session_id": "sessA", "user_id": "u1",
            "harness": "claude-code", "start_ms": t0, "end_ms": t0 + 20_000,
            "requests": [
                # turn 0: three model calls separated by two tool gaps (1500 ms, 2500 ms)
                req(0, 0, "user", t0, t0 + 1_000, 2_048, 120, 128, 1, [tool(1_400)]),
                req(1, 0, "tool", t0 + 2_500, t0 + 3_300, 2_400, 90, 150, 1, [tool(2_300, sub)]),
                req(2, 0, "tool", t0 + 5_800, t0 + 6_500, 2_700, 200, 168, 1),
                # turn 1: user returns after think time, one call
                req(3, 1, "user", t0 + 15_000, t0 + 16_000, 3_000, 150, 187, 1),
            ],
        },
        {
            "week": "2026-08-30_2026-09-05", "day": "2026-08-30", "session_id": "sessB", "user_id": "u2",
            "harness": "hermes", "start_ms": t0 + 500, "end_ms": t0 + 9_000,
            "requests": [
                req(0, 0, "user", t0 + 500, t0 + 1_200, 1_024, 80, 64, 2, [tool(900)]),
                req(1, 0, "tool", t0 + 2_200, t0 + 2_900, 1_300, 70, 81, 2),
            ],
        },
    ]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(s, sort_keys=True) + "\n" for s in sessions), encoding="utf-8")
    return p
