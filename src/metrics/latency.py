"""Latency percentiles (P50/P95/P99) and throughput metrics."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_latency_metrics(
    agent_latencies_ns: dict[str, list[int]],
    total_decisions: int,
    runtime_sec: float,
) -> dict[str, Any]:
    """Compute P50/P95/P99 latencies in milliseconds and decision throughput."""
    per_agent: dict[str, dict[str, float | int]] = {}
    all_ns: list[int] = []

    for agent_name, samples in sorted(agent_latencies_ns.items()):
        if not samples:
            continue
        arr_ms = np.array(samples, dtype=np.float64) / 1_000_000.0
        all_ns.extend(samples)
        per_agent[agent_name] = {
            "count": int(len(samples)),
            "p50_ms": round(float(np.percentile(arr_ms, 50)), 4),
            "p95_ms": round(float(np.percentile(arr_ms, 95)), 4),
            "p99_ms": round(float(np.percentile(arr_ms, 99)), 4),
            "mean_ms": round(float(np.mean(arr_ms)), 4),
        }

    if all_ns:
        all_ms = np.array(all_ns, dtype=np.float64) / 1_000_000.0
        overall = {
            "total_agent_calls": int(len(all_ns)),
            "p50_ms": round(float(np.percentile(all_ms, 50)), 4),
            "p95_ms": round(float(np.percentile(all_ms, 95)), 4),
            "p99_ms": round(float(np.percentile(all_ms, 99)), 4),
            "mean_ms": round(float(np.mean(all_ms)), 4),
        }
    else:
        overall = {"total_agent_calls": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}

    safe_rt = max(1e-6, runtime_sec)
    return {
        "overall": overall,
        "per_agent": per_agent,
        "total_decisions": total_decisions,
        "decisions_per_sec": round(total_decisions / safe_rt, 2),
        "agent_calls_per_sec": round(overall["total_agent_calls"] / safe_rt, 2),
        "runtime_sec": round(runtime_sec, 3),
    }
