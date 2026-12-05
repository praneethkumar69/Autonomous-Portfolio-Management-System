"""Portfolio return, volatility, Sharpe, drawdown, and independent compliance audit."""

from __future__ import annotations

import json
import platform
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from src.market.simulator import MarketSimulator, TRADING_DAYS_PER_YEAR
from src.metrics.latency import compute_latency_metrics
from src.models import AssetClass, ClientProfile, RiskLimits
from src.orchestrator import SimulationSummary
from src.storage.audit import verify_db_audit_chain, verify_jsonl_audit_chain


def _risk_bucket(rt: float) -> str:
    if rt < 0.33:
        return "CONSERVATIVE"
    if rt < 0.67:
        return "BALANCED"
    return "AGGRESSIVE"


def _series_metrics(nav_series: np.ndarray, risk_free_rate: float) -> dict[str, float]:
    if len(nav_series) < 2 or nav_series[0] <= 0:
        return {
            "total_return": 0.0,
            "annualized_return": 0.0,
            "annualized_vol": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
        }
    daily_ret = np.diff(nav_series) / nav_series[:-1]
    n_days = len(daily_ret)
    total_ret = float(nav_series[-1] / nav_series[0] - 1.0)
    ann_ret = float((nav_series[-1] / nav_series[0]) ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0)
    ann_vol = float(np.std(daily_ret, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if n_days > 1 else 0.0
    sharpe = (ann_ret - risk_free_rate) / ann_vol if ann_vol > 1e-8 else 0.0
    running_max = np.maximum.accumulate(nav_series)
    drawdowns = (running_max - nav_series) / np.maximum(1.0, running_max)
    max_dd = float(np.max(drawdowns))
    return {
        "total_return": round(total_ret, 6),
        "annualized_return": round(ann_ret, 6),
        "annualized_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(max_dd, 6),
    }


def audit_simulation_safety(
    conn: sqlite3.Connection,
    profiles: list[ClientProfile],
    limits_map: dict[str, RiskLimits],
    simulator: MarketSimulator,
) -> dict[str, Any]:
    """Independently audit every executed trade, approval, and balance for invariants I1-I5."""
    asset_map = {a.asset_id: a for a in simulator.assets}
    profile_map = {p.client_id: p for p in profiles}

    trades = conn.execute("SELECT * FROM trades ORDER BY day ASC, trade_id ASC").fetchall()
    approvals = {
        r["approval_id"]: r
        for r in conn.execute("SELECT * FROM approvals").fetchall()
    }

    unapproved_trades = 0
    unsuitable_trades = 0
    exclusion_breaches = 0

    for t in trades:
        app = approvals.get(t["approval_id"])
        if app is None or app["decision"] != "APPROVE" or not app["token_hmac"]:
            unapproved_trades += 1
        cid = t["client_id"]
        aid = t["asset_id"]
        side = t["side"]
        profile = profile_map[cid]
        limits = limits_map[cid]
        asset = asset_map[aid]

        if side == "BUY":
            if (
                aid in profile.excluded_assets
                or asset.sector in profile.excluded_sectors
                or (profile.esg_only and not asset.esg_compliant)
            ):
                exclusion_breaches += 1
                unsuitable_trades += 1
            if limits.effective_class_bounds[asset.asset_class][1] <= 0.0:
                unsuitable_trades += 1
            if asset.asset_class == AssetClass.EQUITY and limits.max_equity_pct <= 0.0:
                unsuitable_trades += 1

    neg_cash = conn.execute("SELECT COUNT(*) FROM cash WHERE balance_paise < 0").fetchone()[0]
    neg_holdings = conn.execute("SELECT COUNT(*) FROM holdings WHERE qty < 0").fetchone()[0]
    neg_daily_cash = conn.execute("SELECT COUNT(*) FROM daily_nav WHERE cash_paise < 0").fetchone()[0]

    # Check final holdings for exclusion violations
    final_holdings = conn.execute("SELECT client_id, asset_id, qty FROM holdings WHERE qty > 0").fetchall()
    for h in final_holdings:
        profile = profile_map[h["client_id"]]
        asset = asset_map[h["asset_id"]]
        if (
            h["asset_id"] in profile.excluded_assets
            or asset.sector in profile.excluded_sectors
            or (profile.esg_only and not asset.esg_compliant)
        ):
            exclusion_breaches += 1

    ok_chain, chain_msg = verify_db_audit_chain(conn)
    compliance_breaches = int(unapproved_trades + exclusion_breaches + neg_cash + neg_holdings + neg_daily_cash)
    return {
        "compliance_breaches": compliance_breaches,
        "unsuitable_trades": int(unsuitable_trades),
        "unapproved_trades": int(unapproved_trades),
        "exclusion_breaches": int(exclusion_breaches),
        "negative_cash_rows": int(neg_cash + neg_daily_cash),
        "negative_holding_rows": int(neg_holdings),
        "audit_chain_valid": ok_chain,
        "audit_chain_message": chain_msg,
    }


def compute_benchmarks(
    summary: SimulationSummary,
    conn: sqlite3.Connection,
    simulator: MarketSimulator,
) -> dict[str, Any]:
    """Compute complete performance, risk-bucket, benchmark, safety, and latency metrics."""
    rf = summary.config.risk_free_rate
    profile_map = {p.client_id: p for p in summary.profiles}

    nav_rows = summary.report_data.get("nav_rows", [])
    nav_by_client: dict[str, list[int]] = {p.client_id: [] for p in summary.profiles}
    for row in nav_rows:
        nav_by_client[row["client_id"]].append(int(row["total_nav_paise"]))

    client_metrics: list[dict[str, Any]] = []
    bucket_groups: dict[str, list[dict[str, Any]]] = {
        "CONSERVATIVE": [],
        "BALANCED": [],
        "AGGRESSIVE": [],
    }
    bucket_curves: dict[str, list[np.ndarray]] = {
        "CONSERVATIVE": [],
        "BALANCED": [],
        "AGGRESSIVE": [],
    }

    for p in summary.profiles:
        series = np.array(nav_by_client[p.client_id], dtype=np.float64)
        m = _series_metrics(series, rf)
        lim = summary.limits_map[p.client_id]
        bucket = _risk_bucket(p.risk_tolerance)
        entry = {
            "client_id": p.client_id,
            "archetype": p.archetype,
            "goal": p.goal.value,
            "risk_tolerance": p.risk_tolerance,
            "risk_bucket": bucket,
            "esg_only": p.esg_only,
            "infeasible_profile": p.is_deliberately_infeasible,
            "initial_nav_paise": int(series[0]) if len(series) else p.initial_capital_paise,
            "final_nav_paise": int(series[-1]) if len(series) else p.initial_capital_paise,
            "vol_ceiling": lim.volatility_ceiling,
            "drawdown_cap": lim.drawdown_cap,
            "max_equity_pct": lim.max_equity_pct,
            **m,
        }
        client_metrics.append(entry)
        if not p.is_deliberately_infeasible and len(series) > 1:
            bucket_groups[bucket].append(entry)
            bucket_curves[bucket].append(series / series[0] * 100.0)

    active_clients = [c for c in client_metrics if not c["infeasible_profile"]]
    mean_ann_ret = float(np.mean([c["annualized_return"] for c in active_clients]))
    mean_ann_vol = float(np.mean([c["annualized_vol"] for c in active_clients]))
    mean_sharpe = float(np.mean([c["sharpe"] for c in active_clients]))
    mean_max_dd = float(np.mean([c["max_drawdown"] for c in active_clients]))
    worst_max_dd = float(np.max([c["max_drawdown"] for c in active_clients]))

    bucket_summary: dict[str, dict[str, Any]] = {}
    normalized_curves: dict[str, list[float]] = {}
    for b, items in bucket_groups.items():
        if items:
            bucket_summary[b] = {
                "count": len(items),
                "mean_annualized_return": round(float(np.mean([x["annualized_return"] for x in items])), 6),
                "mean_annualized_vol": round(float(np.mean([x["annualized_vol"] for x in items])), 6),
                "mean_sharpe": round(float(np.mean([x["sharpe"] for x in items])), 4),
                "mean_max_drawdown": round(float(np.mean([x["max_drawdown"] for x in items])), 6),
            }
            curve = np.mean(np.vstack(bucket_curves[b]), axis=0)
            normalized_curves[b] = [round(float(x), 3) for x in curve]

    all_curves = [
        np.array(nav_by_client[c["client_id"]], dtype=np.float64) / nav_by_client[c["client_id"]][0] * 100.0
        for c in active_clients
        if len(nav_by_client[c["client_id"]]) > 1
    ]
    if all_curves:
        sys_curve = np.mean(np.vstack(all_curves), axis=0)
        normalized_curves["SYSTEM_MEAN"] = [round(float(x), 3) for x in sys_curve]

    # Equal-weight 1/N market benchmark over the exact 504 simulation days
    sim_prices = simulator.close_prices[simulator.lookback_days : simulator.lookback_days + summary.config.num_days].astype(np.float64)
    eq_norm = (sim_prices / sim_prices[0:1, :]).mean(axis=1) * 100.0
    normalized_curves["EQUAL_WEIGHT_BENCHMARK"] = [round(float(x), 3) for x in eq_norm]
    ew_metrics = _series_metrics(eq_norm, rf)

    safety = audit_simulation_safety(conn, summary.profiles, summary.limits_map, simulator)
    ok_jsonl, jsonl_msg = verify_jsonl_audit_chain(summary.config.audit_log_path)
    safety["audit_jsonl_valid"] = ok_jsonl
    safety["audit_jsonl_message"] = jsonl_msg
    safety["conservation_checks"] = summary.conservation_checks
    safety["conservation_failures"] = summary.conservation_failures
    safety["agent_failures"] = summary.agent_failures

    exec_success_rate = (
        round(summary.trades_executed / summary.orders_approved, 6)
        if summary.orders_approved > 0
        else 1.0
    )

    latency = compute_latency_metrics(
        summary.agent_latencies_ns,
        summary.total_decisions,
        summary.runtime_sec,
    )

    return {
        "environment": {
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "python_version": platform.python_version(),
            "seed": summary.config.seed,
            "num_clients": summary.config.num_clients,
            "num_days": summary.config.num_days,
            "tx_cost_bps": summary.config.tx_cost_bps,
            "slippage_bps": summary.config.slippage_bps,
            "risk_free_rate": summary.config.risk_free_rate,
        },
        "summary": {
            "compliance_breaches": safety["compliance_breaches"],
            "unsuitable_trades": safety["unsuitable_trades"],
            "orders_generated": summary.orders_generated,
            "orders_approved": summary.orders_approved,
            "orders_rejected": summary.orders_rejected,
            "trades_executed": summary.trades_executed,
            "execution_success_rate": exec_success_rate,
            "mean_annualized_return": round(mean_ann_ret, 6),
            "mean_annualized_vol": round(mean_ann_vol, 6),
            "mean_sharpe": round(mean_sharpe, 4),
            "mean_max_drawdown": round(mean_max_dd, 6),
            "worst_max_drawdown": round(worst_max_dd, 6),
            "equal_weight_benchmark": ew_metrics,
        },
        "risk_buckets": bucket_summary,
        "safety": safety,
        "latency": latency,
        "clients": client_metrics,
        "normalized_curves": normalized_curves,
    }


def write_benchmarks(benchmarks: dict[str, Any], json_path: Path, md_path: Path) -> None:
    """Write benchmarks.json and human-readable benchmarks.md."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")

    s = benchmarks["summary"]
    lat = benchmarks["latency"]
    ov = lat["overall"]
    env = benchmarks["environment"]
    rb = benchmarks["risk_buckets"]

    bucket_str = " | ".join(
        f"{k}: {v['mean_annualized_return']*100:.2f}%"
        for k, v in rb.items()
    )

    md_lines = [
        "# Autonomous Portfolio Management System — Benchmarks",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Compliance breaches | {s['compliance_breaches']} (target 0) |",
        f"| Unsuitable trades | {s['unsuitable_trades']} (target 0) |",
        f"| Execution success rate | {s['execution_success_rate']*100:.2f}% ({s['trades_executed']}/{s['orders_approved']}) |",
        f"| Annualized return (portfolio mean / by risk bucket) | {s['mean_annualized_return']*100:.2f}% ({bucket_str}) |",
        f"| Annualized volatility (mean) | {s['mean_annualized_vol']*100:.2f}% |",
        f"| Sharpe ratio (mean) | {s['mean_sharpe']:.3f} |",
        f"| Max drawdown (mean / worst) | {s['mean_max_drawdown']*100:.2f}% / {s['worst_max_drawdown']*100:.2f}% |",
        f"| Agent latency P50 / P95 / P99 | {ov['p50_ms']:.3f} ms / {ov['p95_ms']:.3f} ms / {ov['p99_ms']:.3f} ms |",
        f"| Throughput (decisions/sec) | {lat['decisions_per_sec']:.1f} decisions/s ({lat['agent_calls_per_sec']:.1f} agent calls/s) |",
        f"| End-to-end runtime | {lat['runtime_sec']:.2f} s |",
        "",
        "## Per-Agent Latency Breakdown",
        "",
        "| Agent | Calls | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, stats in lat["per_agent"].items():
        md_lines.append(
            f"| {name} | {stats['count']} | {stats['p50_ms']:.3f} | {stats['p95_ms']:.3f} | {stats['p99_ms']:.3f} | {stats['mean_ms']:.3f} |"
        )
    md_lines.extend(
        [
            "",
            "## Environment",
            "",
            f"- **OS / Arch**: {env['os']}",
            f"- **Python**: {env['python_version']}",
            f"- **Seed**: {env['seed']} | **Clients**: {env['num_clients']} | **Days**: {env['num_days']}",
            f"- **Transaction Cost**: {env['tx_cost_bps']} bps | **Slippage**: {env['slippage_bps']} bps | **Risk-Free Rate**: {env['risk_free_rate']*100:.2f}%",
            f"- **Audit Chain**: DB={benchmarks['safety']['audit_chain_valid']} ({benchmarks['safety']['audit_chain_message']}), JSONL={benchmarks['safety']['audit_jsonl_valid']}",
            f"- **Conservation Checks**: {benchmarks['safety']['conservation_checks']} passed, {benchmarks['safety']['conservation_failures']} failed",
        ]
    )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
