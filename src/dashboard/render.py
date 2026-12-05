"""Generates self-contained static HTML dashboard with inline SVG and JS (zero CDN)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from src.market.assets import DEFAULT_ASSETS
from src.market.simulator import MarketSimulator
from src.models import AssetClass
from src.storage.audit import verify_db_audit_chain


def _downsample_series(values: list[float], step: int = 3) -> list[tuple[int, float]]:
    pts = [(i, values[i]) for i in range(0, len(values), step)]
    if values and pts[-1][0] != len(values) - 1:
        pts.append((len(values) - 1, values[-1]))
    return pts


def _svg_polyline_chart(
    series_map: dict[str, tuple[str, list[float]]],
    width: int = 860,
    height: int = 280,
    y_suffix: str = "",
) -> str:
    pad_l, pad_r, pad_t, pad_b = 58, 20, 22, 34
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_vals = [v for _, vals in series_map.values() for v in vals]
    if not all_vals:
        return "<svg width='100%' height='120'></svg>"
    y_min = min(all_vals)
    y_max = max(all_vals)
    if abs(y_max - y_min) < 1e-6:
        y_max = y_min + 1.0
    pad_y = (y_max - y_min) * 0.08
    y_lo, y_hi = y_min - pad_y, y_max + pad_y
    n_max = max(len(vals) for _, vals in series_map.values())

    grid = []
    for k in range(5):
        frac = k / 4.0
        yv = y_lo + (1.0 - frac) * (y_hi - y_lo)
        yp = pad_t + frac * plot_h
        grid.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" '
            f'stroke="#233044" stroke-dasharray="3,3" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">'
            f'{yv:.1f}{y_suffix}</text>'
        )

    for m in range(0, 25, 6):
        day_idx = min(n_max - 1, int(m * (n_max - 1) / 24)) if n_max > 1 else 0
        xp = pad_l + (day_idx / max(1, n_max - 1)) * plot_w
        grid.append(
            f'<text x="{xp:.1f}" y="{height - 8}" text-anchor="middle" fill="#94a3b8" font-size="11">M{m}</text>'
        )

    lines = []
    legend = []
    lx = pad_l
    for label, (color, vals) in series_map.items():
        if not vals:
            continue
        sampled = _downsample_series(vals, step=2)
        coords = []
        for idx, v in sampled:
            x = pad_l + (idx / max(1, len(vals) - 1)) * plot_w
            y = pad_t + (1.0 - (v - y_lo) / (y_hi - y_lo)) * plot_h
            coords.append(f"{x:.1f},{y:.1f}")
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{" ".join(coords)}"/>'
        )
        legend.append(
            f'<rect x="{lx}" y="4" width="12" height="12" rx="2" fill="{color}"/>'
            f'<text x="{lx + 16}" y="14" fill="#e2e8f0" font-size="11">{label}</text>'
        )
        lx += 16 + len(label) * 7 + 16

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="background:#0f172a;border-radius:8px;">'
        + "".join(grid)
        + "".join(lines)
        + "".join(legend)
        + "</svg>"
    )


def _svg_vol_vs_ceiling(clients: list[dict[str, Any]], width: int = 860, height: int = 230) -> str:
    pad_l, pad_r, pad_t, pad_b = 48, 16, 24, 28
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    active = [c for c in clients if not c.get("infeasible_profile")]
    if not active:
        return "<svg width='100%' height='120'></svg>"
    max_v = max(max(c["vol_ceiling"], c["annualized_vol"]) for c in active) * 1.15
    bar_w = plot_w / len(active)

    parts = [
        f'<rect x="{pad_l}" y="6" width="10" height="10" fill="#38bdf8"/>'
        f'<text x="{pad_l+14}" y="15" fill="#e2e8f0" font-size="11">Realized Ann. Vol</text>'
        f'<line x1="{pad_l+135}" y1="11" x2="{pad_l+152}" y2="11" stroke="#f59e0b" stroke-width="2.5"/>'
        f'<text x="{pad_l+156}" y="15" fill="#e2e8f0" font-size="11">Volatility Ceiling</text>'
    ]
    for idx, c in enumerate(active):
        x = pad_l + idx * bar_w + 1.5
        bw = max(2.0, bar_w - 3.0)
        h_real = (c["annualized_vol"] / max_v) * plot_h
        y_real = pad_t + plot_h - h_real
        y_ceil = pad_t + plot_h - (c["vol_ceiling"] / max_v) * plot_h
        color = "#38bdf8" if c["annualized_vol"] <= c["vol_ceiling"] else "#ef4444"
        parts.append(
            f'<rect x="{x:.1f}" y="{y_real:.1f}" width="{bw:.1f}" height="{h_real:.1f}" fill="{color}" opacity="0.88">'
            f'<title>{c["client_id"]}: realized={c["annualized_vol"]*100:.2f}%, ceiling={c["vol_ceiling"]*100:.2f}%</title></rect>'
        )
        parts.append(
            f'<line x1="{x:.1f}" y1="{y_ceil:.1f}" x2="{x + bw:.1f}" y2="{y_ceil:.1f}" stroke="#f59e0b" stroke-width="2.2"/>'
        )
    for k in range(5):
        frac = k / 4.0
        yv = (1.0 - frac) * max_v * 100.0
        yp = pad_t + frac * plot_h
        parts.append(
            f'<text x="{pad_l - 6}" y="{yp + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{yv:.0f}%</text>'
        )
    parts.append(
        f'<text x="{pad_l + plot_w/2:.1f}" y="{height - 6}" text-anchor="middle" fill="#94a3b8" font-size="11">Active Client Accounts (n={len(active)})</text>'
    )
    return f'<svg viewBox="0 0 {width} {height}" width="100%" style="background:#0f172a;border-radius:8px;">{"".join(parts)}</svg>'


def render_dashboard(
    benchmarks: dict[str, Any],
    db_path: Path,
    out_html_path: Path,
    simulator: MarketSimulator | None = None,
) -> Path:
    """Render static self-contained HTML dashboard from benchmarks and SQLite ledger."""
    env = benchmarks["environment"]
    if simulator is None:
        simulator = MarketSimulator(
            seed=int(env["seed"]),
            num_days=int(env["num_days"]),
        )

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        ok_chain, chain_msg = verify_db_audit_chain(conn)
        trades = [
            dict(r)
            for r in conn.execute(
                "SELECT trade_id, order_id, approval_id, day, client_id, asset_id, side, qty, exec_price_paise, fee_paise, slippage_paise "
                "FROM trades ORDER BY day DESC, trade_id DESC LIMIT 250"
            ).fetchall()
        ]
        approvals = [
            dict(r)
            for r in conn.execute(
                "SELECT approval_id, order_id, client_id, decision, reason, created_at "
                "FROM approvals ORDER BY approval_id DESC LIMIT 150"
            ).fetchall()
        ]
        comp_events = [
            dict(r)
            for r in conn.execute(
                "SELECT event_id, day, client_id, order_id, event_type, severity, rule_name, passed, details_json "
                "FROM compliance_events ORDER BY event_id DESC LIMIT 150"
            ).fetchall()
        ]
        audit_entries = [
            dict(r)
            for r in conn.execute(
                "SELECT seq, event_type, client_id, day, payload_json, prev_hash, entry_hash "
                "FROM audit_log ORDER BY seq DESC LIMIT 150"
            ).fetchall()
        ]
        holdings_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT client_id, asset_id, qty FROM holdings WHERE qty > 0 ORDER BY client_id, asset_id"
            ).fetchall()
        ]
        cash_rows = {
            r["client_id"]: int(r["balance_paise"])
            for r in conn.execute("SELECT client_id, balance_paise FROM cash").fetchall()
        }
        # Downsample daily NAV every 4 days for compact JSON embedding
        nav_rows = conn.execute(
            "SELECT client_id, day, total_nav_paise, drawdown FROM daily_nav ORDER BY client_id, day"
        ).fetchall()
    finally:
        conn.close()

    last_day = int(env["num_days"]) - 1
    last_prices = simulator.get_valuation_prices(last_day)
    asset_map = {a.asset_id: a for a in DEFAULT_ASSETS}

    client_holdings: dict[str, list[dict[str, Any]]] = {}
    client_class_alloc: dict[str, dict[str, float]] = {}
    for cid, cash_p in cash_rows.items():
        client_holdings[cid] = []
        client_class_alloc[cid] = {ac.value: 0.0 for ac in AssetClass}
        client_class_alloc[cid]["CASH"] = float(cash_p)

    for hr in holdings_rows:
        cid = hr["client_id"]
        aid = hr["asset_id"]
        qty = int(hr["qty"])
        val_p = qty * last_prices.get(aid, 0)
        ac = asset_map[aid].asset_class.value
        client_holdings.setdefault(cid, []).append(
            {
                "asset_id": aid,
                "name": asset_map[aid].name,
                "asset_class": ac,
                "qty": qty,
                "value_inr": round(val_p / 100.0, 2),
            }
        )
        client_class_alloc[cid][ac] = client_class_alloc[cid].get(ac, 0.0) + val_p

    for cid, cmap in client_class_alloc.items():
        tot = sum(cmap.values()) or 1.0
        for k in list(cmap.keys()):
            cmap[k] = round(cmap[k] / tot * 100.0, 2)

    client_nav_series: dict[str, list[list[float]]] = {}
    for r in nav_rows:
        d = int(r["day"])
        if d % 4 == 0 or d == last_day:
            client_nav_series.setdefault(r["client_id"], []).append(
                [d, round(int(r["total_nav_paise"]) / 100.0, 2), round(float(r["drawdown"]) * 100.0, 2)]
            )

    # Asset class normalized market series
    sim_prices = simulator.close_prices[
        simulator.lookback_days : simulator.lookback_days + int(env["num_days"])
    ].astype(np.float64)
    ac_series: dict[str, tuple[str, list[float]]] = {}
    ac_colors = {
        AssetClass.EQUITY: ("#38bdf8", "Equity Index"),
        AssetClass.BONDS: ("#34d399", "Bonds Index"),
        AssetClass.GOLD: ("#fbbf24", "Gold Index"),
        AssetClass.LIQUID: ("#a78bfa", "Liquid Index"),
        AssetClass.REIT: ("#fb7185", "REIT Index"),
    }
    for ac, (col, lbl) in ac_colors.items():
        idx = [i for i, a in enumerate(simulator.assets) if a.asset_class == ac]
        if idx:
            norm = (sim_prices[:, idx] / sim_prices[0:1, idx]).mean(axis=1) * 100.0
            ac_series[lbl] = (col, [round(float(x), 2) for x in norm])

    regime_counts: dict[str, int] = {}
    for reg in simulator.regimes[simulator.lookback_days : simulator.lookback_days + int(env["num_days"])]:
        regime_counts[reg.value] = regime_counts.get(reg.value, 0) + 1

    all_shocks: list[dict[str, Any]] = []
    for d_shocks in simulator.shocks_by_day.values():
        all_shocks.extend(d_shocks)

    curves = benchmarks.get("normalized_curves", {})
    perf_series: dict[str, tuple[str, list[float]]] = {}
    curve_palette = [
        ("SYSTEM_MEAN", "System Mean", "#38bdf8"),
        ("CONSERVATIVE", "Conservative", "#34d399"),
        ("BALANCED", "Balanced", "#a78bfa"),
        ("AGGRESSIVE", "Aggressive", "#f59e0b"),
        ("EQUAL_WEIGHT_BENCHMARK", "Equal-Weight Benchmark", "#94a3b8"),
    ]
    for key, label, col in curve_palette:
        if key in curves:
            perf_series[label] = (col, curves[key])

    perf_svg = _svg_polyline_chart(perf_series, y_suffix="")
    market_svg = _svg_polyline_chart(ac_series, y_suffix="")
    vol_svg = _svg_vol_vs_ceiling(benchmarks["clients"])

    s = benchmarks["summary"]
    lat = benchmarks["latency"]
    ov = lat["overall"]
    safety = benchmarks["safety"]

    embedded_data = {
        "clients": benchmarks["clients"],
        "client_holdings": client_holdings,
        "client_class_alloc": client_class_alloc,
        "client_nav_series": client_nav_series,
        "trades": trades,
        "approvals": approvals,
        "compliance_events": comp_events,
        "audit_entries": audit_entries,
    }

    regime_badges = " ".join(
        f'<span class="badge">{k}: {v}d</span>' for k, v in sorted(regime_counts.items())
    )
    shock_rows_html = "".join(
        f"<tr><td>Day {sh['day']}</td><td>{sh['asset_id']}</td>"
        f"<td style='color:{'#f87171' if sh['pct_shock'] < 0 else '#34d399'}'>{sh['pct_shock']:+.2f}%</td>"
        f"<td>{sh['regime']}</td></tr>"
        for sh in all_shocks[:25]
    ) or "<tr><td colspan='4' style='color:#94a3b8'>No jump shock events triggered in this seed</td></tr>"

    bucket_cards = "".join(
        f"""<div class="card">
          <div class="kpi-label">{b} ({v['count']} clients)</div>
          <div class="kpi-val">{v['mean_annualized_return']*100:.2f}% <span style="font-size:13px;color:#94a3b8">ann</span></div>
          <div class="kpi-sub">Vol {v['mean_annualized_vol']*100:.2f}% | Sharpe {v['mean_sharpe']:.2f} | MaxDD {v['mean_max_drawdown']*100:.2f}%</div>
        </div>"""
        for b, v in benchmarks["risk_buckets"].items()
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Autonomous Portfolio Management System — Dashboard</title>
<style>
  :root {{
    --bg: #020617; --surface: #0f172a; --card: #111c33; --border: #1e293b;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --ok: #34d399; --warn: #fbbf24; --bad: #f87171;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  header {{ padding:20px 28px; border-bottom:1px solid var(--border); background:var(--surface); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }}
  h1 {{ margin:0; font-size:20px; letter-spacing:-0.01em; }}
  h2 {{ margin:0 0 12px 0; font-size:16px; color:#f8fafc; }}
  .sub {{ color:var(--muted); font-size:13px; }}
  .wrap {{ max-width:1360px; margin:0 auto; padding:22px 24px 48px; }}
  .tabs {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:18px; }}
  .tab-btn {{ background:var(--surface); color:var(--muted); border:1px solid var(--border); padding:8px 14px; border-radius:6px; cursor:pointer; font-size:13px; font-weight:600; }}
  .tab-btn.active {{ background:var(--accent); color:#020617; border-color:var(--accent); }}
  .section {{ display:none; }}
  .section.active {{ display:block; }}
  .grid-kpi {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(200px, 1fr)); gap:12px; margin-bottom:20px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:14px 16px; }}
  .kpi-label {{ font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi-val {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .kpi-sub {{ font-size:12px; color:var(--muted); margin-top:4px; }}
  .ok {{ color:var(--ok); }}
  .bad {{ color:var(--bad); }}
  .badge {{ display:inline-block; background:#1e293b; color:#cbd5e1; padding:3px 9px; border-radius:999px; font-size:12px; margin-right:6px; }}
  .badge-ok {{ background:#064e3b; color:#6ee7b7; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--muted); font-weight:600; position:sticky; top:0; background:var(--surface); cursor:pointer; }}
  tr:hover td {{ background:#172542; }}
  .scroll-box {{ max-height:420px; overflow:auto; border:1px solid var(--border); border-radius:8px; background:var(--surface); }}
  input, select {{ background:var(--surface); color:var(--text); border:1px solid var(--border); padding:7px 10px; border-radius:6px; font-size:13px; }}
  .row-flex {{ display:flex; gap:14px; flex-wrap:wrap; align-items:center; margin-bottom:12px; }}
  .two-col {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  @media (max-width: 900px) {{ .two-col {{ grid-template-columns:1fr; }} }}
  .alloc-bar {{ display:flex; height:20px; border-radius:6px; overflow:hidden; margin:10px 0; border:1px solid var(--border); }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:11.5px; color:#7dd3fc; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Autonomous Portfolio Management System</h1>
    <div class="sub">50 Clients &times; {env['num_days']} Trading Days (24 Months) | Seed {env['seed']} | Deterministic Rule-Gated Execution</div>
  </div>
  <div>
    <span class="badge badge-ok">COMPLIANCE BREACHES: {s['compliance_breaches']}</span>
    <span class="badge badge-ok">UNSUITABLE TRADES: {s['unsuitable_trades']}</span>
    <span class="badge {'badge-ok' if ok_chain else ''}">AUDIT CHAIN: {'VERIFIED' if ok_chain else 'FAILED'}</span>
  </div>
</header>

<div class="wrap">
  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('overview', this)">50-Client Overview</button>
    <button class="tab-btn" onclick="showTab('client', this)">Per-Client Inspector</button>
    <button class="tab-btn" onclick="showTab('risk', this)">Risk &amp; Performance</button>
    <button class="tab-btn" onclick="showTab('market', this)">Market &amp; Regimes</button>
    <button class="tab-btn" onclick="showTab('trades', this)">Trades &amp; Approvals</button>
    <button class="tab-btn" onclick="showTab('audit', this)">Compliance &amp; Audit Log</button>
  </div>

  <!-- TAB 1: OVERVIEW -->
  <div id="tab-overview" class="section active">
    <div class="grid-kpi">
      <div class="card"><div class="kpi-label">Compliance Breaches</div><div class="kpi-val ok">{s['compliance_breaches']}</div><div class="kpi-sub">Target: 0 across {safety['conservation_checks']:,} client-days</div></div>
      <div class="card"><div class="kpi-label">Unsuitable Trades</div><div class="kpi-val ok">{s['unsuitable_trades']}</div><div class="kpi-sub">Rejected by gate: {s['orders_rejected']}</div></div>
      <div class="card"><div class="kpi-label">Execution Success</div><div class="kpi-val">{s['execution_success_rate']*100:.2f}%</div><div class="kpi-sub">{s['trades_executed']:,} / {s['orders_approved']:,} approved orders</div></div>
      <div class="card"><div class="kpi-label">Mean Ann. Return</div><div class="kpi-val">{s['mean_annualized_return']*100:.2f}%</div><div class="kpi-sub">EW Benchmark: {s['equal_weight_benchmark']['annualized_return']*100:.2f}%</div></div>
      <div class="card"><div class="kpi-label">Mean Sharpe Ratio</div><div class="kpi-val">{s['mean_sharpe']:.3f}</div><div class="kpi-sub">Mean Vol: {s['mean_annualized_vol']*100:.2f}% | MaxDD: {s['mean_max_drawdown']*100:.2f}%</div></div>
      <div class="card"><div class="kpi-label">Latency P50 / P95 / P99</div><div class="kpi-val" style="font-size:18px">{ov['p50_ms']:.2f} / {ov['p95_ms']:.2f} / {ov['p99_ms']:.2f} ms</div><div class="kpi-sub">{lat['decisions_per_sec']:.0f} decisions/s | Runtime {lat['runtime_sec']:.2f}s</div></div>
    </div>

    <div class="card" style="margin-bottom:18px">
      <h2>24-Month Cumulative Performance Comparison (Base = 100)</h2>
      {perf_svg}
    </div>

    <div class="card">
      <div class="row-flex">
        <h2 style="margin:0">All 50 Client Accounts</h2>
        <input id="clientSearch" type="text" placeholder="Filter by ID, archetype, goal, bucket..." oninput="renderClientTable()" style="min-width:260px">
      </div>
      <div class="scroll-box">
        <table id="clientTable">
          <thead>
            <tr>
              <th onclick="sortClients('client_id')">Client ID</th>
              <th onclick="sortClients('archetype')">Archetype</th>
              <th onclick="sortClients('risk_bucket')">Bucket</th>
              <th onclick="sortClients('risk_tolerance')">Risk Tol</th>
              <th onclick="sortClients('annualized_return')">Ann. Return</th>
              <th onclick="sortClients('annualized_vol')">Ann. Vol</th>
              <th onclick="sortClients('vol_ceiling')">Vol Cap</th>
              <th onclick="sortClients('sharpe')">Sharpe</th>
              <th onclick="sortClients('max_drawdown')">Max DD</th>
              <th onclick="sortClients('final_nav_paise')">Final NAV</th>
            </tr>
          </thead>
          <tbody id="clientTableBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 2: PER-CLIENT -->
  <div id="tab-client" class="section">
    <div class="card" style="margin-bottom:16px">
      <div class="row-flex">
        <label for="clientSelect"><strong>Select Client:</strong></label>
        <select id="clientSelect" onchange="renderSelectedClient()"></select>
        <span id="clientMeta" class="sub"></span>
      </div>
      <div id="clientKpis" class="grid-kpi"></div>
      <div><strong>Current Portfolio Allocation (%)</strong></div>
      <div id="allocBar" class="alloc-bar"></div>
      <div id="allocLegend" class="sub"></div>
    </div>
    <div class="two-col">
      <div class="card">
        <h2>24-Month Client NAV Trajectory</h2>
        <div id="clientNavChart"></div>
      </div>
      <div class="card">
        <h2>Current Holdings Breakdown</h2>
        <div class="scroll-box" style="max-height:300px">
          <table>
            <thead><tr><th>Asset</th><th>Class</th><th>Qty</th><th>Value (INR)</th></tr></thead>
            <tbody id="clientHoldingsBody"></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 3: RISK -->
  <div id="tab-risk" class="section">
    <div class="grid-kpi">{bucket_cards}</div>
    <div class="card" style="margin-bottom:16px">
      <h2>Realized Volatility vs. Per-Client Volatility Ceiling</h2>
      {vol_svg}
    </div>
  </div>

  <!-- TAB 4: MARKET -->
  <div id="tab-market" class="section">
    <div class="card" style="margin-bottom:16px">
      <h2>24-Month Simulated Asset Class Performance (Base = 100)</h2>
      <div style="margin-bottom:10px">Regimes: {regime_badges}</div>
      {market_svg}
    </div>
    <div class="card">
      <h2>Jump Shock Events (&plusmn;15% to &plusmn;30%)</h2>
      <div class="scroll-box" style="max-height:280px">
        <table>
          <thead><tr><th>Day</th><th>Asset</th><th>Shock</th><th>Regime</th></tr></thead>
          <tbody>{shock_rows_html}</tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 5: TRADES -->
  <div id="tab-trades" class="section">
    <div class="card" style="margin-bottom:16px">
      <div class="row-flex">
        <h2 style="margin:0">Recent Executed Trades</h2>
        <input id="tradeSearch" type="text" placeholder="Filter by client or asset..." oninput="renderTrades()">
      </div>
      <div class="scroll-box">
        <table>
          <thead><tr><th>Day</th><th>Client</th><th>Asset</th><th>Side</th><th>Qty</th><th>Exec Price</th><th>Fee</th><th>Approval ID</th></tr></thead>
          <tbody id="tradesBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 6: AUDIT & COMPLIANCE -->
  <div id="tab-audit" class="section">
    <div class="card" style="margin-bottom:16px">
      <h2>Hash-Chained Audit Integrity</h2>
      <p><span class="badge badge-ok">{chain_msg}</span> Conservation Checks: {safety['conservation_checks']:,} passed / {safety['conservation_failures']} failed</p>
      <div class="row-flex">
        <input id="auditSearch" type="text" placeholder="Filter audit log by client or event..." oninput="renderAudit()">
      </div>
      <div class="scroll-box">
        <table>
          <thead><tr><th>Seq</th><th>Day</th><th>Client</th><th>Event</th><th>Entry Hash</th><th>Prev Hash</th></tr></thead>
          <tbody id="auditBody"></tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = {json.dumps(embedded_data)};
let sortField = 'client_id';
let sortAsc = true;

function showTab(name, btn) {{
  document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (btn) btn.classList.add('active');
}}

function inr(paise) {{
  return '₹' + (paise / 100).toLocaleString('en-IN', {{minimumFractionDigits: 2, maximumFractionDigits: 2}});
}}

function sortClients(field) {{
  if (sortField === field) sortAsc = !sortAsc;
  else {{ sortField = field; sortAsc = true; }}
  renderClientTable();
}}

function renderClientTable() {{
  const q = (document.getElementById('clientSearch').value || '').toLowerCase();
  let rows = DATA.clients.filter(c =>
    c.client_id.toLowerCase().includes(q) ||
    c.archetype.toLowerCase().includes(q) ||
    c.goal.toLowerCase().includes(q) ||
    c.risk_bucket.toLowerCase().includes(q)
  );
  rows.sort((a, b) => {{
    const va = a[sortField], vb = b[sortField];
    if (va < vb) return sortAsc ? -1 : 1;
    if (va > vb) return sortAsc ? 1 : -1;
    return 0;
  }});
  const tbody = document.getElementById('clientTableBody');
  tbody.innerHTML = rows.map(c => `
    <tr style="cursor:pointer" onclick="inspectClient('${{c.client_id}}')">
      <td><strong>${{c.client_id}}</strong>${{c.infeasible_profile ? ' <span class="badge">INFEASIBLE</span>' : ''}}</td>
      <td>${{c.archetype}}</td>
      <td>${{c.risk_bucket}}</td>
      <td>${{c.risk_tolerance.toFixed(2)}}</td>
      <td class="${{c.annualized_return >= 0 ? 'ok' : 'bad'}}">${{(c.annualized_return*100).toFixed(2)}}%</td>
      <td>${{(c.annualized_vol*100).toFixed(2)}}%</td>
      <td>${{(c.vol_ceiling*100).toFixed(2)}}%</td>
      <td>${{c.sharpe.toFixed(2)}}</td>
      <td>${{(c.max_drawdown*100).toFixed(2)}}%</td>
      <td>${{inr(c.final_nav_paise)}}</td>
    </tr>
  `).join('');
}}

function inspectClient(cid) {{
  document.getElementById('clientSelect').value = cid;
  renderSelectedClient();
  showTab('client', document.querySelectorAll('.tab-btn')[1]);
}}

function renderSelectedClient() {{
  const cid = document.getElementById('clientSelect').value;
  const c = DATA.clients.find(x => x.client_id === cid);
  if (!c) return;
  document.getElementById('clientMeta').textContent = `${{c.archetype}} | Goal: ${{c.goal}} | ESG Only: ${{c.esg_only}} | Max Equity: ${{(c.max_equity_pct*100).toFixed(1)}}%`;
  document.getElementById('clientKpis').innerHTML = `
    <div class="card"><div class="kpi-label">Initial NAV</div><div class="kpi-val">${{inr(c.initial_nav_paise)}}</div></div>
    <div class="card"><div class="kpi-label">Final NAV</div><div class="kpi-val ok">${{inr(c.final_nav_paise)}}</div></div>
    <div class="card"><div class="kpi-label">Ann. Return / Sharpe</div><div class="kpi-val">${{(c.annualized_return*100).toFixed(2)}}% / ${{c.sharpe.toFixed(2)}}</div></div>
    <div class="card"><div class="kpi-label">Ann. Vol / Ceiling</div><div class="kpi-val">${{(c.annualized_vol*100).toFixed(2)}}% / ${{(c.vol_ceiling*100).toFixed(2)}}%</div></div>
  `;
  const alloc = DATA.client_class_alloc[cid] || {{}};
  const colors = {{EQUITY:'#38bdf8', BONDS:'#34d399', GOLD:'#fbbf24', LIQUID:'#a78bfa', REIT:'#fb7185', CASH:'#64748b'}};
  const bar = Object.entries(alloc).filter(([_,v]) => v > 0).map(([k,v]) => `<div style="width:${{v}}%;background:${{colors[k]||'#94a3b8'}}" title="${{k}}: ${{v}}%"></div>`).join('');
  document.getElementById('allocBar').innerHTML = bar;
  document.getElementById('allocLegend').innerHTML = Object.entries(alloc).filter(([_,v]) => v > 0).map(([k,v]) => `<span class="badge">${{k}}: ${{v}}%</span>`).join('');

  const hRows = DATA.client_holdings[cid] || [];
  document.getElementById('clientHoldingsBody').innerHTML = hRows.length ? hRows.map(h => `
    <tr><td>${{h.asset_id}}</td><td>${{h.asset_class}}</td><td>${{h.qty.toLocaleString()}}</td><td>₹${{h.value_inr.toLocaleString('en-IN', {{minimumFractionDigits:2}})}}</td></tr>
  `).join('') : '<tr><td colspan="4" class="sub">100% Cash / Safe Hold</td></tr>';

  const pts = DATA.client_nav_series[cid] || [];
  if (pts.length > 1) {{
    const w = 560, h = 220, pl = 68, pr = 16, pt = 18, pb = 28;
    const vals = pts.map(p => p[1]);
    const ymin = Math.min(...vals) * 0.99, ymax = Math.max(...vals) * 1.01;
    const poly = pts.map((p, idx) => {{
      const x = pl + (idx / (pts.length - 1)) * (w - pl - pr);
      const y = pt + (1 - (p[1] - ymin) / Math.max(1, ymax - ymin)) * (h - pt - pb);
      return `${{x.toFixed(1)}},${{y.toFixed(1)}}`;
    }}).join(' ');
    document.getElementById('clientNavChart').innerHTML = `
      <svg viewBox="0 0 ${{w}} ${{h}}" width="100%" style="background:#0f172a;border-radius:8px">
        <text x="8" y="24" fill="#94a3b8" font-size="11">₹${{(ymax/1e5).toFixed(1)}}L</text>
        <text x="8" y="${{h-28}}" fill="#94a3b8" font-size="11">₹${{(ymin/1e5).toFixed(1)}}L</text>
        <polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="${{poly}}"/>
      </svg>`;
  }}
}}

function renderTrades() {{
  const q = (document.getElementById('tradeSearch').value || '').toLowerCase();
  const rows = DATA.trades.filter(t => t.client_id.toLowerCase().includes(q) || t.asset_id.toLowerCase().includes(q));
  document.getElementById('tradesBody').innerHTML = rows.slice(0, 150).map(t => `
    <tr>
      <td>${{t.day}}</td><td>${{t.client_id}}</td><td>${{t.asset_id}}</td>
      <td style="color:${{t.side==='BUY'?'#38bdf8':'#fbbf24'}}">${{t.side}}</td>
      <td>${{t.qty}}</td><td>${{inr(t.exec_price_paise)}}</td><td>${{inr(t.fee_paise)}}</td>
      <td><code>${{t.approval_id}}</code></td>
    </tr>
  `).join('');
}}

function renderAudit() {{
  const q = (document.getElementById('auditSearch').value || '').toLowerCase();
  const rows = DATA.audit_entries.filter(a => a.client_id.toLowerCase().includes(q) || a.event_type.toLowerCase().includes(q));
  document.getElementById('auditBody').innerHTML = rows.slice(0, 150).map(a => `
    <tr>
      <td>${{a.seq}}</td><td>${{a.day}}</td><td>${{a.client_id}}</td><td>${{a.event_type}}</td>
      <td><code>${{a.entry_hash.slice(0, 16)}}...</code></td>
      <td><code>${{a.prev_hash.slice(0, 16)}}...</code></td>
    </tr>
  `).join('');
}}

(function init() {{
  const sel = document.getElementById('clientSelect');
  sel.innerHTML = DATA.clients.map(c => `<option value="${{c.client_id}}">${{c.client_id}} — ${{c.archetype}}</option>`).join('');
  renderClientTable();
  renderSelectedClient();
  renderTrades();
  renderAudit();
}})();
</script>
</body>
</html>
"""
    out_html_path.parent.mkdir(parents=True, exist_ok=True)
    out_html_path.write_text(html, encoding="utf-8")
    return out_html_path
