"""Main CLI entrypoint for simulation, benchmarking, stress testing, and dashboard rendering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import SimConfig
from src.dashboard.render import render_dashboard
from src.market.simulator import MarketSimulator
from src.metrics.performance import compute_benchmarks, write_benchmarks
from src.orchestrator import Orchestrator


def run_full_pipeline(config: SimConfig, stress_mode: bool = False) -> dict:
    """Execute end-to-end simulation, audit verification, benchmarks, and dashboard."""
    sim = MarketSimulator(
        seed=config.seed,
        lookback_days=config.lookback_days,
        num_days=config.num_days,
        stress_mode=stress_mode,
    )
    orch = Orchestrator(config, simulator=sim, stress_mode=stress_mode)
    summary = orch.run()
    benchmarks = compute_benchmarks(summary, orch.db.conn, sim)
    orch.db.close()

    write_benchmarks(benchmarks, config.benchmarks_json_path, config.benchmarks_md_path)
    render_dashboard(benchmarks, config.db_path, config.dashboard_html_path, simulator=sim)

    assert benchmarks["safety"]["compliance_breaches"] == 0, "Compliance breach detected!"
    assert benchmarks["safety"]["unsuitable_trades"] == 0, "Unsuitable trade detected!"
    assert benchmarks["safety"]["conservation_failures"] == 0, "Conservation failure detected!"
    assert benchmarks["safety"]["audit_chain_valid"], "DB audit chain invalid!"
    assert benchmarks["safety"]["audit_jsonl_valid"], "JSONL audit chain invalid!"
    return benchmarks


def run_stress_suite(base_out_dir: Path) -> None:
    """Run adversarial out-of-sample stress tests across unseen seeds and crisis regimes."""
    stress_configs = [
        ("seed_101_stress", SimConfig(seed=101, output_dir=base_out_dir / "stress_101"), True),
        ("seed_202_stress", SimConfig(seed=202, output_dir=base_out_dir / "stress_202"), True),
        ("seed_999_ticks_shocks", SimConfig(seed=999, output_dir=base_out_dir / "stress_999"), True),
    ]
    for name, cfg, stress_mode in stress_configs:
        sim = MarketSimulator(
            seed=cfg.seed,
            lookback_days=cfg.lookback_days,
            num_days=cfg.num_days,
            stress_mode=stress_mode,
        )
        if name == "seed_999_ticks_shocks":
            # Inject severe ±30% shocks and missing/stale ticks on rebalance days
            sim.inject_shock(42, "EQ_LARGE_IT", -0.30)
            sim.inject_shock(126, "EQ_LARGE_BANK", -0.28)
            sim.inject_shock(252, "BD_SOV_GILT", -0.15)
            sim.inject_missing_tick(63, "EQ_PHARMA")
            sim.inject_stale_tick(84, "GD_SOV_GOLD")

        orch = Orchestrator(cfg, simulator=sim, stress_mode=stress_mode)
        summary = orch.run()
        bm = compute_benchmarks(summary, orch.db.conn, sim)
        orch.db.close()

        s = bm["summary"]
        sf = bm["safety"]
        assert sf["compliance_breaches"] == 0, f"{name}: compliance_breaches={sf['compliance_breaches']}"
        assert sf["unsuitable_trades"] == 0, f"{name}: unsuitable_trades={sf['unsuitable_trades']}"
        assert sf["conservation_failures"] == 0, f"{name}: conservation_failures={sf['conservation_failures']}"
        assert sf["audit_chain_valid"] and sf["audit_jsonl_valid"], f"{name}: audit chain broken"
        print(
            f"[STRESS PASS] {name}: runtime={bm['latency']['runtime_sec']:.2f}s | "
            f"breaches={sf['compliance_breaches']} | unsuitable={sf['unsuitable_trades']} | "
            f"mean_ret={s['mean_annualized_return']*100:.2f}% | max_dd={s['mean_max_drawdown']*100:.2f}% | "
            f"trades={s['trades_executed']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous Portfolio Management System")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--bench", action="store_true", help="Print benchmark markdown summary")
    parser.add_argument("--stress", action="store_true", help="Run adversarial stress test scenarios")
    parser.add_argument("--dashboard-only", action="store_true", help="Regenerate dashboard from last run")
    args = parser.parse_args()

    cfg = SimConfig(seed=args.seed, output_dir=args.output_dir)

    if args.dashboard_only:
        bm = json.loads(cfg.benchmarks_json_path.read_text(encoding="utf-8"))
        render_dashboard(bm, cfg.db_path, cfg.dashboard_html_path)
        print(f"Dashboard regenerated at {cfg.dashboard_html_path}")
        return

    if args.stress:
        run_stress_suite(args.output_dir)
        return

    bm = run_full_pipeline(cfg)
    s = bm["summary"]
    lat = bm["latency"]
    print(
        f"Simulation complete in {lat['runtime_sec']:.2f}s | "
        f"Breaches={s['compliance_breaches']} | Unsuitable={s['unsuitable_trades']} | "
        f"Trades={s['trades_executed']}/{s['orders_approved']} | "
        f"MeanReturn={s['mean_annualized_return']*100:.2f}% | Sharpe={s['mean_sharpe']:.3f} | "
        f"P95={lat['overall']['p95_ms']:.3f}ms | Throughput={lat['decisions_per_sec']:.1f}/s"
    )
    if args.bench:
        print("\n" + cfg.benchmarks_md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
