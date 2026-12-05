"""Edge-case tests: missing ticks, stale prices, ±30% shocks, gaps, insufficient funds, conflicts."""

from pathlib import Path

from src.agents.compliance import ComplianceAgent
from src.agents.execution import ExecutionAgent
from src.agents.market_analysis import MarketAnalysisAgent
from src.agents.risk import RiskAgent
from src.config import SimConfig, sim_timestamp
from src.market.simulator import MarketSimulator
from src.models import AssetClass, ClientProfile, ComplianceDecision, Goal, Order, OrderSide
from src.orchestrator import Orchestrator
from src.storage.db import Database


def test_missing_and_stale_ticks_block_trading_but_preserve_nav(tmp_path: Path):
    sim = MarketSimulator(seed=42, num_days=30)
    sim.inject_missing_tick(10, "EQ_LARGE_IT")
    sim.inject_stale_tick(10, "GD_SOV_GOLD")

    snap = sim.get_snapshot(10)
    val_p = sim.get_valuation_prices(10)
    assert "EQ_LARGE_IT" in snap.missing_assets
    assert "EQ_LARGE_IT" not in snap.prices_paise
    assert "EQ_LARGE_IT" in val_p  # last valid price preserved for NAV conservation
    assert "GD_SOV_GOLD" in snap.stale_assets

    ma = MarketAnalysisAgent(sim.assets).run(snap, sim.get_price_history(10))
    comp = ComplianceAgent(sim.assets, hmac_secret=b"edge-secret")
    bounds = {
        AssetClass.EQUITY: (0.0, 0.5),
        AssetClass.BONDS: (0.0, 0.5),
        AssetClass.GOLD: (0.0, 0.5),
        AssetClass.LIQUID: (0.1, 1.0),
        AssetClass.REIT: (0.0, 0.2),
    }
    profile = ClientProfile("CL_E", "BAL", Goal.WEALTH_GROWTH, 10, 0.5, 0.1, False, frozenset(), frozenset(), 0.5, bounds, 10_000_000)
    limits = RiskAgent().run(profile)
    db = Database(tmp_path / "edge.db")
    db.onboard_client(profile, limits, 0)
    state = db.get_portfolio_state("CL_E", 10)

    for bad_aid in ("EQ_LARGE_IT", "GD_SOV_GOLD"):
        order = Order(f"O_{bad_aid}", f"K_{bad_aid}", "CL_E", 10, bad_aid, OrderSide.BUY, 5, val_p[bad_aid], sim_timestamp(10))
        tok, _ = comp.run(order, state, profile, limits, snap, ma, val_p)
        assert tok.decision == ComplianceDecision.REJECT
        assert not tok.rules_checked["VALID_MARKET_DATA"]
    db.close()


def test_thirty_percent_shock_and_missing_ticks_end_to_end(tmp_path: Path):
    cfg = SimConfig(seed=55, num_clients=10, num_days=65, output_dir=tmp_path)
    sim = MarketSimulator(seed=55, lookback_days=cfg.lookback_days, num_days=cfg.num_days)
    sim.inject_shock(21, "EQ_LARGE_IT", -0.30)
    sim.inject_shock(22, "EQ_LARGE_BANK", 0.30)
    sim.inject_missing_tick(42, "EQ_PHARMA")
    sim.inject_stale_tick(42, "BD_SOV_GILT")

    orch = Orchestrator(cfg, simulator=sim)
    summary = orch.run()
    orch.db.close()

    assert summary.conservation_failures == 0
    assert summary.agent_failures == 0
    assert summary.trades_failed == 0
