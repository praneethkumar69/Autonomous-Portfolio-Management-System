"""Tests for Invariant I6: strict client state isolation."""

from pathlib import Path

from src.agents.compliance import ComplianceAgent
from src.agents.execution import ExecutionAgent
from src.agents.market_analysis import MarketAnalysisAgent
from src.agents.risk import RiskAgent
from src.config import sim_timestamp
from src.market.simulator import MarketSimulator
from src.models import AssetClass, ClientProfile, Goal, Order, OrderSide
from src.storage.db import Database


def test_client_ledgers_and_orders_are_strictly_isolated(tmp_path: Path):
    db = Database(tmp_path / "iso.db", tmp_path / "audit.jsonl")
    sim = MarketSimulator(seed=11, num_days=10)
    snap = sim.get_snapshot(0)
    val_p = sim.get_valuation_prices(0)
    ma = MarketAnalysisAgent(sim.assets).run(snap, sim.get_price_history(0))

    bounds = {
        AssetClass.EQUITY: (0.0, 0.60),
        AssetClass.BONDS: (0.0, 0.60),
        AssetClass.GOLD: (0.0, 0.20),
        AssetClass.LIQUID: (0.10, 1.00),
        AssetClass.REIT: (0.0, 0.10),
    }
    p_a = ClientProfile("CL_A", "BAL", Goal.WEALTH_GROWTH, 10, 0.5, 0.1, False, frozenset(), frozenset(), 0.5, bounds, 50_000_000)
    p_b = ClientProfile("CL_B", "BAL", Goal.WEALTH_GROWTH, 10, 0.5, 0.1, False, frozenset(), frozenset(), 0.5, bounds, 80_000_000)
    lim_a = RiskAgent().run(p_a)
    lim_b = RiskAgent().run(p_b)
    db.onboard_client(p_a, lim_a, 0)
    db.onboard_client(p_b, lim_b, 0)

    secret = b"iso-secret"
    comp = ComplianceAgent(sim.assets, hmac_secret=secret)
    exe = ExecutionAgent(db, hmac_secret=secret)

    # Execute trade for CL_A only
    state_a = db.get_portfolio_state("CL_A", 0)
    order_a = Order("OA", "KA", "CL_A", 0, "LQ_OVERNIGHT", OrderSide.BUY, 100, val_p["LQ_OVERNIGHT"], sim_timestamp(0))
    tok_a, _ = comp.run(order_a, state_a, p_a, lim_a, snap, ma, val_p)
    db.record_order_and_approval(order_a, tok_a)
    exe.run(order_a, tok_a, snap)

    # Verify CL_B state is completely untouched
    state_b = db.get_portfolio_state("CL_B", 0)
    assert state_b.cash_paise == 80_000_000
    assert state_b.holdings == {}

    # Cross-client order/state mismatch must be rejected by Compliance
    cross_order = Order("OC", "KC", "CL_B", 0, "LQ_OVERNIGHT", OrderSide.BUY, 10, val_p["LQ_OVERNIGHT"], sim_timestamp(0))
    tok_cross, _ = comp.run(cross_order, state_a, p_a, lim_a, snap, ma, val_p)
    assert tok_cross.decision.value == "REJECT"
    db.close()
