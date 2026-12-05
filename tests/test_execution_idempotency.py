"""Tests for Invariants I1, I3, I4: execution authorization, balance checks, and idempotency."""

from pathlib import Path
import pytest

from src.agents.compliance import ComplianceAgent
from src.agents.execution import ExecutionAgent
from src.agents.market_analysis import MarketAnalysisAgent
from src.agents.risk import RiskAgent
from src.config import sim_timestamp
from src.market.simulator import MarketSimulator
from src.models import (
    ApprovalToken,
    AssetClass,
    ClientProfile,
    ComplianceDecision,
    Goal,
    Order,
    OrderSide,
    PortfolioState,
)
from src.storage.db import Database


def _make_env(tmp_path: Path):
    db = Database(tmp_path / "test.db", tmp_path / "audit.jsonl")
    sim = MarketSimulator(seed=7, num_days=10)
    snap = sim.get_snapshot(0)
    val_p = sim.get_valuation_prices(0)
    ma = MarketAnalysisAgent(sim.assets).run(snap, sim.get_price_history(0))
    profile = ClientProfile(
        client_id="CL_EX",
        archetype="BALANCED",
        goal=Goal.WEALTH_GROWTH,
        horizon_years=10,
        risk_tolerance=0.5,
        liquidity_need=0.10,
        esg_only=False,
        excluded_sectors=frozenset(),
        excluded_assets=frozenset(),
        max_position=0.50,
        asset_class_bounds={
            AssetClass.EQUITY: (0.0, 0.60),
            AssetClass.BONDS: (0.0, 0.80),
            AssetClass.GOLD: (0.0, 0.20),
            AssetClass.LIQUID: (0.10, 1.00),
            AssetClass.REIT: (0.0, 0.20),
        },
        initial_capital_paise=10_000_000,
    )
    limits = RiskAgent().run(profile)
    db.onboard_client(profile, limits, 0)
    secret = b"exec-test-secret"
    comp = ComplianceAgent(sim.assets, hmac_secret=secret)
    exe = ExecutionAgent(db, hmac_secret=secret)
    return db, snap, val_p, ma, profile, limits, comp, exe


def test_execution_blocks_unapproved_or_forged_token(tmp_path: Path):
    db, snap, val_p, _, profile, _, _, exe = _make_env(tmp_path)
    order = Order("O1", "IDEM_1", profile.client_id, 0, "LQ_OVERNIGHT", OrderSide.BUY, 10, val_p["LQ_OVERNIGHT"], sim_timestamp(0))
    forged = ApprovalToken("A1", "O1", "IDEM_1", profile.client_id, ComplianceDecision.APPROVE, "OK", "forged-hmac", {}, sim_timestamp(0))
    with pytest.raises(PermissionError):
        exe.run(order, forged, snap)
    assert db.fetch_all("SELECT * FROM trades") == []
    db.close()


def test_idempotent_replay_executes_exactly_once(tmp_path: Path):
    db, snap, val_p, ma, profile, limits, comp, exe = _make_env(tmp_path)
    state = db.get_portfolio_state(profile.client_id, 0)
    order = Order("O2", "IDEM_REPLAY", profile.client_id, 0, "LQ_OVERNIGHT", OrderSide.BUY, 50, val_p["LQ_OVERNIGHT"], sim_timestamp(0))
    tok, _ = comp.run(order, state, profile, limits, snap, ma, val_p)
    assert tok.decision == ComplianceDecision.APPROVE
    db.record_order_and_approval(order, tok)

    t1, dup1 = exe.run(order, tok, snap)
    assert not dup1
    cash_after_1 = db.get_portfolio_state(profile.client_id, 0).cash_paise
    qty_after_1 = db.get_portfolio_state(profile.client_id, 0).holdings["LQ_OVERNIGHT"]

    # Replay same order + idempotency key
    t2, dup2 = exe.run(order, tok, snap)
    assert dup2
    assert t2.trade_id == t1.trade_id
    assert db.get_portfolio_state(profile.client_id, 0).cash_paise == cash_after_1
    assert db.get_portfolio_state(profile.client_id, 0).holdings["LQ_OVERNIGHT"] == qty_after_1
    assert len(db.fetch_all("SELECT * FROM trades")) == 1
    db.close()


def test_execution_enforces_non_negative_cash_and_no_shorts(tmp_path: Path):
    db, snap, val_p, _, profile, _, _, exe = _make_env(tmp_path)
    # Bypass compliance directly into DB approval to verify execution & DB layer defense-in-depth (I3)
    from src.agents.compliance import sign_approval_token
    order = Order("O3", "IDEM_3", profile.client_id, 0, "LQ_OVERNIGHT", OrderSide.SELL, 10, val_p["LQ_OVERNIGHT"], sim_timestamp(0))
    tok_hmac = sign_approval_token(b"exec-test-secret", "APP_3", order, ComplianceDecision.APPROVE)
    tok = ApprovalToken("APP_3", "O3", "IDEM_3", profile.client_id, ComplianceDecision.APPROVE, "TEST", tok_hmac, {"TEST": True}, sim_timestamp(0))
    db.record_order_and_approval(order, tok)

    with pytest.raises(ValueError, match="Short sale blocked"):
        exe.run(order, tok, snap)
    assert db.get_portfolio_state(profile.client_id, 0).cash_paise == 10_000_000
    db.close()
