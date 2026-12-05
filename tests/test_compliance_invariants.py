"""Tests for Invariants I1 & I2: deterministic compliance gate rules."""

import numpy as np

from src.agents.compliance import ComplianceAgent, verify_approval_token
from src.agents.market_analysis import MarketAnalysisAgent
from src.agents.risk import RiskAgent
from src.config import sim_timestamp
from src.market.simulator import MarketSimulator
from src.models import (
    AssetClass,
    ClientProfile,
    ComplianceDecision,
    Goal,
    Order,
    OrderSide,
    PortfolioState,
    Sector,
)


def _setup_fixture():
    sim = MarketSimulator(seed=42, num_days=30)
    snap = sim.get_snapshot(0)
    val_p = sim.get_valuation_prices(0)
    ma = MarketAnalysisAgent(sim.assets).run(snap, sim.get_price_history(0))
    bounds = {
        AssetClass.EQUITY: (0.10, 0.50),
        AssetClass.BONDS: (0.20, 0.60),
        AssetClass.GOLD: (0.00, 0.20),
        AssetClass.LIQUID: (0.10, 0.50),
        AssetClass.REIT: (0.00, 0.15),
    }
    profile = ClientProfile(
        client_id="CL_TEST",
        archetype="BALANCED",
        goal=Goal.WEALTH_GROWTH,
        horizon_years=10,
        risk_tolerance=0.50,
        liquidity_need=0.15,
        esg_only=True,
        excluded_sectors=frozenset({Sector.ENERGY}),
        excluded_assets=frozenset({"EQ_SMALL_CON"}),
        max_position=0.20,
        asset_class_bounds=bounds,
        initial_capital_paise=100_000_000,
    )
    limits = RiskAgent().run(profile)
    comp = ComplianceAgent(sim.assets, hmac_secret=b"test-secret")
    return sim, snap, val_p, ma, profile, limits, comp


def test_compliance_rejects_esg_and_excluded_assets():
    _, snap, val_p, ma, profile, limits, comp = _setup_fixture()
    state = PortfolioState(profile.client_id, 0, 100_000_000, {}, 100_000_000)

    # EQ_ENERGY is non-ESG and in excluded sector
    bad_order = Order("O1", "K1", profile.client_id, 0, "EQ_ENERGY", OrderSide.BUY, 10, val_p["EQ_ENERGY"], sim_timestamp(0))
    token, events = comp.run(bad_order, state, profile, limits, snap, ma, val_p)
    assert token.decision == ComplianceDecision.REJECT
    assert token.token_hmac is None
    assert any(e.rule_name == "EXCLUSION_RULE" for e in events)
    assert not verify_approval_token(b"test-secret", bad_order, token)


def test_compliance_rejects_position_cap_and_class_cap():
    _, snap, val_p, ma, profile, limits, comp = _setup_fixture()
    state = PortfolioState(profile.client_id, 0, 100_000_000, {}, 100_000_000)

    # Buy > 20% in single asset EQ_LARGE_IT
    price = val_p["EQ_LARGE_IT"]
    too_many = int((0.30 * 100_000_000) // price)
    order = Order("O2", "K2", profile.client_id, 0, "EQ_LARGE_IT", OrderSide.BUY, too_many, price, sim_timestamp(0))
    token, _ = comp.run(order, state, profile, limits, snap, ma, val_p)
    assert token.decision == ComplianceDecision.REJECT
    assert not token.rules_checked["POSITION_CAP_RULE"]


def test_compliance_rejects_short_sale_and_insufficient_cash():
    _, snap, val_p, ma, profile, limits, comp = _setup_fixture()
    state = PortfolioState(profile.client_id, 0, 50_000, {"LQ_OVERNIGHT": 5}, 100_000)

    short_order = Order("O3", "K3", profile.client_id, 0, "LQ_OVERNIGHT", OrderSide.SELL, 10, val_p["LQ_OVERNIGHT"], sim_timestamp(0))
    tok1, _ = comp.run(short_order, state, profile, limits, snap, ma, val_p)
    assert tok1.decision == ComplianceDecision.REJECT
    assert not tok1.rules_checked["NO_SHORT_RULE"]

    cash_order = Order("O4", "K4", profile.client_id, 0, "LQ_OVERNIGHT", OrderSide.BUY, 20, val_p["LQ_OVERNIGHT"], sim_timestamp(0))
    tok2, _ = comp.run(cash_order, state, profile, limits, snap, ma, val_p)
    assert tok2.decision == ComplianceDecision.REJECT
    assert not tok2.rules_checked["CASH_SUFFICIENCY_RULE"]


def test_compliance_rejects_volatility_ceiling_breach():
    _, snap, val_p, ma, profile, _, comp = _setup_fixture()
    from src.models import RiskLimits

    # Construct explicit limits where position/equity caps permit 35% equity,
    # so ONLY the 6% volatility ceiling blocks buying 35% of volatile midcap tech.
    tight_limits = RiskLimits(
        client_id=profile.client_id,
        max_equity_pct=0.45,
        max_single_position=0.40,
        volatility_ceiling=0.06,
        drawdown_cap=0.10,
        risk_aversion_lambda=0.5,
        liquidity_floor=0.20,
        effective_class_bounds={
            AssetClass.EQUITY: (0.0, 0.45),
            AssetClass.BONDS: (0.20, 0.80),
            AssetClass.GOLD: (0.0, 0.20),
            AssetClass.LIQUID: (0.20, 0.80),
            AssetClass.REIT: (0.0, 0.10),
        },
    )
    lq_qty = int(35_000_000 // val_p["LQ_OVERNIGHT"])
    bd_qty = int(25_000_000 // val_p["BD_SHORT_DEBT"])
    cash = 100_000_000 - lq_qty * val_p["LQ_OVERNIGHT"] - bd_qty * val_p["BD_SHORT_DEBT"]
    state = PortfolioState(profile.client_id, 0, cash, {"LQ_OVERNIGHT": lq_qty, "BD_SHORT_DEBT": bd_qty}, 100_000_000)

    # Buy ~35% volatile midcap tech (~9% portfolio vol > 6% ceiling)
    qty = int(35_000_000 // val_p["EQ_MID_TECH"])
    order = Order("O5", "K5", profile.client_id, 0, "EQ_MID_TECH", OrderSide.BUY, qty, val_p["EQ_MID_TECH"], sim_timestamp(0))
    tok, _ = comp.run(order, state, profile, tight_limits, snap, ma, val_p)
    assert tok.decision == ComplianceDecision.REJECT
    assert not tok.rules_checked["VOLATILITY_CEILING_RULE"]


def test_approval_token_cannot_be_replayed_on_modified_order():
    _, snap, val_p, ma, profile, limits, comp = _setup_fixture()
    state = PortfolioState(profile.client_id, 0, 100_000_000, {}, 100_000_000)
    order = Order("O6", "K6", profile.client_id, 0, "LQ_OVERNIGHT", OrderSide.BUY, 100, val_p["LQ_OVERNIGHT"], sim_timestamp(0))
    tok, _ = comp.run(order, state, profile, limits, snap, ma, val_p)
    assert tok.decision == ComplianceDecision.APPROVE
    assert verify_approval_token(b"test-secret", order, tok)

    tampered = Order("O6", "K6", profile.client_id, 0, "LQ_OVERNIGHT", OrderSide.BUY, 200, val_p["LQ_OVERNIGHT"], sim_timestamp(0))
    assert not verify_approval_token(b"test-secret", tampered, tok)
