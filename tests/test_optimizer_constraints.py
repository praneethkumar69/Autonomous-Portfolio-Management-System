"""Property-based (Hypothesis) and unit tests for optimizer constraints and deterministic repair."""

from hypothesis import given, settings, strategies as st
import numpy as np

from src.agents.market_analysis import MarketAnalysisAgent
from src.agents.optimization import (
    OptimizationAgent,
    check_linear_feasibility,
    linear_repair,
    optimize_and_repair,
    verify_portfolio_constraints,
)
from src.market.assets import DEFAULT_ASSETS
from src.market.simulator import MarketSimulator
from src.models import AssetClass, ClientProfile, Goal, LiquidityTier, PortfolioState, RiskLimits


def _market_ctx():
    sim = MarketSimulator(seed=42, num_days=30)
    snap = sim.get_snapshot(0)
    ma = MarketAnalysisAgent(sim.assets).run(snap, sim.get_price_history(0))
    class_indices = {ac: [] for ac in AssetClass}
    for i, a in enumerate(sim.assets):
        class_indices[a.asset_class].append(i)
    liq_mask = np.array([a.liquidity_tier == LiquidityTier.HIGH for a in sim.assets], dtype=bool)
    return sim, snap, ma, class_indices, liq_mask


_SIM, _SNAP, _MA, _CLASS_IDX, _LIQ_MASK = _market_ctx()


@given(
    eq_lo=st.floats(min_value=0.0, max_value=0.35),
    eq_hi=st.floats(min_value=0.25, max_value=0.80),
    bd_lo=st.floats(min_value=0.0, max_value=0.40),
    bd_hi=st.floats(min_value=0.20, max_value=0.80),
    lq_lo=st.floats(min_value=0.0, max_value=0.30),
    lq_hi=st.floats(min_value=0.15, max_value=0.60),
    max_pos=st.floats(min_value=0.12, max_value=0.40),
    liq_floor=st.floats(min_value=0.05, max_value=0.50),
    sigma_max=st.floats(min_value=0.04, max_value=0.30),
    risk_lambda=st.floats(min_value=0.1, max_value=4.0),
    esg_only=st.booleans(),
)
@settings(max_examples=60, deadline=None)
def test_hypothesis_random_constraints_always_satisfied_when_feasible(
    eq_lo, eq_hi, bd_lo, bd_hi, lq_lo, lq_hi, max_pos, liq_floor, sigma_max, risk_lambda, esg_only
):
    if eq_hi < eq_lo:
        eq_hi = eq_lo
    if bd_hi < bd_lo:
        bd_hi = bd_lo
    if lq_hi < lq_lo:
        lq_hi = lq_lo

    bounds = {
        AssetClass.EQUITY: (eq_lo, eq_hi),
        AssetClass.BONDS: (bd_lo, bd_hi),
        AssetClass.GOLD: (0.0, 0.25),
        AssetClass.LIQUID: (lq_lo, lq_hi),
        AssetClass.REIT: (0.0, 0.20),
    }
    elig = np.array(
        [not esg_only or a.esg_compliant for a in DEFAULT_ASSETS], dtype=bool
    )
    w, feasible, _, _ = optimize_and_repair(
        mu=_MA.expected_returns,
        cov_matrix=_MA.cov_matrix,
        risk_lambda=risk_lambda,
        eligible_mask=elig,
        liquid_mask=_LIQ_MASK,
        class_indices=_CLASS_IDX,
        class_bounds=bounds,
        max_pos=max_pos,
        liquidity_floor=liq_floor,
        sigma_max=sigma_max,
    )
    if feasible:
        assert w is not None
        ok, msg = verify_portfolio_constraints(
            w, elig, _LIQ_MASK, _CLASS_IDX, bounds, max_pos, liq_floor, _MA.cov_matrix, sigma_max
        )
        assert ok, f"Repaired feasible weights violated constraint: {msg}"


def test_deterministic_repair_fixes_overshooting_raw_weights():
    bounds = {
        AssetClass.EQUITY: (0.20, 0.45),
        AssetClass.BONDS: (0.25, 0.55),
        AssetClass.GOLD: (0.05, 0.15),
        AssetClass.LIQUID: (0.10, 0.35),
        AssetClass.REIT: (0.00, 0.10),
    }
    elig = np.ones(len(DEFAULT_ASSETS), dtype=bool)
    raw = np.zeros(len(DEFAULT_ASSETS))
    raw[0] = 0.90  # massive position cap & equity cap breach
    raw[10] = 0.30
    repaired = linear_repair(raw, elig, _LIQ_MASK, _CLASS_IDX, bounds, 0.20, 0.25)
    assert repaired is not None
    ok, msg = verify_portfolio_constraints(
        repaired, elig, _LIQ_MASK, _CLASS_IDX, bounds, 0.20, 0.25, _MA.cov_matrix, 0.50
    )
    assert ok, msg


def test_infeasible_constraints_trigger_safe_fallback():
    profile = ClientProfile(
        client_id="CL_INF",
        archetype="CONFLICT",
        goal=Goal.WEALTH_GROWTH,
        horizon_years=10,
        risk_tolerance=0.5,
        liquidity_need=0.20,
        esg_only=False,
        excluded_sectors=frozenset(),
        excluded_assets=frozenset(),
        max_position=0.25,
        asset_class_bounds={
            AssetClass.EQUITY: (0.70, 0.85),
            AssetClass.BONDS: (0.50, 0.70),  # 0.70 + 0.50 = 1.20 > 1.0
            AssetClass.GOLD: (0.0, 0.10),
            AssetClass.LIQUID: (0.0, 0.20),
            AssetClass.REIT: (0.0, 0.10),
        },
        initial_capital_paise=10_000_000,
        is_deliberately_infeasible=True,
    )
    limits = RiskLimits(
        client_id="CL_INF",
        max_equity_pct=0.85,
        max_single_position=0.25,
        volatility_ceiling=0.20,
        drawdown_cap=0.20,
        risk_aversion_lambda=2.0,
        liquidity_floor=0.20,
        effective_class_bounds=profile.asset_class_bounds,
    )
    state = PortfolioState("CL_INF", 0, 10_000_000, {}, 10_000_000)
    res = OptimizationAgent(_SIM.assets).run(
        profile, limits, _MA, _SNAP, state, _SIM.get_valuation_prices(0)
    )
    assert not res.feasible
    assert res.fallback_action is not None
    assert sum(res.target_quantities.values()) == 0
