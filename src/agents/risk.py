"""Risk Assessment Agent: derives quantitative per-client limits from client profiles."""

from __future__ import annotations

from src.agents.base import BaseAgent
from src.models import AssetClass, ClientProfile, RiskLimits


class RiskAgent(BaseAgent[RiskLimits]):
    """Translates qualitative/profile attributes into enforceable numerical risk limits."""

    def __init__(self, timeout_sec: float = 5.0) -> None:
        super().__init__(name="RiskAgent", timeout_sec=timeout_sec)

    def run(self, profile: ClientProfile) -> RiskLimits:
        rt = max(0.0, min(1.0, float(profile.risk_tolerance)))
        horizon_adj = min(0.05, max(-0.04, (profile.horizon_years - 10) * 0.004))

        eq_lo, eq_hi = profile.asset_class_bounds[AssetClass.EQUITY]
        # Risk-derived equity cap; respects profile's own upper bound
        risk_eq_cap = round(max(0.15, min(0.90, 0.24 + 0.65 * rt + horizon_adj)), 4)
        max_equity_pct = round(min(eq_hi, risk_eq_cap), 4)

        max_single_position = round(
            min(profile.max_position, 0.16 + 0.18 * rt), 4
        )
        volatility_ceiling = round(max(0.05, 0.065 + 0.165 * rt), 4)
        drawdown_cap = round(max(0.07, 0.08 + 0.17 * rt), 4)
        risk_aversion_lambda = round(0.25 + 3.75 * rt, 4)
        liquidity_floor = round(max(0.0, min(1.0, profile.liquidity_need)), 4)

        effective_bounds = dict(profile.asset_class_bounds)
        effective_bounds[AssetClass.EQUITY] = (eq_lo, max_equity_pct)

        return RiskLimits(
            client_id=profile.client_id,
            max_equity_pct=max_equity_pct,
            max_single_position=max_single_position,
            volatility_ceiling=volatility_ceiling,
            drawdown_cap=drawdown_cap,
            risk_aversion_lambda=risk_aversion_lambda,
            liquidity_floor=liquidity_floor,
            effective_class_bounds=effective_bounds,
        )
