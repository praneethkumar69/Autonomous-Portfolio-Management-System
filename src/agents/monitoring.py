"""Monitoring Agent: drift, drawdown, and limit-proximity triggers."""

from __future__ import annotations

import numpy as np

from src.agents.base import BaseAgent
from src.models import (
    Asset,
    AssetClass,
    MarketAnalysisOutput,
    MonitorAction,
    MonitorReport,
    PortfolioState,
    RiskLimits,
)
from src.money import compute_portfolio_value


class MonitoringAgent(BaseAgent[MonitorReport]):
    """Monitors portfolio drift, drawdown, and risk-limit proximity daily."""

    def __init__(
        self,
        assets: tuple[Asset, ...],
        drift_threshold: float = 0.05,
        limit_proximity_ratio: float = 0.92,
        timeout_sec: float = 5.0,
    ) -> None:
        super().__init__(name="MonitoringAgent", timeout_sec=timeout_sec)
        self.assets = assets
        self.asset_map = {a.asset_id: a for a in assets}
        self.asset_idx = {a.asset_id: i for i, a in enumerate(assets)}
        self.drift_threshold = drift_threshold
        self.limit_proximity_ratio = limit_proximity_ratio

    def run(
        self,
        state: PortfolioState,
        limits: RiskLimits,
        analysis: MarketAnalysisOutput,
        valuation_prices: dict[str, int],
        target_weights: dict[str, float] | None = None,
    ) -> MonitorReport:
        nav = compute_portfolio_value(state.cash_paise, state.holdings, valuation_prices)
        holdings_paise = nav - state.cash_paise
        peak = max(state.peak_nav_paise, nav)
        drawdown = (peak - nav) / peak if peak > 0 else 0.0

        w_vec = np.zeros(len(self.assets), dtype=np.float64)
        eq_val = 0
        max_drift = 0.0
        for aid, qty in state.holdings.items():
            if qty <= 0:
                continue
            val = qty * valuation_prices[aid]
            w_vec[self.asset_idx[aid]] = val / nav if nav > 0 else 0.0
            if self.asset_map[aid].asset_class == AssetClass.EQUITY:
                eq_val += val

        equity_pct = eq_val / nav if nav > 0 else 0.0
        est_vol = float(np.sqrt(max(0.0, float(w_vec @ analysis.cov_matrix @ w_vec))))

        if target_weights:
            for i, asset in enumerate(self.assets):
                tw = target_weights.get(asset.asset_id, 0.0)
                max_drift = max(max_drift, abs(float(w_vec[i]) - tw))

        reasons: list[str] = []
        action = MonitorAction.NONE

        if drawdown >= limits.drawdown_cap:
            action = MonitorAction.DE_RISK
            reasons.append(f"Drawdown {drawdown:.2%} >= cap {limits.drawdown_cap:.2%}")
        elif est_vol > limits.volatility_ceiling + 1e-4:
            action = MonitorAction.DE_RISK
            reasons.append(f"Vol {est_vol:.2%} > ceiling {limits.volatility_ceiling:.2%}")
        elif equity_pct > limits.max_equity_pct + 1e-4:
            action = MonitorAction.DE_RISK
            reasons.append(f"Equity {equity_pct:.2%} > cap {limits.max_equity_pct:.2%}")
        elif max_drift > self.drift_threshold:
            action = MonitorAction.REBALANCE
            reasons.append(f"Weight drift {max_drift:.2%} > {self.drift_threshold:.2%}")
        elif (
            est_vol >= self.limit_proximity_ratio * limits.volatility_ceiling
            and max_drift > 0.015
        ):
            action = MonitorAction.REBALANCE
            reasons.append("Volatility approaching ceiling with portfolio drift")
        elif (
            equity_pct >= self.limit_proximity_ratio * limits.max_equity_pct
            and limits.max_equity_pct > 0
            and max_drift > 0.015
        ):
            action = MonitorAction.REBALANCE
            reasons.append("Equity allocation approaching cap with portfolio drift")

        return MonitorReport(
            client_id=state.client_id,
            day=state.day,
            nav_paise=nav,
            cash_paise=state.cash_paise,
            holdings_paise=holdings_paise,
            drawdown=drawdown,
            max_drift=max_drift,
            est_vol=est_vol,
            equity_pct=equity_pct,
            action=action,
            reasons=tuple(reasons),
        )
