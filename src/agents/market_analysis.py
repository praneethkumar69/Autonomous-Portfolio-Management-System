"""Market Analysis Agent: Ledoit-Wolf shrinkage covariance, shrunk returns, and regime detection."""

from __future__ import annotations

import numpy as np

from src.agents.base import BaseAgent
from src.models import Asset, MarketAnalysisOutput, MarketRegime, MarketSnapshot

TRADING_DAYS_PER_YEAR = 252


def ledoit_wolf_shrinkage_cov(daily_returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute Ledoit-Wolf-style shrunk annualized covariance matrix (OAS/scaled-identity target)."""
    t_obs, n_assets = daily_returns.shape
    if t_obs < 3:
        cov = np.eye(n_assets, dtype=np.float64) * (0.15 ** 2)
        return cov, 1.0

    centered = daily_returns - daily_returns.mean(axis=0, keepdims=True)
    sample_daily = (centered.T @ centered) / max(1, t_obs - 1)
    sample_ann = sample_daily * TRADING_DAYS_PER_YEAR

    tr_s = float(np.trace(sample_ann))
    tr_s2 = float(np.sum(sample_ann * sample_ann))
    mu_var = tr_s / n_assets
    target = np.eye(n_assets, dtype=np.float64) * mu_var

    # Oracle Approximating Shrinkage (Chen et al.) closed-form shrinkage intensity
    denom = (t_obs + 1.0 - 2.0 / n_assets) * max(1e-12, tr_s2 - (tr_s ** 2) / n_assets)
    num = (1.0 - 2.0 / n_assets) * tr_s2 + tr_s ** 2
    delta = float(np.clip(num / max(1e-12, denom), 0.05, 0.95))

    shrunk = (1.0 - delta) * sample_ann + delta * target
    shrunk = 0.5 * (shrunk + shrunk.T)
    shrunk += np.eye(n_assets, dtype=np.float64) * 1e-6
    return shrunk, delta


class MarketAnalysisAgent(BaseAgent[MarketAnalysisOutput]):
    """Estimates shrunk covariance, shrunk expected returns, and market regime signals."""

    def __init__(self, assets: tuple[Asset, ...], timeout_sec: float = 5.0) -> None:
        super().__init__(name="MarketAnalysisAgent", timeout_sec=timeout_sec)
        self.assets = assets
        self.asset_ids = tuple(a.asset_id for a in assets)
        self.prior_returns = np.array([a.base_annual_return for a in assets], dtype=np.float64)

    def run(
        self,
        snapshot: MarketSnapshot,
        price_history: np.ndarray,
    ) -> MarketAnalysisOutput:
        if price_history.ndim != 2 or price_history.shape[1] != len(self.assets):
            raise ValueError(
                f"Expected price_history shape (*, {len(self.assets)}), got {price_history.shape}"
            )
        if np.any(price_history <= 0):
            raise ValueError("price_history contains non-positive prices")

        daily_returns = np.diff(price_history, axis=0) / price_history[:-1]
        cov_matrix, delta = ledoit_wolf_shrinkage_cov(daily_returns)

        sample_ann_ret = np.clip(
            daily_returns.mean(axis=0) * TRADING_DAYS_PER_YEAR, -0.35, 0.45
        )
        # Shrink noisy sample means toward fundamental asset-class priors
        alpha = 0.65
        expected_returns = (1.0 - alpha) * sample_ann_ret + alpha * self.prior_returns

        # Volatility ratio for regime classification (short 10d vs full window)
        short_w = min(10, daily_returns.shape[0])
        vol_long = float(np.mean(np.sqrt(np.diag(cov_matrix))))
        vol_short = float(
            np.mean(np.std(daily_returns[-short_w:], axis=0) * np.sqrt(TRADING_DAYS_PER_YEAR))
        )
        vol_ratio = vol_short / max(1e-6, vol_long)

        if vol_ratio > 1.75 or snapshot.regime == MarketRegime.CRISIS:
            observed_regime = MarketRegime.CRISIS
        elif vol_ratio > 1.30 or snapshot.regime == MarketRegime.ELEVATED:
            observed_regime = MarketRegime.ELEVATED
        elif vol_ratio < 0.85 and float(np.mean(daily_returns[-short_w:])) > 0:
            observed_regime = MarketRegime.BULL
        else:
            observed_regime = MarketRegime.NORMAL

        trend_w = min(20, daily_returns.shape[0])
        cum_trend = np.prod(1.0 + daily_returns[-trend_w:], axis=0) - 1.0
        trend_scores = {
            aid: round(float(cum_trend[i]), 6) for i, aid in enumerate(self.asset_ids)
        }

        bad_assets = snapshot.missing_assets | snapshot.stale_assets
        valid_mask = np.array([aid not in bad_assets for aid in self.asset_ids], dtype=bool)

        return MarketAnalysisOutput(
            day=snapshot.day,
            asset_ids=self.asset_ids,
            expected_returns=expected_returns,
            cov_matrix=cov_matrix,
            shrinkage_delta=delta,
            observed_regime=observed_regime,
            trend_scores=trend_scores,
            valid_mask=valid_mask,
        )
