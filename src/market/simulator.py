"""Seeded correlated Geometric Brownian Motion market simulator."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.market.assets import DEFAULT_ASSETS, build_base_correlation
from src.models import Asset, AssetClass, MarketRegime, MarketSnapshot

TRADING_DAYS_PER_YEAR = 252


class MarketSimulator:
    """Deterministic multi-asset simulator with regimes, ±30% shocks, gaps, and missing/stale ticks."""

    def __init__(
        self,
        seed: int = 42,
        lookback_days: int = 60,
        num_days: int = 504,
        stress_mode: bool = False,
        assets: tuple[Asset, ...] = DEFAULT_ASSETS,
    ) -> None:
        self.seed = seed
        self.lookback_days = lookback_days
        self.num_days = num_days
        self.stress_mode = stress_mode
        self.assets = assets
        self.asset_ids = tuple(a.asset_id for a in assets)
        self._asset_idx = {a.asset_id: i for i, a in enumerate(assets)}
        self.total_days = lookback_days + num_days

        self.close_prices: np.ndarray = np.zeros((self.total_days, len(assets)), dtype=np.int64)
        self.open_prices: np.ndarray = np.zeros((self.total_days, len(assets)), dtype=np.int64)
        self.regimes: list[MarketRegime] = []
        self.shocks_by_day: dict[int, list[dict[str, Any]]] = {}
        self._missing_ticks: dict[int, set[str]] = {}
        self._stale_ticks: dict[int, set[str]] = {}

        self._generate()

    def _generate(self) -> None:
        rng = np.random.default_rng(self.seed)
        n_assets = len(self.assets)
        base_corr = build_base_correlation(self.assets)

        # Build crisis correlation (equities correlate tightly in crisis)
        crisis_corr = base_corr.copy()
        for i in range(n_assets):
            for j in range(i + 1, n_assets):
                if (
                    self.assets[i].asset_class == AssetClass.EQUITY
                    and self.assets[j].asset_class == AssetClass.EQUITY
                ):
                    crisis_corr[i, j] = crisis_corr[j, i] = 0.82
        eigvals, eigvecs = np.linalg.eigh(crisis_corr)
        eigvals = np.maximum(eigvals, 1e-4)
        crisis_corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
        d = np.sqrt(np.diag(crisis_corr))
        crisis_corr /= np.outer(d, d)

        chol_normal = np.linalg.cholesky(base_corr)
        chol_crisis = np.linalg.cholesky(crisis_corr)

        base_mu = np.array([a.base_annual_return for a in self.assets], dtype=np.float64)
        base_sigma = np.array([a.base_annual_vol for a in self.assets], dtype=np.float64)
        equity_mask = np.array([a.asset_class == AssetClass.EQUITY for a in self.assets])
        liquid_mask = np.array([a.asset_class == AssetClass.LIQUID for a in self.assets])

        prices_f = np.array([float(a.initial_price_paise) for a in self.assets], dtype=np.float64)
        self.close_prices[0] = np.maximum(100, np.rint(prices_f).astype(np.int64))
        self.open_prices[0] = self.close_prices[0].copy()

        regime = MarketRegime.NORMAL
        self.regimes.append(regime)

        if self.stress_mode:
            transitions = {
                MarketRegime.BULL: (0.88, 0.08, 0.03, 0.01),
                MarketRegime.NORMAL: (0.04, 0.84, 0.09, 0.03),
                MarketRegime.ELEVATED: (0.01, 0.12, 0.77, 0.10),
                MarketRegime.CRISIS: (0.00, 0.05, 0.25, 0.70),
            }
            shock_prob = 0.018
        else:
            transitions = {
                MarketRegime.BULL: (0.94, 0.05, 0.01, 0.00),
                MarketRegime.NORMAL: (0.04, 0.91, 0.04, 0.01),
                MarketRegime.ELEVATED: (0.01, 0.18, 0.76, 0.05),
                MarketRegime.CRISIS: (0.00, 0.10, 0.30, 0.60),
            }
            shock_prob = 0.006

        regime_order = (
            MarketRegime.BULL,
            MarketRegime.NORMAL,
            MarketRegime.ELEVATED,
            MarketRegime.CRISIS,
        )
        dt = 1.0 / TRADING_DAYS_PER_YEAR
        sqrt_dt = np.sqrt(dt)

        for t in range(1, self.total_days):
            probs = transitions[regime]
            regime = regime_order[int(rng.choice(4, p=probs))]
            self.regimes.append(regime)

            if regime == MarketRegime.BULL:
                mu_mult, vol_mult, chol = 1.25, 0.85, chol_normal
            elif regime == MarketRegime.NORMAL:
                mu_mult, vol_mult, chol = 1.00, 1.00, chol_normal
            elif regime == MarketRegime.ELEVATED:
                mu_mult, vol_mult, chol = 0.40, 1.55, chol_normal
            else:  # CRISIS
                mu_mult, vol_mult, chol = -1.20, 2.30, chol_crisis

            mu_t = base_mu * np.where(equity_mask, mu_mult, 1.0 if mu_mult > 0 else 0.7)
            sigma_t = base_sigma * np.where(liquid_mask, 1.0, vol_mult)

            z = rng.standard_normal(n_assets)
            corr_z = chol @ z

            # Overnight gap + intraday return
            gap_z = rng.standard_normal(n_assets)
            gap_ret = 0.25 * sigma_t * sqrt_dt * gap_z
            open_f = prices_f * np.exp(gap_ret)
            self.open_prices[t] = np.maximum(100, np.rint(open_f).astype(np.int64))

            log_ret = (mu_t - 0.5 * sigma_t ** 2) * dt + sigma_t * sqrt_dt * corr_z

            # Occasional ±30% shock events during simulation window
            sim_day = t - self.lookback_days
            if sim_day >= 5 and rng.random() < shock_prob:
                non_liq_indices = [i for i, a in enumerate(self.assets) if a.asset_class != AssetClass.LIQUID]
                shocked_idx = int(rng.choice(non_liq_indices))
                direction = -1.0 if (regime in (MarketRegime.ELEVATED, MarketRegime.CRISIS) or rng.random() < 0.65) else 1.0
                mag = float(rng.uniform(0.15, 0.30)) * direction
                log_ret[shocked_idx] = float(np.log1p(max(-0.30, min(0.30, mag))))
                self.shocks_by_day.setdefault(sim_day, []).append(
                    {
                        "day": sim_day,
                        "asset_id": self.assets[shocked_idx].asset_id,
                        "pct_shock": round(mag * 100.0, 2),
                        "regime": regime.value,
                    }
                )

            prices_f = np.maximum(100.0, prices_f * np.exp(log_ret))
            self.close_prices[t] = np.maximum(100, np.rint(prices_f).astype(np.int64))

    def inject_missing_tick(self, sim_day: int, asset_id: str) -> None:
        self._missing_ticks.setdefault(sim_day, set()).add(asset_id)

    def inject_stale_tick(self, sim_day: int, asset_id: str) -> None:
        self._stale_ticks.setdefault(sim_day, set()).add(asset_id)
        t = self.lookback_days + sim_day
        idx = self._asset_idx[asset_id]
        if t > 0:
            self.close_prices[t, idx] = self.close_prices[t - 1, idx]
            self.open_prices[t, idx] = self.open_prices[t - 1, idx]

    def inject_shock(self, sim_day: int, asset_id: str, pct_return: float) -> None:
        """Deterministically apply a single-day shock (clamped to [-0.30, 0.30]) from sim_day onward."""
        pct_return = max(-0.30, min(0.30, pct_return))
        t = self.lookback_days + sim_day
        idx = self._asset_idx[asset_id]
        factor = 1.0 + pct_return
        self.close_prices[t:, idx] = np.maximum(
            100, np.rint(self.close_prices[t:, idx] * factor).astype(np.int64)
        )
        self.open_prices[t, idx] = self.close_prices[t, idx]
        self.shocks_by_day.setdefault(sim_day, []).append(
            {
                "day": sim_day,
                "asset_id": asset_id,
                "pct_shock": round(pct_return * 100.0, 2),
                "regime": self.regimes[t].value,
            }
        )

    def get_snapshot(self, sim_day: int) -> MarketSnapshot:
        t = self.lookback_days + sim_day
        missing = frozenset(self._missing_ticks.get(sim_day, ()))
        stale = frozenset(self._stale_ticks.get(sim_day, ()))
        prices: dict[str, int] = {}
        opens: dict[str, int] = {}
        for idx, asset_id in enumerate(self.asset_ids):
            if asset_id in missing:
                continue
            prices[asset_id] = int(self.close_prices[t, idx])
            opens[asset_id] = int(self.open_prices[t, idx])
        return MarketSnapshot(
            day=sim_day,
            prices_paise=prices,
            open_prices_paise=opens,
            missing_assets=missing,
            stale_assets=stale,
            regime=self.regimes[t],
            shock_events=tuple(self.shocks_by_day.get(sim_day, ())),
        )

    def get_valuation_prices(self, sim_day: int) -> dict[str, int]:
        """Return last known valid price for every asset on sim_day (for NAV conservation)."""
        t = self.lookback_days + sim_day
        valuation: dict[str, int] = {}
        for idx, asset_id in enumerate(self.asset_ids):
            k = t
            while k > 0 and asset_id in self._missing_ticks.get(k - self.lookback_days, ()):
                k -= 1
            valuation[asset_id] = int(self.close_prices[k, idx])
        return valuation

    def get_price_history(self, sim_day: int, window: int = 60) -> np.ndarray:
        """Return (window+1, n_assets) float price matrix up to sim_day with missing ticks forward-filled."""
        t_end = self.lookback_days + sim_day
        t_start = max(0, t_end - window)
        hist = self.close_prices[t_start : t_end + 1].astype(np.float64).copy()
        for row_offset, abs_t in enumerate(range(t_start, t_end + 1)):
            s_day = abs_t - self.lookback_days
            missing = self._missing_ticks.get(s_day)
            if missing and row_offset > 0:
                for asset_id in missing:
                    idx = self._asset_idx[asset_id]
                    hist[row_offset, idx] = hist[row_offset - 1, idx]
        return hist
