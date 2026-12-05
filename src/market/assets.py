"""Investable multi-asset universe and base correlation structure."""

from __future__ import annotations

import numpy as np

from src.models import Asset, AssetClass, LiquidityTier, Sector

DEFAULT_ASSETS: tuple[Asset, ...] = (
    Asset("EQ_LARGE_IT", "Nifty LargeCap IT ETF", AssetClass.EQUITY, Sector.TECHNOLOGY, LiquidityTier.HIGH, True, 45_000, 0.135, 0.21),
    Asset("EQ_LARGE_BANK", "Nifty Financials Leaders", AssetClass.EQUITY, Sector.FINANCIALS, LiquidityTier.HIGH, True, 32_000, 0.125, 0.20),
    Asset("EQ_PHARMA", "Healthcare Innovation Fund", AssetClass.EQUITY, Sector.HEALTHCARE, LiquidityTier.HIGH, True, 28_000, 0.115, 0.18),
    Asset("EQ_FMCG", "Consumer Staples Core", AssetClass.EQUITY, Sector.CONSUMER, LiquidityTier.HIGH, True, 38_000, 0.110, 0.16),
    Asset("EQ_ENERGY", "Conventional Energy Index", AssetClass.EQUITY, Sector.ENERGY, LiquidityTier.HIGH, False, 26_000, 0.120, 0.23),
    Asset("EQ_MID_TECH", "MidCap Digital Growth", AssetClass.EQUITY, Sector.TECHNOLOGY, LiquidityTier.MEDIUM, True, 19_000, 0.150, 0.26),
    Asset("EQ_MID_FIN", "MidCap Credit & NBFC", AssetClass.EQUITY, Sector.FINANCIALS, LiquidityTier.MEDIUM, False, 15_000, 0.145, 0.25),
    Asset("EQ_SMALL_CON", "SmallCap Discretionary", AssetClass.EQUITY, Sector.CONSUMER, LiquidityTier.LOW, False, 12_000, 0.160, 0.28),
    Asset("BD_SOV_GILT", "10Y Sovereign Gilt ETF", AssetClass.BONDS, Sector.SOVEREIGN, LiquidityTier.HIGH, True, 10_000, 0.072, 0.050),
    Asset("BD_CORP_AAA", "AAA Corporate Bond Fund", AssetClass.BONDS, Sector.CORPORATE_DEBT, LiquidityTier.HIGH, True, 11_000, 0.078, 0.045),
    Asset("BD_SHORT_DEBT", "Short Duration Debt ETF", AssetClass.BONDS, Sector.CORPORATE_DEBT, LiquidityTier.HIGH, True, 10_500, 0.068, 0.025),
    Asset("BD_CREDIT_OPP", "High Yield Credit Fund", AssetClass.BONDS, Sector.CORPORATE_DEBT, LiquidityTier.MEDIUM, False, 11_500, 0.088, 0.075),
    Asset("GD_SOV_GOLD", "Sovereign Gold Tranche", AssetClass.GOLD, Sector.PRECIOUS_METALS, LiquidityTier.HIGH, True, 50_000, 0.085, 0.130),
    Asset("GD_GOLD_ETF", "Physical Gold ETF", AssetClass.GOLD, Sector.PRECIOUS_METALS, LiquidityTier.HIGH, True, 42_000, 0.082, 0.135),
    Asset("LQ_OVERNIGHT", "Overnight Liquid Fund", AssetClass.LIQUID, Sector.MONEY_MARKET, LiquidityTier.HIGH, True, 10_000, 0.061, 0.006),
    Asset("LQ_TBILL_ETF", "91-Day T-Bill ETF", AssetClass.LIQUID, Sector.MONEY_MARKET, LiquidityTier.HIGH, True, 10_000, 0.063, 0.009),
    Asset("RT_COMM_REIT", "Commercial Office REIT", AssetClass.REIT, Sector.REAL_ESTATE, LiquidityTier.MEDIUM, True, 22_000, 0.095, 0.120),
    Asset("RT_INFRA_INVIT", "Infrastructure InvIT", AssetClass.REIT, Sector.REAL_ESTATE, LiquidityTier.LOW, False, 18_000, 0.102, 0.140),
)


def build_base_correlation(assets: tuple[Asset, ...] = DEFAULT_ASSETS) -> np.ndarray:
    """Build a symmetric positive-definite correlation matrix across asset classes."""
    n = len(assets)
    corr = np.eye(n, dtype=np.float64)
    pair_corr = {
        (AssetClass.EQUITY, AssetClass.EQUITY): 0.52,
        (AssetClass.BONDS, AssetClass.BONDS): 0.60,
        (AssetClass.GOLD, AssetClass.GOLD): 0.92,
        (AssetClass.LIQUID, AssetClass.LIQUID): 0.70,
        (AssetClass.REIT, AssetClass.REIT): 0.55,
        (AssetClass.EQUITY, AssetClass.BONDS): -0.15,
        (AssetClass.EQUITY, AssetClass.GOLD): -0.05,
        (AssetClass.EQUITY, AssetClass.LIQUID): 0.02,
        (AssetClass.EQUITY, AssetClass.REIT): 0.35,
        (AssetClass.BONDS, AssetClass.GOLD): 0.10,
        (AssetClass.BONDS, AssetClass.LIQUID): 0.18,
        (AssetClass.BONDS, AssetClass.REIT): 0.15,
        (AssetClass.GOLD, AssetClass.LIQUID): 0.02,
        (AssetClass.GOLD, AssetClass.REIT): 0.05,
        (AssetClass.LIQUID, AssetClass.REIT): 0.02,
    }
    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = assets[i].asset_class, assets[j].asset_class
            rho = pair_corr.get((ci, cj), pair_corr.get((cj, ci), 0.0))
            if ci == cj and assets[i].sector == assets[j].sector:
                rho = min(0.95, rho + 0.15)
            corr[i, j] = corr[j, i] = rho

    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-4)
    psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(psd))
    psd = psd / np.outer(d, d)
    np.fill_diagonal(psd, 1.0)
    return psd
