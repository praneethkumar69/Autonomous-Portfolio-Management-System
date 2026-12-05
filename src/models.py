"""Typed domain models and enums for the Autonomous Portfolio Management System."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, TypeVar

import numpy as np

T = TypeVar("T")


class AssetClass(str, Enum):
    EQUITY = "EQUITY"
    BONDS = "BONDS"
    GOLD = "GOLD"
    LIQUID = "LIQUID"
    REIT = "REIT"


class LiquidityTier(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class Sector(str, Enum):
    TECHNOLOGY = "TECHNOLOGY"
    FINANCIALS = "FINANCIALS"
    HEALTHCARE = "HEALTHCARE"
    ENERGY = "ENERGY"
    CONSUMER = "CONSUMER"
    SOVEREIGN = "SOVEREIGN"
    CORPORATE_DEBT = "CORPORATE_DEBT"
    PRECIOUS_METALS = "PRECIOUS_METALS"
    MONEY_MARKET = "MONEY_MARKET"
    REAL_ESTATE = "REAL_ESTATE"


class MarketRegime(str, Enum):
    BULL = "BULL"
    NORMAL = "NORMAL"
    ELEVATED = "ELEVATED"
    CRISIS = "CRISIS"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXECUTED = "EXECUTED"
    FAILED = "FAILED"


class ComplianceDecision(str, Enum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"


class MonitorAction(str, Enum):
    NONE = "NONE"
    REBALANCE = "REBALANCE"
    DE_RISK = "DE_RISK"


class Goal(str, Enum):
    RETIREMENT = "RETIREMENT"
    WEALTH_GROWTH = "WEALTH_GROWTH"
    CAPITAL_PRESERVATION = "CAPITAL_PRESERVATION"
    EDUCATION = "EDUCATION"
    INCOME = "INCOME"


@dataclass(frozen=True)
class Asset:
    asset_id: str
    name: str
    asset_class: AssetClass
    sector: Sector
    liquidity_tier: LiquidityTier
    esg_compliant: bool
    initial_price_paise: int
    base_annual_return: float
    base_annual_vol: float


@dataclass(frozen=True)
class ClientProfile:
    client_id: str
    archetype: str
    goal: Goal
    horizon_years: int
    risk_tolerance: float
    liquidity_need: float
    esg_only: bool
    excluded_sectors: frozenset[Sector]
    excluded_assets: frozenset[str]
    max_position: float
    asset_class_bounds: dict[AssetClass, tuple[float, float]]
    initial_capital_paise: int
    is_deliberately_infeasible: bool = False


@dataclass(frozen=True)
class RiskLimits:
    client_id: str
    max_equity_pct: float
    max_single_position: float
    volatility_ceiling: float
    drawdown_cap: float
    risk_aversion_lambda: float
    liquidity_floor: float
    effective_class_bounds: dict[AssetClass, tuple[float, float]]


@dataclass(frozen=True)
class MarketSnapshot:
    day: int
    prices_paise: dict[str, int]
    open_prices_paise: dict[str, int]
    missing_assets: frozenset[str]
    stale_assets: frozenset[str]
    regime: MarketRegime
    shock_events: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class MarketAnalysisOutput:
    day: int
    asset_ids: tuple[str, ...]
    expected_returns: np.ndarray
    cov_matrix: np.ndarray
    shrinkage_delta: float
    observed_regime: MarketRegime
    trend_scores: dict[str, float]
    valid_mask: np.ndarray


@dataclass(frozen=True)
class PortfolioState:
    client_id: str
    day: int
    cash_paise: int
    holdings: dict[str, int]
    peak_nav_paise: int


@dataclass(frozen=True)
class OptimizationResult:
    client_id: str
    day: int
    target_weights: dict[str, float]
    target_quantities: dict[str, int]
    expected_return: float
    expected_vol: float
    repaired: bool
    feasible: bool
    fallback_action: str | None = None


@dataclass(frozen=True)
class Order:
    order_id: str
    idempotency_key: str
    client_id: str
    day: int
    asset_id: str
    side: OrderSide
    qty: int
    limit_price_paise: int
    created_at: str


@dataclass(frozen=True)
class ApprovalToken:
    approval_id: str
    order_id: str
    idempotency_key: str
    client_id: str
    decision: ComplianceDecision
    reason: str
    token_hmac: str | None
    rules_checked: dict[str, bool]
    created_at: str


@dataclass(frozen=True)
class Trade:
    trade_id: str
    order_id: str
    approval_id: str
    idempotency_key: str
    client_id: str
    day: int
    asset_id: str
    side: OrderSide
    qty: int
    exec_price_paise: int
    gross_paise: int
    fee_paise: int
    slippage_paise: int
    net_cash_delta_paise: int
    executed_at: str


@dataclass(frozen=True)
class ComplianceEvent:
    day: int
    client_id: str
    order_id: str | None
    event_type: str
    severity: str
    rule_name: str
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MonitorReport:
    client_id: str
    day: int
    nav_paise: int
    cash_paise: int
    holdings_paise: int
    drawdown: float
    max_drift: float
    est_vol: float
    equity_pct: float
    action: MonitorAction
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class AgentResult(Generic[T]):
    agent_name: str
    success: bool
    output: T | None
    error: str | None
    latency_ns: int
