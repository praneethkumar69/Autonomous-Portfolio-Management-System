"""Compliance Agent: deterministic rule engine and cryptographic approval gate."""

from __future__ import annotations

import hashlib
import hmac
from typing import Iterable

import numpy as np

from src.agents.base import BaseAgent
from src.config import sim_timestamp
from src.models import (
    ApprovalToken,
    Asset,
    AssetClass,
    ClientProfile,
    ComplianceDecision,
    ComplianceEvent,
    LiquidityTier,
    MarketAnalysisOutput,
    MarketSnapshot,
    Order,
    OrderSide,
    PortfolioState,
    RiskLimits,
)
from src.money import apply_slippage, bps_fee, compute_portfolio_value
from src.storage.audit import canonical_json


def sign_approval_token(
    secret: bytes,
    approval_id: str,
    order: Order,
    decision: ComplianceDecision,
) -> str:
    """Create HMAC-SHA256 signature binding an approval decision to exact order fields."""
    payload = canonical_json(
        {
            "approval_id": approval_id,
            "order_id": order.order_id,
            "idempotency_key": order.idempotency_key,
            "client_id": order.client_id,
            "day": order.day,
            "asset_id": order.asset_id,
            "side": order.side.value,
            "qty": order.qty,
            "limit_price_paise": order.limit_price_paise,
            "decision": decision.value,
        }
    )
    return hmac.new(secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()


def verify_approval_token(
    secret: bytes,
    order: Order,
    approval: ApprovalToken,
) -> bool:
    """Verify cryptographic signature and exact binding between Order and ApprovalToken."""
    if approval.decision != ComplianceDecision.APPROVE or not approval.token_hmac:
        return False
    if (
        approval.order_id != order.order_id
        or approval.idempotency_key != order.idempotency_key
        or approval.client_id != order.client_id
    ):
        return False
    expected = sign_approval_token(secret, approval.approval_id, order, approval.decision)
    return hmac.compare_digest(expected, approval.token_hmac)


class ComplianceAgent(BaseAgent[tuple[ApprovalToken, list[ComplianceEvent]]]):
    """Pure deterministic compliance rule engine — the sole authority to approve trades."""

    def __init__(
        self,
        assets: tuple[Asset, ...],
        hmac_secret: bytes,
        tx_cost_bps: float = 10.0,
        slippage_bps: float = 5.0,
        timeout_sec: float = 5.0,
    ) -> None:
        super().__init__(name="ComplianceAgent", timeout_sec=timeout_sec)
        self.assets = assets
        self.asset_map = {a.asset_id: a for a in assets}
        self.asset_idx = {a.asset_id: i for i, a in enumerate(assets)}
        self.hmac_secret = hmac_secret
        self.tx_cost_bps = tx_cost_bps
        self.slippage_bps = slippage_bps

    def _portfolio_metrics(
        self,
        cash_paise: int,
        holdings: dict[str, int],
        prices_paise: dict[str, int],
        cov_matrix: np.ndarray,
    ) -> tuple[int, dict[AssetClass, float], float, float]:
        nav = compute_portfolio_value(cash_paise, holdings, prices_paise)
        if nav <= 0:
            return 0, {ac: 0.0 for ac in AssetClass}, 1.0, 0.0

        class_vals: dict[AssetClass, int] = {ac: 0 for ac in AssetClass}
        liq_val = cash_paise
        w_vec = np.zeros(len(self.assets), dtype=np.float64)

        for aid, qty in holdings.items():
            if qty <= 0:
                continue
            asset = self.asset_map[aid]
            val = qty * prices_paise[aid]
            class_vals[asset.asset_class] += val
            if asset.liquidity_tier == LiquidityTier.HIGH:
                liq_val += val
            w_vec[self.asset_idx[aid]] = val / nav

        class_weights = {ac: v / nav for ac, v in class_vals.items()}
        # Uninvested cash is money-market equivalent for liquidity check
        liq_ratio = liq_val / nav
        port_vol = float(np.sqrt(max(0.0, float(w_vec @ cov_matrix @ w_vec))))
        return nav, class_weights, liq_ratio, port_vol

    @staticmethod
    def _class_l1_violation(
        class_weights: dict[AssetClass, float],
        bounds: dict[AssetClass, tuple[float, float]],
    ) -> float:
        err = 0.0
        for ac, (lo, hi) in bounds.items():
            w = class_weights.get(ac, 0.0)
            if w < lo:
                err += lo - w
            elif w > hi:
                err += w - hi
        return err

    def run(
        self,
        order: Order,
        state: PortfolioState,
        profile: ClientProfile,
        limits: RiskLimits,
        snapshot: MarketSnapshot,
        analysis: MarketAnalysisOutput,
        valuation_prices: dict[str, int],
        batch_post_state: PortfolioState | None = None,
        seq_num: int = 0,
    ) -> tuple[ApprovalToken, list[ComplianceEvent]]:
        rules: dict[str, bool] = {}
        reasons: list[str] = []
        events: list[ComplianceEvent] = []

        asset = self.asset_map.get(order.asset_id)
        bad_ticks = snapshot.missing_assets | snapshot.stale_assets
        live_price = snapshot.prices_paise.get(order.asset_id, 0)

        # 1. Valid order & market data
        valid_data = (
            order.client_id == state.client_id
            and order.client_id == profile.client_id
            and order.qty > 0
            and asset is not None
            and order.asset_id not in bad_ticks
            and live_price > 0
        )
        rules["VALID_MARKET_DATA"] = valid_data
        if not valid_data:
            reasons.append("Missing/stale market price or invalid order parameters")

        # 2. Exclusions / ESG
        if asset is not None:
            excl_ok = (
                asset.asset_id not in profile.excluded_assets
                and asset.sector not in profile.excluded_sectors
                and (not profile.esg_only or asset.esg_compliant)
            )
        else:
            excl_ok = False
        # Allow selling an already-held excluded asset to exit it, forbid buying it
        if order.side == OrderSide.SELL and asset is not None and not excl_ok:
            excl_ok = True
        rules["EXCLUSION_RULE"] = excl_ok
        if not excl_ok:
            reasons.append("Asset violates client exclusions or ESG restriction")

        # 3. Suitability
        if asset is not None:
            ac_lo, ac_hi = limits.effective_class_bounds[asset.asset_class]
            suit_ok = True
            if order.side == OrderSide.BUY:
                if ac_hi <= 0.0:
                    suit_ok = False
                if asset.asset_class == AssetClass.EQUITY and limits.max_equity_pct <= 0.0:
                    suit_ok = False
        else:
            suit_ok = False
        rules["SUITABILITY_RULE"] = suit_ok
        if not suit_ok:
            reasons.append("Asset class is unsuitable (zero allocation cap)")

        # 4. No shorts / Cash sufficiency
        cur_qty = state.holdings.get(order.asset_id, 0)
        if order.side == OrderSide.SELL:
            no_short_ok = order.qty <= cur_qty
            cash_ok = True
            est_exec = apply_slippage(max(1, live_price), self.slippage_bps, is_buy=False)
            est_gross = order.qty * est_exec
            est_fee = bps_fee(est_gross, self.tx_cost_bps)
            cash_delta = est_gross - est_fee
        else:
            no_short_ok = True
            est_exec = apply_slippage(max(1, live_price), self.slippage_bps, is_buy=True)
            est_gross = order.qty * est_exec
            est_fee = bps_fee(est_gross, self.tx_cost_bps)
            cash_delta = -(est_gross + est_fee)
            cash_ok = (state.cash_paise + cash_delta) >= 0

        rules["NO_SHORT_RULE"] = no_short_ok
        if not no_short_ok:
            reasons.append(f"Short sale blocked: sell {order.qty} > held {cur_qty}")
        rules["CASH_SUFFICIENCY_RULE"] = cash_ok
        if not cash_ok:
            reasons.append("Insufficient cash for buy order + fee/slippage")

        # Build post-order state for position/class/risk checks
        post_holdings = dict(state.holdings)
        post_holdings[order.asset_id] = (
            cur_qty + order.qty if order.side == OrderSide.BUY else max(0, cur_qty - order.qty)
        )
        post_cash = max(0, state.cash_paise + cash_delta)

        # If data/basic checks failed, skip portfolio math and reject
        if valid_data and asset is not None:
            pre_nav, pre_cw, pre_liq, pre_vol = self._portfolio_metrics(
                state.cash_paise, state.holdings, valuation_prices, analysis.cov_matrix
            )
            post_nav, post_cw, post_liq, post_vol = self._portfolio_metrics(
                post_cash, post_holdings, valuation_prices, analysis.cov_matrix
            )

            # 5. Single position cap (for BUY)
            if order.side == OrderSide.BUY and post_nav > 0:
                pos_w = (post_holdings[order.asset_id] * valuation_prices[order.asset_id]) / post_nav
                pos_ok = pos_w <= limits.max_single_position + 1e-6
            else:
                pos_ok = True
            rules["POSITION_CAP_RULE"] = pos_ok
            if not pos_ok:
                reasons.append(f"Position weight exceeds cap {limits.max_single_position:.4f}")

            # 6. Asset-class bounds
            # Always check strict upper bound on BUY for the order's class
            ac = asset.asset_class
            _, ac_upper = limits.effective_class_bounds[ac]
            if order.side == OrderSide.BUY:
                upper_ok = post_cw[ac] <= ac_upper + 1e-6
            else:
                upper_ok = True

            # Evaluate full-class bounds against batch_post_state (when part of rebalance) or post_order
            eval_cash = batch_post_state.cash_paise if batch_post_state else post_cash
            eval_holdings = batch_post_state.holdings if batch_post_state else post_holdings
            _, eval_cw, eval_liq, eval_vol = self._portfolio_metrics(
                eval_cash, eval_holdings, valuation_prices, analysis.cov_matrix
            )

            pre_l1 = self._class_l1_violation(pre_cw, limits.effective_class_bounds)
            eval_l1 = self._class_l1_violation(eval_cw, limits.effective_class_bounds)
            # In a coordinated batch, allow tiny 0.015 integer-quantization tolerance on lower bounds only;
            # upper bounds are always strictly checked.
            if batch_post_state is not None:
                upper_all_ok = all(
                    eval_cw[c] <= limits.effective_class_bounds[c][1] + 1e-6
                    for c in AssetClass
                )
                lower_all_ok = all(
                    eval_cw[c] >= limits.effective_class_bounds[c][0] - 0.015
                    for c in AssetClass
                )
                class_ok = upper_ok and ((upper_all_ok and lower_all_ok) or eval_l1 <= pre_l1 + 1e-6)
            else:
                # Standalone single order: must not exceed upper bound or breach lower bound if previously met
                ac_lower, _ = limits.effective_class_bounds[ac]
                if order.side == OrderSide.SELL and pre_cw[ac] >= ac_lower - 1e-6:
                    lower_ok = post_cw[ac] >= ac_lower - 1e-6
                elif order.side == OrderSide.SELL:
                    lower_ok = eval_l1 <= pre_l1 + 1e-6
                else:
                    lower_ok = True
                class_ok = upper_ok and lower_ok

            rules["ASSET_CLASS_BOUNDS_RULE"] = class_ok
            if not class_ok:
                reasons.append(f"Asset class {ac.value} bounds violated (upper/lower)")

            # 7. Liquidity floor
            if eval_liq >= limits.liquidity_floor - 1e-6:
                liq_ok = True
            elif pre_liq < limits.liquidity_floor - 1e-6 and eval_liq >= pre_liq - 1e-6:
                liq_ok = True
            else:
                liq_ok = False
            rules["LIQUIDITY_FLOOR_RULE"] = liq_ok
            if not liq_ok:
                reasons.append(f"Liquidity {eval_liq:.4f} below floor {limits.liquidity_floor:.4f}")

            # 8. Volatility ceiling
            if eval_vol <= limits.volatility_ceiling + 1e-6:
                vol_ok = True
            elif pre_vol > limits.volatility_ceiling + 1e-6 and eval_vol <= pre_vol + 1e-6:
                vol_ok = True
            else:
                vol_ok = False
            rules["VOLATILITY_CEILING_RULE"] = vol_ok
            if not vol_ok:
                reasons.append(
                    f"Portfolio volatility {eval_vol:.4f} exceeds ceiling {limits.volatility_ceiling:.4f}"
                )
        else:
            rules["POSITION_CAP_RULE"] = False
            rules["ASSET_CLASS_BOUNDS_RULE"] = False
            rules["LIQUIDITY_FLOOR_RULE"] = False
            rules["VOLATILITY_CEILING_RULE"] = False

        all_passed = all(rules.values())
        decision = ComplianceDecision.APPROVE if all_passed else ComplianceDecision.REJECT
        approval_id = f"APP_{order.day}_{order.client_id}_{order.order_id}"
        reason_str = "ALL_RULES_PASSED" if all_passed else "; ".join(reasons)
        token_hmac = (
            sign_approval_token(self.hmac_secret, approval_id, order, decision)
            if all_passed
            else None
        )

        for rname, passed in rules.items():
            if not passed:
                events.append(
                    ComplianceEvent(
                        day=order.day,
                        client_id=order.client_id,
                        order_id=order.order_id,
                        event_type="ORDER_REJECTED",
                        severity="BLOCKED",
                        rule_name=rname,
                        passed=False,
                        details={
                            "asset_id": order.asset_id,
                            "side": order.side.value,
                            "qty": order.qty,
                            "reason": reason_str,
                        },
                    )
                )

        token = ApprovalToken(
            approval_id=approval_id,
            order_id=order.order_id,
            idempotency_key=order.idempotency_key,
            client_id=order.client_id,
            decision=decision,
            reason=reason_str,
            token_hmac=token_hmac,
            rules_checked=rules,
            created_at=sim_timestamp(order.day, seq_num),
        )
        return token, events
