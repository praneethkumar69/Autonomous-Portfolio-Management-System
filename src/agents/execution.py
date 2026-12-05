"""Execution Agent: verifies compliance approval tokens and executes trades atomically."""

from __future__ import annotations

from src.agents.base import BaseAgent
from src.agents.compliance import verify_approval_token
from src.config import sim_timestamp
from src.models import (
    ApprovalToken,
    MarketSnapshot,
    Order,
    OrderSide,
    Trade,
)
from src.money import apply_slippage, bps_fee
from src.storage.db import Database


class ExecutionAgent(BaseAgent[tuple[Trade, bool]]):
    """Idempotent, atomic trade executor requiring a cryptographically valid compliance approval."""

    def __init__(
        self,
        db: Database,
        hmac_secret: bytes,
        tx_cost_bps: float = 10.0,
        slippage_bps: float = 5.0,
        timeout_sec: float = 5.0,
    ) -> None:
        super().__init__(name="ExecutionAgent", timeout_sec=timeout_sec)
        self.db = db
        self.hmac_secret = hmac_secret
        self.tx_cost_bps = tx_cost_bps
        self.slippage_bps = slippage_bps

    def run(
        self,
        order: Order,
        approval: ApprovalToken,
        snapshot: MarketSnapshot,
        seq_num: int = 0,
    ) -> tuple[Trade, bool]:
        # Invariant I1: reject any unapproved or forged approval token
        if not verify_approval_token(self.hmac_secret, order, approval):
            raise PermissionError(
                f"Execution blocked (I1): invalid or missing compliance approval for order {order.order_id}"
            )

        if (
            order.asset_id in snapshot.missing_assets
            or order.asset_id in snapshot.stale_assets
            or order.asset_id not in snapshot.prices_paise
        ):
            raise ValueError(
                f"Execution blocked: missing or stale price for {order.asset_id} on day {snapshot.day}"
            )

        mark_price = snapshot.prices_paise[order.asset_id]
        is_buy = order.side == OrderSide.BUY
        exec_price = apply_slippage(mark_price, self.slippage_bps, is_buy=is_buy)
        gross_paise = order.qty * exec_price
        fee_paise = bps_fee(gross_paise, self.tx_cost_bps)
        slippage_paise = abs(exec_price - mark_price) * order.qty
        net_cash_delta = -(gross_paise + fee_paise) if is_buy else (gross_paise - fee_paise)

        trade = Trade(
            trade_id=f"TRD_{order.day}_{order.client_id}_{order.order_id}",
            order_id=order.order_id,
            approval_id=approval.approval_id,
            idempotency_key=order.idempotency_key,
            client_id=order.client_id,
            day=order.day,
            asset_id=order.asset_id,
            side=order.side,
            qty=order.qty,
            exec_price_paise=exec_price,
            gross_paise=gross_paise,
            fee_paise=fee_paise,
            slippage_paise=slippage_paise,
            net_cash_delta_paise=net_cash_delta,
            executed_at=sim_timestamp(order.day, seq_num),
        )
        return self.db.execute_trade_atomic(order, approval, trade)
