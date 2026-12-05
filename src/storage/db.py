"""SQLite persistence layer with client isolation and atomic transactions."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from src.models import (
    ApprovalToken,
    ClientProfile,
    ComplianceDecision,
    ComplianceEvent,
    Order,
    OrderSide,
    OrderStatus,
    PortfolioState,
    RiskLimits,
    Trade,
)
from src.storage.audit import append_audit_in_tx, canonical_json, export_audit_jsonl

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS clients (
    client_id TEXT PRIMARY KEY,
    profile_json TEXT NOT NULL,
    limits_json TEXT NOT NULL,
    created_day INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS cash (
    client_id TEXT PRIMARY KEY REFERENCES clients(client_id),
    balance_paise INTEGER NOT NULL CHECK(balance_paise >= 0)
);

CREATE TABLE IF NOT EXISTS holdings (
    client_id TEXT NOT NULL REFERENCES clients(client_id),
    asset_id TEXT NOT NULL,
    qty INTEGER NOT NULL CHECK(qty >= 0),
    avg_cost_paise INTEGER NOT NULL CHECK(avg_cost_paise >= 0),
    PRIMARY KEY (client_id, asset_id)
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE NOT NULL,
    client_id TEXT NOT NULL REFERENCES clients(client_id),
    day INTEGER NOT NULL,
    asset_id TEXT NOT NULL,
    side TEXT NOT NULL CHECK(side IN ('BUY', 'SELL')),
    qty INTEGER NOT NULL CHECK(qty > 0),
    limit_price_paise INTEGER NOT NULL CHECK(limit_price_paise > 0),
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approvals (
    approval_id TEXT PRIMARY KEY,
    order_id TEXT UNIQUE NOT NULL REFERENCES orders(order_id),
    idempotency_key TEXT UNIQUE NOT NULL,
    client_id TEXT NOT NULL REFERENCES clients(client_id),
    decision TEXT NOT NULL CHECK(decision IN ('APPROVE', 'REJECT')),
    reason TEXT NOT NULL,
    token_hmac TEXT,
    rules_checked_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trades (
    trade_id TEXT PRIMARY KEY,
    order_id TEXT UNIQUE NOT NULL REFERENCES orders(order_id),
    approval_id TEXT UNIQUE NOT NULL REFERENCES approvals(approval_id),
    idempotency_key TEXT UNIQUE NOT NULL,
    client_id TEXT NOT NULL REFERENCES clients(client_id),
    day INTEGER NOT NULL,
    asset_id TEXT NOT NULL,
    side TEXT NOT NULL CHECK(side IN ('BUY', 'SELL')),
    qty INTEGER NOT NULL CHECK(qty > 0),
    exec_price_paise INTEGER NOT NULL CHECK(exec_price_paise > 0),
    gross_paise INTEGER NOT NULL CHECK(gross_paise > 0),
    fee_paise INTEGER NOT NULL CHECK(fee_paise >= 0),
    slippage_paise INTEGER NOT NULL CHECK(slippage_paise >= 0),
    net_cash_delta_paise INTEGER NOT NULL,
    executed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS compliance_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    day INTEGER NOT NULL,
    client_id TEXT NOT NULL,
    order_id TEXT,
    event_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    rule_name TEXT NOT NULL,
    passed INTEGER NOT NULL CHECK(passed IN (0, 1)),
    details_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_nav (
    client_id TEXT NOT NULL REFERENCES clients(client_id),
    day INTEGER NOT NULL,
    cash_paise INTEGER NOT NULL CHECK(cash_paise >= 0),
    holdings_paise INTEGER NOT NULL CHECK(holdings_paise >= 0),
    total_nav_paise INTEGER NOT NULL CHECK(total_nav_paise >= 0),
    drawdown REAL NOT NULL,
    PRIMARY KEY (client_id, day)
);

CREATE TABLE IF NOT EXISTS audit_log (
    seq INTEGER PRIMARY KEY,
    event_type TEXT NOT NULL,
    client_id TEXT NOT NULL,
    day INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_trades_client_day ON trades(client_id, day);
CREATE INDEX IF NOT EXISTS idx_compliance_client_day ON compliance_events(client_id, day);
CREATE INDEX IF NOT EXISTS idx_daily_nav_day ON daily_nav(day);
"""


class Database:
    """Thread-safe SQLite ledger enforcing atomicity, client isolation, and idempotency."""

    def __init__(self, db_path: Path, audit_jsonl_path: Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.audit_jsonl_path = Path(audit_jsonl_path) if audit_jsonl_path else None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute("PRAGMA synchronous=NORMAL;")
            self.conn.execute("PRAGMA foreign_keys=ON;")
            self.conn.execute("PRAGMA busy_timeout=30000;")
            self.conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        with self._lock:
            if self.audit_jsonl_path is not None:
                export_audit_jsonl(self.conn, self.audit_jsonl_path)
            self.conn.close()

    def flush_audit_jsonl(self) -> int:
        if self.audit_jsonl_path is None:
            return 0
        with self._lock:
            return export_audit_jsonl(self.conn, self.audit_jsonl_path)

    def _begin_immediate(self) -> None:
        self.conn.execute("BEGIN IMMEDIATE")

    def onboard_client(
        self, profile: ClientProfile, limits: RiskLimits, created_day: int = 0
    ) -> None:
        """Create client record, initial cash balance, and onboarding audit event atomically."""
        profile_payload = {
            "client_id": profile.client_id,
            "archetype": profile.archetype,
            "goal": profile.goal.value,
            "horizon_years": profile.horizon_years,
            "risk_tolerance": profile.risk_tolerance,
            "liquidity_need": profile.liquidity_need,
            "esg_only": profile.esg_only,
            "excluded_sectors": sorted(s.value for s in profile.excluded_sectors),
            "excluded_assets": sorted(profile.excluded_assets),
            "max_position": profile.max_position,
            "asset_class_bounds": {
                k.value: [v[0], v[1]] for k, v in profile.asset_class_bounds.items()
            },
            "initial_capital_paise": profile.initial_capital_paise,
            "is_deliberately_infeasible": profile.is_deliberately_infeasible,
        }
        limits_payload = {
            "client_id": limits.client_id,
            "max_equity_pct": limits.max_equity_pct,
            "max_single_position": limits.max_single_position,
            "volatility_ceiling": limits.volatility_ceiling,
            "drawdown_cap": limits.drawdown_cap,
            "risk_aversion_lambda": limits.risk_aversion_lambda,
            "liquidity_floor": limits.liquidity_floor,
            "effective_class_bounds": {
                k.value: [v[0], v[1]] for k, v in limits.effective_class_bounds.items()
            },
        }
        with self._lock:
            self._begin_immediate()
            try:
                self.conn.execute(
                    """
                    INSERT INTO clients (client_id, profile_json, limits_json, created_day)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        profile.client_id,
                        canonical_json(profile_payload),
                        canonical_json(limits_payload),
                        created_day,
                    ),
                )
                self.conn.execute(
                    "INSERT INTO cash (client_id, balance_paise) VALUES (?, ?)",
                    (profile.client_id, profile.initial_capital_paise),
                )
                append_audit_in_tx(
                    self.conn,
                    day=created_day,
                    client_id=profile.client_id,
                    event_type="CLIENT_ONBOARDED",
                    payload={
                        "initial_capital_paise": profile.initial_capital_paise,
                        "archetype": profile.archetype,
                        "goal": profile.goal.value,
                    },
                )
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise

    def get_portfolio_state(
        self, client_id: str, day: int, peak_nav_paise: int | None = None
    ) -> PortfolioState:
        """Read cash and holdings strictly scoped to client_id."""
        with self._lock:
            cash_row = self.conn.execute(
                "SELECT balance_paise FROM cash WHERE client_id = ?", (client_id,)
            ).fetchone()
            if cash_row is None:
                raise KeyError(f"Unknown client_id: {client_id}")
            holding_rows = self.conn.execute(
                "SELECT asset_id, qty FROM holdings WHERE client_id = ? AND qty > 0",
                (client_id,),
            ).fetchall()
            holdings = {str(r["asset_id"]): int(r["qty"]) for r in holding_rows}
            if peak_nav_paise is None:
                peak_row = self.conn.execute(
                    "SELECT MAX(total_nav_paise) FROM daily_nav WHERE client_id = ?",
                    (client_id,),
                ).fetchone()
                peak_nav_paise = (
                    int(peak_row[0])
                    if peak_row and peak_row[0] is not None
                    else int(cash_row["balance_paise"])
                )
            return PortfolioState(
                client_id=client_id,
                day=day,
                cash_paise=int(cash_row["balance_paise"]),
                holdings=holdings,
                peak_nav_paise=peak_nav_paise,
            )

    def record_order_and_approval(
        self, order: Order, approval: ApprovalToken
    ) -> None:
        """Persist order and compliance approval/rejection atomically."""
        status = (
            OrderStatus.APPROVED.value
            if approval.decision == ComplianceDecision.APPROVE
            else OrderStatus.REJECTED.value
        )
        with self._lock:
            self._begin_immediate()
            try:
                existing = self.conn.execute(
                    "SELECT order_id FROM orders WHERE idempotency_key = ?",
                    (order.idempotency_key,),
                ).fetchone()
                if existing is None:
                    self.conn.execute(
                        """
                        INSERT INTO orders (
                            order_id, idempotency_key, client_id, day, asset_id,
                            side, qty, limit_price_paise, status, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            order.order_id,
                            order.idempotency_key,
                            order.client_id,
                            order.day,
                            order.asset_id,
                            order.side.value,
                            order.qty,
                            order.limit_price_paise,
                            status,
                            order.created_at,
                        ),
                    )
                    self.conn.execute(
                        """
                        INSERT INTO approvals (
                            approval_id, order_id, idempotency_key, client_id,
                            decision, reason, token_hmac, rules_checked_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            approval.approval_id,
                            approval.order_id,
                            approval.idempotency_key,
                            approval.client_id,
                            approval.decision.value,
                            approval.reason,
                            approval.token_hmac,
                            canonical_json(approval.rules_checked),
                            approval.created_at,
                        ),
                    )
                    append_audit_in_tx(
                        self.conn,
                        day=order.day,
                        client_id=order.client_id,
                        event_type=f"COMPLIANCE_{approval.decision.value}",
                        payload={
                            "order_id": order.order_id,
                            "approval_id": approval.approval_id,
                            "idempotency_key": order.idempotency_key,
                            "asset_id": order.asset_id,
                            "side": order.side.value,
                            "qty": order.qty,
                            "reason": approval.reason,
                        },
                    )
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise

    def record_compliance_event(self, event: ComplianceEvent) -> None:
        with self._lock:
            self._begin_immediate()
            try:
                self.conn.execute(
                    """
                    INSERT INTO compliance_events (
                        day, client_id, order_id, event_type, severity,
                        rule_name, passed, details_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.day,
                        event.client_id,
                        event.order_id,
                        event.event_type,
                        event.severity,
                        event.rule_name,
                        1 if event.passed else 0,
                        canonical_json(event.details),
                    ),
                )
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise

    def append_audit(
        self, day: int, client_id: str, event_type: str, payload: dict[str, Any]
    ) -> tuple[int, str]:
        with self._lock:
            self._begin_immediate()
            try:
                res = append_audit_in_tx(self.conn, day, client_id, event_type, payload)
                self.conn.execute("COMMIT")
                return res
            except Exception:
                self.conn.execute("ROLLBACK")
                raise

    def execute_trade_atomic(
        self,
        order: Order,
        approval: ApprovalToken,
        trade: Trade,
    ) -> tuple[Trade, bool]:
        """Execute an approved trade atomically with idempotency and balance checks.

        Returns (trade, was_duplicate).
        """
        with self._lock:
            self._begin_immediate()
            try:
                dup = self.conn.execute(
                    "SELECT * FROM trades WHERE idempotency_key = ?",
                    (order.idempotency_key,),
                ).fetchone()
                if dup is not None:
                    self.conn.execute("ROLLBACK")
                    existing_trade = Trade(
                        trade_id=str(dup["trade_id"]),
                        order_id=str(dup["order_id"]),
                        approval_id=str(dup["approval_id"]),
                        idempotency_key=str(dup["idempotency_key"]),
                        client_id=str(dup["client_id"]),
                        day=int(dup["day"]),
                        asset_id=str(dup["asset_id"]),
                        side=OrderSide(str(dup["side"])),
                        qty=int(dup["qty"]),
                        exec_price_paise=int(dup["exec_price_paise"]),
                        gross_paise=int(dup["gross_paise"]),
                        fee_paise=int(dup["fee_paise"]),
                        slippage_paise=int(dup["slippage_paise"]),
                        net_cash_delta_paise=int(dup["net_cash_delta_paise"]),
                        executed_at=str(dup["executed_at"]),
                    )
                    return existing_trade, True

                app_row = self.conn.execute(
                    """
                    SELECT approval_id, decision, token_hmac, client_id, order_id, idempotency_key
                    FROM approvals
                    WHERE approval_id = ? AND order_id = ? AND idempotency_key = ?
                    """,
                    (approval.approval_id, order.order_id, order.idempotency_key),
                ).fetchone()
                if (
                    app_row is None
                    or app_row["decision"] != ComplianceDecision.APPROVE.value
                    or app_row["client_id"] != order.client_id
                    or not app_row["token_hmac"]
                ):
                    raise PermissionError(
                        f"Missing or invalid compliance approval for order {order.order_id}"
                    )

                cash_row = self.conn.execute(
                    "SELECT balance_paise FROM cash WHERE client_id = ?",
                    (order.client_id,),
                ).fetchone()
                if cash_row is None:
                    raise KeyError(f"Unknown client cash ledger: {order.client_id}")
                current_cash = int(cash_row["balance_paise"])

                hold_row = self.conn.execute(
                    "SELECT qty, avg_cost_paise FROM holdings WHERE client_id = ? AND asset_id = ?",
                    (order.client_id, order.asset_id),
                ).fetchone()
                current_qty = int(hold_row["qty"]) if hold_row is not None else 0
                current_avg_cost = (
                    int(hold_row["avg_cost_paise"]) if hold_row is not None else 0
                )

                new_cash = current_cash + trade.net_cash_delta_paise
                if new_cash < 0:
                    raise ValueError(
                        f"Insufficient cash for {order.client_id}: have={current_cash}, delta={trade.net_cash_delta_paise}"
                    )

                if order.side == OrderSide.BUY:
                    new_qty = current_qty + trade.qty
                    total_cost = current_qty * current_avg_cost + trade.gross_paise + trade.fee_paise
                    new_avg_cost = total_cost // new_qty if new_qty > 0 else 0
                else:
                    if current_qty < trade.qty:
                        raise ValueError(
                            f"Short sale blocked for {order.client_id} {order.asset_id}: have={current_qty}, sell={trade.qty}"
                        )
                    new_qty = current_qty - trade.qty
                    new_avg_cost = current_avg_cost if new_qty > 0 else 0

                self.conn.execute(
                    "UPDATE cash SET balance_paise = ? WHERE client_id = ?",
                    (new_cash, order.client_id),
                )
                self.conn.execute(
                    """
                    INSERT INTO holdings (client_id, asset_id, qty, avg_cost_paise)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(client_id, asset_id) DO UPDATE SET
                        qty = excluded.qty,
                        avg_cost_paise = excluded.avg_cost_paise
                    """,
                    (order.client_id, order.asset_id, new_qty, new_avg_cost),
                )
                self.conn.execute(
                    """
                    INSERT INTO trades (
                        trade_id, order_id, approval_id, idempotency_key, client_id,
                        day, asset_id, side, qty, exec_price_paise, gross_paise,
                        fee_paise, slippage_paise, net_cash_delta_paise, executed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trade.trade_id,
                        trade.order_id,
                        trade.approval_id,
                        trade.idempotency_key,
                        trade.client_id,
                        trade.day,
                        trade.asset_id,
                        trade.side.value,
                        trade.qty,
                        trade.exec_price_paise,
                        trade.gross_paise,
                        trade.fee_paise,
                        trade.slippage_paise,
                        trade.net_cash_delta_paise,
                        trade.executed_at,
                    ),
                )
                self.conn.execute(
                    "UPDATE orders SET status = ? WHERE order_id = ?",
                    (OrderStatus.EXECUTED.value, order.order_id),
                )
                append_audit_in_tx(
                    self.conn,
                    day=trade.day,
                    client_id=trade.client_id,
                    event_type="TRADE_EXECUTED",
                    payload={
                        "trade_id": trade.trade_id,
                        "order_id": trade.order_id,
                        "approval_id": trade.approval_id,
                        "idempotency_key": trade.idempotency_key,
                        "asset_id": trade.asset_id,
                        "side": trade.side.value,
                        "qty": trade.qty,
                        "exec_price_paise": trade.exec_price_paise,
                        "fee_paise": trade.fee_paise,
                        "slippage_paise": trade.slippage_paise,
                        "net_cash_delta_paise": trade.net_cash_delta_paise,
                        "cash_after_paise": new_cash,
                        "qty_after": new_qty,
                    },
                )
                self.conn.execute("COMMIT")
                return trade, False
            except Exception:
                self.conn.execute("ROLLBACK")
                raise

    def record_daily_nav(
        self,
        client_id: str,
        day: int,
        cash_paise: int,
        holdings_paise: int,
        total_nav_paise: int,
        drawdown: float,
    ) -> None:
        with self._lock:
            self._begin_immediate()
            try:
                self.conn.execute(
                    """
                    INSERT INTO daily_nav (
                        client_id, day, cash_paise, holdings_paise, total_nav_paise, drawdown
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(client_id, day) DO UPDATE SET
                        cash_paise = excluded.cash_paise,
                        holdings_paise = excluded.holdings_paise,
                        total_nav_paise = excluded.total_nav_paise,
                        drawdown = excluded.drawdown
                    """,
                    (client_id, day, cash_paise, holdings_paise, total_nav_paise, drawdown),
                )
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise

    def fetch_all(self, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]
