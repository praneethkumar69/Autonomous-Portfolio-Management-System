"""Reporting Agent: compiles client-level and system-wide summaries."""

from __future__ import annotations

from typing import Any

from src.agents.base import BaseAgent
from src.models import ClientProfile, RiskLimits
from src.storage.db import Database


class ReportingAgent(BaseAgent[dict[str, Any]]):
    """Aggregates portfolio snapshots, compliance stats, and trades for metrics/dashboard."""

    def __init__(self, db: Database, timeout_sec: float = 10.0) -> None:
        super().__init__(name="ReportingAgent", timeout_sec=timeout_sec)
        self.db = db

    def run(
        self,
        profiles: list[ClientProfile],
        limits_map: dict[str, RiskLimits],
    ) -> dict[str, Any]:
        nav_rows = self.db.fetch_all(
            "SELECT client_id, day, cash_paise, holdings_paise, total_nav_paise, drawdown "
            "FROM daily_nav ORDER BY day ASC, client_id ASC"
        )
        trades = self.db.fetch_all(
            "SELECT * FROM trades ORDER BY day ASC, client_id ASC, trade_id ASC"
        )
        approvals = self.db.fetch_all(
            "SELECT * FROM approvals ORDER BY approval_id ASC"
        )
        compliance_events = self.db.fetch_all(
            "SELECT * FROM compliance_events ORDER BY event_id ASC"
        )
        holdings = self.db.fetch_all(
            "SELECT * FROM holdings WHERE qty > 0 ORDER BY client_id ASC, asset_id ASC"
        )
        cash_rows = self.db.fetch_all("SELECT * FROM cash ORDER BY client_id ASC")
        audit_rows = self.db.fetch_all(
            "SELECT seq, event_type, client_id, day, payload_json, prev_hash, entry_hash "
            "FROM audit_log ORDER BY seq DESC LIMIT 200"
        )

        return {
            "num_clients": len(profiles),
            "nav_rows": nav_rows,
            "trades": trades,
            "approvals": approvals,
            "compliance_events": compliance_events,
            "holdings": holdings,
            "cash_rows": cash_rows,
            "recent_audit": list(reversed(audit_rows)),
        }
