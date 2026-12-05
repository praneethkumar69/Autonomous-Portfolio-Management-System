"""Central configuration and deterministic timestamp helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
SIM_START_DT = datetime(2024, 1, 2, 9, 15, 0, tzinfo=IST)


def sim_timestamp(day: int, step_seq: int = 0) -> str:
    """Return a deterministic ISO-8601 timestamp for a simulated trading day and step."""
    dt = SIM_START_DT + timedelta(days=day, seconds=step_seq)
    return dt.isoformat()


@dataclass(frozen=True)
class SimConfig:
    """Configuration for simulation, risk, execution costs, and storage."""

    seed: int = 42
    num_clients: int = 50
    num_days: int = 504
    lookback_days: int = 60
    risk_free_rate: float = 0.06
    tx_cost_bps: float = 10.0
    slippage_bps: float = 5.0
    rebalance_interval_days: int = 21
    drift_threshold: float = 0.05
    limit_proximity_ratio: float = 0.92
    min_trade_paise: int = 10_000
    agent_timeout_sec: float = 5.0
    max_retries: int = 1
    max_workers: int = 4
    hmac_secret: bytes = b"yubi-pms-deterministic-compliance-key-v1"
    output_dir: Path = field(default_factory=lambda: Path("outputs"))

    @property
    def db_path(self) -> Path:
        return self.output_dir / "portfolio.db"

    @property
    def audit_log_path(self) -> Path:
        return self.output_dir / "audit_log.jsonl"

    @property
    def benchmarks_json_path(self) -> Path:
        return self.output_dir / "benchmarks.json"

    @property
    def benchmarks_md_path(self) -> Path:
        return self.output_dir / "benchmarks.md"

    @property
    def dashboard_html_path(self) -> Path:
        return self.output_dir / "dashboard.html"
