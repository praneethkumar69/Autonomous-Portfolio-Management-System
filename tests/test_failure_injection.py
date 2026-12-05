"""Failure injection tests: agent crash, timeout, and malformed output must fail closed."""

import time
from pathlib import Path
from unittest.mock import patch

from src.agents.base import BaseAgent
from src.config import SimConfig
from src.orchestrator import Orchestrator


class _CrashingAgent(BaseAgent[str]):
    def __init__(self) -> None:
        super().__init__(name="CrashingAgent", timeout_sec=1.0)

    def run(self) -> str:
        raise RuntimeError("Simulated LLM/agent crash")


class _HangingAgent(BaseAgent[str]):
    def __init__(self) -> None:
        super().__init__(name="HangingAgent", timeout_sec=0.05, enforce_thread_timeout=True)

    def run(self) -> str:
        time.sleep(0.35)
        return "too_late"


class _NullOutputAgent(BaseAgent[str]):
    def __init__(self) -> None:
        super().__init__(name="NullOutputAgent", timeout_sec=1.0)

    def run(self):  # type: ignore[override]
        return None


def test_base_agent_fail_closed_on_crash_timeout_and_null():
    r1 = _CrashingAgent().execute()
    assert not r1.success and r1.output is None and "RuntimeError" in (r1.error or "")

    r2 = _HangingAgent().execute()
    assert not r2.success and r2.output is None and "timed out" in (r2.error or "")

    r3 = _NullOutputAgent().execute()
    assert not r3.success and r3.output is None


def test_orchestrator_executes_zero_trades_when_optimizer_or_compliance_fails(tmp_path: Path):
    cfg = SimConfig(seed=42, num_clients=5, num_days=5, output_dir=tmp_path / "opt_crash")
    orch = Orchestrator(cfg)
    with patch.object(orch.opt_agent, "run", side_effect=RuntimeError("Optimizer OOM")):
        summary = orch.run()
    orch.db.close()
    assert summary.trades_executed == 0
    assert summary.agent_failures > 0
    assert summary.conservation_failures == 0

    cfg2 = SimConfig(seed=42, num_clients=5, num_days=5, output_dir=tmp_path / "comp_malformed")
    orch2 = Orchestrator(cfg2)
    with patch.object(orch2.compliance_agent, "run", return_value=None):
        summary2 = orch2.run()
    orch2.db.close()
    assert summary2.trades_executed == 0
    assert summary2.agent_failures > 0
    assert summary2.conservation_failures == 0
