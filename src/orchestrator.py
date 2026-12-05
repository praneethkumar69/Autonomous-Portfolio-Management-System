"""Central Orchestrator: advances simulated days and coordinates independent client pipelines."""

from __future__ import annotations

import concurrent.futures
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from src.agents.client_profiling import ClientProfilingAgent
from src.agents.compliance import ComplianceAgent
from src.agents.execution import ExecutionAgent
from src.agents.market_analysis import MarketAnalysisAgent
from src.agents.monitoring import MonitoringAgent
from src.agents.optimization import OptimizationAgent
from src.agents.reporting import ReportingAgent
from src.agents.risk import RiskAgent
from src.config import SimConfig, sim_timestamp
from src.market.simulator import MarketSimulator
from src.models import (
    AgentResult,
    ClientProfile,
    ComplianceDecision,
    ComplianceEvent,
    MarketAnalysisOutput,
    MarketSnapshot,
    MonitorAction,
    MonitorReport,
    OptimizationResult,
    Order,
    OrderSide,
    PortfolioState,
    RiskLimits,
)
from src.money import apply_slippage, bps_fee, compute_portfolio_value
from src.storage.db import Database


@dataclass
class SimulationSummary:
    config: SimConfig
    profiles: list[ClientProfile]
    limits_map: dict[str, RiskLimits]
    agent_latencies_ns: dict[str, list[int]] = field(default_factory=dict)
    total_decisions: int = 0
    orders_generated: int = 0
    orders_approved: int = 0
    orders_rejected: int = 0
    trades_executed: int = 0
    trades_failed: int = 0
    agent_failures: int = 0
    conservation_checks: int = 0
    conservation_failures: int = 0
    runtime_sec: float = 0.0
    regime_history: list[str] = field(default_factory=list)
    shock_events: list[dict[str, Any]] = field(default_factory=list)
    report_data: dict[str, Any] = field(default_factory=dict)


class Orchestrator:
    """Coordinates market simulation, multi-agent execution, retries, and fail-closed safety."""

    def __init__(
        self,
        config: SimConfig,
        simulator: MarketSimulator | None = None,
        stress_mode: bool = False,
    ) -> None:
        self.config = config
        self.simulator = simulator or MarketSimulator(
            seed=config.seed,
            lookback_days=config.lookback_days,
            num_days=config.num_days,
            stress_mode=stress_mode,
        )
        self.db = Database(config.db_path, config.audit_log_path)

        self.profiling_agent = ClientProfilingAgent(timeout_sec=config.agent_timeout_sec)
        self.risk_agent = RiskAgent(timeout_sec=config.agent_timeout_sec)
        self.market_agent = MarketAnalysisAgent(
            self.simulator.assets, timeout_sec=config.agent_timeout_sec
        )
        self.opt_agent = OptimizationAgent(
            self.simulator.assets, timeout_sec=config.agent_timeout_sec
        )
        self.compliance_agent = ComplianceAgent(
            self.simulator.assets,
            hmac_secret=config.hmac_secret,
            tx_cost_bps=config.tx_cost_bps,
            slippage_bps=config.slippage_bps,
            timeout_sec=config.agent_timeout_sec,
        )
        self.execution_agent = ExecutionAgent(
            self.db,
            hmac_secret=config.hmac_secret,
            tx_cost_bps=config.tx_cost_bps,
            slippage_bps=config.slippage_bps,
            timeout_sec=config.agent_timeout_sec,
        )
        self.monitoring_agent = MonitoringAgent(
            self.simulator.assets,
            drift_threshold=config.drift_threshold,
            limit_proximity_ratio=config.limit_proximity_ratio,
            timeout_sec=config.agent_timeout_sec,
        )
        self.reporting_agent = ReportingAgent(self.db, timeout_sec=max(10.0, config.agent_timeout_sec))

        self.latencies_ns: dict[str, list[int]] = {}
        self.agent_failures = 0
        self._metrics_lock = threading.Lock()

    def _record_latency(self, result: AgentResult[Any]) -> None:
        with self._metrics_lock:
            self.latencies_ns.setdefault(result.agent_name, []).append(result.latency_ns)
            if not result.success:
                self.agent_failures += 1

    def _run_with_retry(self, agent: Any, *args: Any, **kwargs: Any) -> AgentResult[Any]:
        last_res: AgentResult[Any] | None = None
        for _ in range(self.config.max_retries + 1):
            res = agent.execute(*args, **kwargs)
            self._record_latency(res)
            if res.success:
                return res
            last_res = res
        assert last_res is not None
        return last_res

    def _generate_orders(
        self,
        profile: ClientProfile,
        state: PortfolioState,
        opt_res: OptimizationResult,
        snapshot: MarketSnapshot,
        valuation_prices: dict[str, int],
    ) -> tuple[list[Order], PortfolioState]:
        """Generate SELL orders first, then cash-bounded BUY orders, plus projected post-batch state."""
        day = snapshot.day
        bad_ticks = snapshot.missing_assets | snapshot.stale_assets
        sells: list[Order] = []
        buys_raw: list[tuple[str, int, int]] = []

        seq = 1
        proj_cash = state.cash_paise
        proj_holdings = dict(state.holdings)

        for aid in sorted(self.simulator.asset_ids):
            if aid in bad_ticks or aid not in snapshot.prices_paise:
                continue
            cur_qty = state.holdings.get(aid, 0)
            tgt_qty = opt_res.target_quantities.get(aid, cur_qty)
            price = snapshot.prices_paise[aid]
            delta = tgt_qty - cur_qty
            if delta < 0:
                sell_qty = min(cur_qty, -delta)
                notional = sell_qty * price
                if sell_qty > 0 and (notional >= self.config.min_trade_paise or tgt_qty == 0):
                    order = Order(
                        order_id=f"ORD_{day}_{profile.client_id}_{seq:03d}",
                        idempotency_key=f"{day}:{profile.client_id}:{aid}:SELL:{seq}",
                        client_id=profile.client_id,
                        day=day,
                        asset_id=aid,
                        side=OrderSide.SELL,
                        qty=sell_qty,
                        limit_price_paise=price,
                        created_at=sim_timestamp(day, seq),
                    )
                    sells.append(order)
                    exec_p = apply_slippage(price, self.config.slippage_bps, is_buy=False)
                    gross = sell_qty * exec_p
                    fee = bps_fee(gross, self.config.tx_cost_bps)
                    proj_cash += gross - fee
                    proj_holdings[aid] = cur_qty - sell_qty
                    seq += 1
            elif delta > 0:
                notional = delta * price
                if notional >= self.config.min_trade_paise:
                    buys_raw.append((aid, delta, price))

        # Scale/trim BUY quantities strictly within projected cash (after sell proceeds & fees/slippage)
        buys: list[Order] = []
        for aid, want_qty, price in buys_raw:
            exec_p = apply_slippage(price, self.config.slippage_bps, is_buy=True)
            # Binary/exact max affordable shares accounting for tx fee
            unit_cost_with_fee = exec_p + max(1, int(exec_p * self.config.tx_cost_bps / 10_000.0) + 1)
            max_afford = proj_cash // max(1, unit_cost_with_fee)
            buy_qty = min(want_qty, max_afford)
            while buy_qty > 0:
                gross = buy_qty * exec_p
                fee = bps_fee(gross, self.config.tx_cost_bps)
                if gross + fee <= proj_cash:
                    break
                buy_qty -= 1
            if buy_qty > 0 and buy_qty * price >= self.config.min_trade_paise:
                gross = buy_qty * exec_p
                fee = bps_fee(gross, self.config.tx_cost_bps)
                proj_cash -= gross + fee
                proj_holdings[aid] = proj_holdings.get(aid, 0) + buy_qty
                order = Order(
                    order_id=f"ORD_{day}_{profile.client_id}_{seq:03d}",
                    idempotency_key=f"{day}:{profile.client_id}:{aid}:BUY:{seq}",
                    client_id=profile.client_id,
                    day=day,
                    asset_id=aid,
                    side=OrderSide.BUY,
                    qty=buy_qty,
                    limit_price_paise=price,
                    created_at=sim_timestamp(day, seq),
                )
                buys.append(order)
                seq += 1

        orders = sells + buys
        batch_post_state = PortfolioState(
            client_id=profile.client_id,
            day=day,
            cash_paise=proj_cash,
            holdings=proj_holdings,
            peak_nav_paise=state.peak_nav_paise,
        )
        return orders, batch_post_state

    def run(self, profiles_override: list[ClientProfile] | None = None) -> SimulationSummary:
        """Execute full multi-day, multi-client portfolio simulation."""
        t0 = time.perf_counter()

        # Reset DB file if already exists for a fresh deterministic run
        self.db.close()
        if self.config.db_path.exists():
            self.config.db_path.unlink()
        if self.config.audit_log_path.exists():
            self.config.audit_log_path.unlink()
        self.db = Database(self.config.db_path, self.config.audit_log_path)
        self.execution_agent.db = self.db
        self.reporting_agent.db = self.db

        if profiles_override is not None:
            profiles = profiles_override
        else:
            prof_res = self._run_with_retry(
                self.profiling_agent, self.config.num_clients, self.config.seed
            )
            if not prof_res.success or not prof_res.output:
                raise RuntimeError(f"Client profiling failed: {prof_res.error}")
            profiles = prof_res.output

        limits_map: dict[str, RiskLimits] = {}
        for profile in profiles:
            r_res = self._run_with_retry(self.risk_agent, profile)
            if not r_res.success or r_res.output is None:
                raise RuntimeError(f"Risk assessment failed for {profile.client_id}: {r_res.error}")
            limits_map[profile.client_id] = r_res.output
            self.db.onboard_client(profile, r_res.output, created_day=0)

        summary = SimulationSummary(
            config=self.config,
            profiles=profiles,
            limits_map=limits_map,
        )

        last_targets: dict[str, dict[str, float]] = {}
        next_triggers: dict[str, MonitorAction] = {p.client_id: MonitorAction.REBALANCE for p in profiles}
        infeasible_clients: set[str] = set()
        peak_navs: dict[str, int] = {p.client_id: p.initial_capital_paise for p in profiles}

        for day in range(self.config.num_days):
            snapshot = self.simulator.get_snapshot(day)
            valuation_prices = self.simulator.get_valuation_prices(day)
            price_history = self.simulator.get_price_history(day, window=self.config.lookback_days)
            summary.regime_history.append(snapshot.regime.value)
            if snapshot.shock_events:
                summary.shock_events.extend(snapshot.shock_events)

            ma_res = self._run_with_retry(self.market_agent, snapshot, price_history)
            if not ma_res.success or ma_res.output is None:
                # Fail closed on market analysis error: skip trading for all clients today
                self.db.append_audit(
                    day, "SYSTEM", "MARKET_ANALYSIS_FAILED", {"error": ma_res.error}
                )
                for profile in profiles:
                    state = self.db.get_portfolio_state(
                        profile.client_id, day, peak_nav_paise=peak_navs[profile.client_id]
                    )
                    nav = compute_portfolio_value(state.cash_paise, state.holdings, valuation_prices)
                    peak_navs[profile.client_id] = max(peak_navs[profile.client_id], nav)
                    dd = (peak_navs[profile.client_id] - nav) / peak_navs[profile.client_id]
                    self.db.record_daily_nav(
                        profile.client_id, day, state.cash_paise, nav - state.cash_paise, nav, dd
                    )
                continue

            analysis: MarketAnalysisOutput = ma_res.output

            # Determine which clients need optimization/rebalance today
            scheduled = (day == 0) or (day % self.config.rebalance_interval_days == 0)

            def _plan_client(profile: ClientProfile) -> tuple[str, PortfolioState, OptimizationResult | None]:
                cid = profile.client_id
                limits = limits_map[cid]
                state = self.db.get_portfolio_state(cid, day, peak_nav_paise=peak_navs[cid])
                trigger = next_triggers.get(cid, MonitorAction.NONE)
                should_trade = (
                    (cid not in infeasible_clients)
                    and (scheduled or trigger in (MonitorAction.REBALANCE, MonitorAction.DE_RISK))
                )
                if not should_trade:
                    return cid, state, None
                de_risk = trigger == MonitorAction.DE_RISK
                opt_res = self._run_with_retry(
                    self.opt_agent,
                    profile,
                    limits,
                    analysis,
                    snapshot,
                    state,
                    valuation_prices,
                    de_risk,
                )
                if not opt_res.success or opt_res.output is None:
                    return cid, state, None
                return cid, state, opt_res.output

            # Parallel client planning when max_workers > 1; deterministic sorted commit below
            if self.config.max_workers > 1 and scheduled:
                with concurrent.futures.ThreadPoolExecutor(max_workers=self.config.max_workers) as pool:
                    planned = list(pool.map(_plan_client, profiles))
            else:
                planned = [_plan_client(p) for p in profiles]

            profile_map = {p.client_id: p for p in profiles}
            for cid, state, opt_out in planned:
                profile = profile_map[cid]
                limits = limits_map[cid]
                summary.total_decisions += 1

                if opt_out is not None:
                    if not opt_out.feasible:
                        if day == 0:
                            infeasible_clients.add(cid)
                        self.db.append_audit(
                            day,
                            cid,
                            "OPTIMIZER_INFEASIBLE_FALLBACK",
                            {"action": opt_out.fallback_action or "HOLD"},
                        )
                    else:
                        last_targets[cid] = opt_out.target_weights

                    orders, batch_post_state = self._generate_orders(
                        profile, state, opt_out, snapshot, valuation_prices
                    )
                    summary.orders_generated += len(orders)

                    for idx, order in enumerate(orders, start=1):
                        live_state = self.db.get_portfolio_state(
                            cid, day, peak_nav_paise=peak_navs[cid]
                        )
                        comp_res = self._run_with_retry(
                            self.compliance_agent,
                            order,
                            live_state,
                            profile,
                            limits,
                            snapshot,
                            analysis,
                            valuation_prices,
                            batch_post_state,
                            idx,
                        )
                        if not comp_res.success or comp_res.output is None:
                            # Fail closed on compliance error
                            summary.orders_rejected += 1
                            self.db.record_compliance_event(
                                ComplianceEvent(
                                    day=day,
                                    client_id=cid,
                                    order_id=order.order_id,
                                    event_type="COMPLIANCE_ERROR",
                                    severity="BLOCKED",
                                    rule_name="FAIL_CLOSED",
                                    passed=False,
                                    details={"error": comp_res.error or "unknown"},
                                )
                            )
                            continue

                        approval, comp_events = comp_res.output
                        self.db.record_order_and_approval(order, approval)
                        for ev in comp_events:
                            self.db.record_compliance_event(ev)

                        if approval.decision == ComplianceDecision.APPROVE:
                            summary.orders_approved += 1
                            exec_res = self._run_with_retry(
                                self.execution_agent, order, approval, snapshot, idx
                            )
                            if exec_res.success and exec_res.output is not None:
                                _, was_dup = exec_res.output
                                if not was_dup:
                                    summary.trades_executed += 1
                            else:
                                summary.trades_failed += 1
                                self.db.append_audit(
                                    day,
                                    cid,
                                    "EXECUTION_FAILED",
                                    {"order_id": order.order_id, "error": exec_res.error},
                                )
                        else:
                            summary.orders_rejected += 1

                # End-of-day Monitoring + I7 Conservation Reconciliation
                eod_state = self.db.get_portfolio_state(
                    cid, day, peak_nav_paise=peak_navs[cid]
                )
                mon_res = self._run_with_retry(
                    self.monitoring_agent,
                    eod_state,
                    limits,
                    analysis,
                    valuation_prices,
                    last_targets.get(cid),
                )
                expected_nav = compute_portfolio_value(
                    eod_state.cash_paise, eod_state.holdings, valuation_prices
                )
                summary.conservation_checks += 1
                if mon_res.success and mon_res.output is not None:
                    mon: MonitorReport = mon_res.output
                    if mon.nav_paise != expected_nav or eod_state.cash_paise < 0:
                        summary.conservation_failures += 1
                    peak_navs[cid] = max(peak_navs[cid], mon.nav_paise)
                    self.db.record_daily_nav(
                        cid, day, mon.cash_paise, mon.holdings_paise, mon.nav_paise, mon.drawdown
                    )
                    next_triggers[cid] = mon.action
                else:
                    peak_navs[cid] = max(peak_navs[cid], expected_nav)
                    dd = (peak_navs[cid] - expected_nav) / peak_navs[cid] if peak_navs[cid] > 0 else 0.0
                    self.db.record_daily_nav(
                        cid,
                        day,
                        eod_state.cash_paise,
                        expected_nav - eod_state.cash_paise,
                        expected_nav,
                        dd,
                    )
                    next_triggers[cid] = MonitorAction.NONE

        rep_res = self._run_with_retry(self.reporting_agent, profiles, limits_map)
        if rep_res.success and rep_res.output is not None:
            summary.report_data = rep_res.output

        self.db.flush_audit_jsonl()
        summary.agent_latencies_ns = self.latencies_ns
        summary.agent_failures = self.agent_failures
        summary.runtime_sec = time.perf_counter() - t0
        return summary
