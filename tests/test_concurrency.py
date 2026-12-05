"""Concurrency tests: simultaneous client updates and concurrent duplicate requests."""

import concurrent.futures
from pathlib import Path

from src.agents.compliance import ComplianceAgent
from src.agents.execution import ExecutionAgent
from src.agents.market_analysis import MarketAnalysisAgent
from src.agents.risk import RiskAgent
from src.config import sim_timestamp
from src.market.simulator import MarketSimulator
from src.models import AssetClass, ClientProfile, Goal, Order, OrderSide
from src.storage.audit import verify_db_audit_chain
from src.storage.db import Database


def test_concurrent_duplicate_idempotency_requests_execute_once(tmp_path: Path):
    db = Database(tmp_path / "conc_dup.db", tmp_path / "audit.jsonl")
    sim = MarketSimulator(seed=19, num_days=10)
    snap = sim.get_snapshot(0)
    val_p = sim.get_valuation_prices(0)
    ma = MarketAnalysisAgent(sim.assets).run(snap, sim.get_price_history(0))
    bounds = {
        AssetClass.EQUITY: (0.0, 0.5),
        AssetClass.BONDS: (0.0, 0.5),
        AssetClass.GOLD: (0.0, 0.2),
        AssetClass.LIQUID: (0.1, 1.0),
        AssetClass.REIT: (0.0, 0.2),
    }
    profile = ClientProfile("CL_C1", "BAL", Goal.WEALTH_GROWTH, 10, 0.5, 0.1, False, frozenset(), frozenset(), 0.5, bounds, 50_000_000)
    limits = RiskAgent().run(profile)
    db.onboard_client(profile, limits, 0)

    secret = b"conc-secret"
    comp = ComplianceAgent(sim.assets, hmac_secret=secret)
    exe = ExecutionAgent(db, hmac_secret=secret)

    state = db.get_portfolio_state("CL_C1", 0)
    order = Order("O_DUP", "SAME_IDEM_KEY", "CL_C1", 0, "LQ_OVERNIGHT", OrderSide.BUY, 100, val_p["LQ_OVERNIGHT"], sim_timestamp(0))
    tok, _ = comp.run(order, state, profile, limits, snap, ma, val_p)
    db.record_order_and_approval(order, tok)

    def _fire(_):
        return exe.run(order, tok, snap)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_fire, range(12)))

    new_executions = [r for r in results if not r[1]]
    dup_replays = [r for r in results if r[1]]
    assert len(new_executions) == 1
    assert len(dup_replays) == 11
    assert db.get_portfolio_state("CL_C1", 0).holdings["LQ_OVERNIGHT"] == 100
    assert len(db.fetch_all("SELECT * FROM trades")) == 1
    ok_chain, _ = verify_db_audit_chain(db.conn)
    assert ok_chain
    db.close()


def test_simultaneous_multi_client_updates_maintain_isolation_and_chain(tmp_path: Path):
    db = Database(tmp_path / "conc_multi.db", tmp_path / "audit.jsonl")
    sim = MarketSimulator(seed=23, num_days=10)
    snap = sim.get_snapshot(0)
    val_p = sim.get_valuation_prices(0)
    ma = MarketAnalysisAgent(sim.assets).run(snap, sim.get_price_history(0))
    bounds = {
        AssetClass.EQUITY: (0.0, 0.5),
        AssetClass.BONDS: (0.0, 0.5),
        AssetClass.GOLD: (0.0, 0.2),
        AssetClass.LIQUID: (0.1, 1.0),
        AssetClass.REIT: (0.0, 0.2),
    }

    secret = b"conc-multi-secret"
    comp = ComplianceAgent(sim.assets, hmac_secret=secret)
    exe = ExecutionAgent(db, hmac_secret=secret)

    cids = [f"CL_M{i:02d}" for i in range(16)]
    clients = {}
    for cid in cids:
        p = ClientProfile(cid, "BAL", Goal.WEALTH_GROWTH, 10, 0.5, 0.1, False, frozenset(), frozenset(), 0.5, bounds, 20_000_000)
        lim = RiskAgent().run(p)
        db.onboard_client(p, lim, 0)
        clients[cid] = (p, lim)

    def _trade_client(cid: str):
        p, lim = clients[cid]
        st = db.get_portfolio_state(cid, 0)
        order = Order(f"ORD_{cid}", f"IDEM_{cid}", cid, 0, "LQ_OVERNIGHT", OrderSide.BUY, 50, val_p["LQ_OVERNIGHT"], sim_timestamp(0))
        tok, _ = comp.run(order, st, p, lim, snap, ma, val_p)
        db.record_order_and_approval(order, tok)
        return exe.run(order, tok, snap)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_trade_client, cids))

    assert all(not dup for _, dup in results)
    for cid in cids:
        st = db.get_portfolio_state(cid, 0)
        assert st.holdings["LQ_OVERNIGHT"] == 50
        assert st.cash_paise < 20_000_000
    ok_chain, msg = verify_db_audit_chain(db.conn)
    assert ok_chain, msg
    db.close()
