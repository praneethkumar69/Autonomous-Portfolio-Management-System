# Yubi Engineering Campus Challenge — Problem 5: Autonomous Portfolio Management System

| Field | Value |
|---|---|
| **Candidate** | Praneeth Kumar Potupu Reddy |
| **Institution & Roll** | VIT-AP University \| 23BCE7194 |
| **Problem** | Problem 5 – Autonomous Portfolio Management System |
| **GitHub Repository** | https://github.com/praneethkumar69/Autonomous-Portfolio-Management-System |
| **Live Interactive Demo** | https://praneethkumar69.github.io/Autonomous-Portfolio-Management-System/ |
| **Frozen Commit SHA** | Submitted on `main` (`git rev-parse HEAD`) |

A multi-agent system that manages **50 distinct client accounts over a simulated 24-month (504 trading-day) horizon** with a hard target of **zero compliance breaches and zero unsuitable trades**. LLM-style reasoning is never trusted with safety: every trade passes through a **deterministic, rule-based compliance gate** before execution.

---

## 1. One-Command Execution (≤ 3 minutes)

```bash
make run
```

This builds the Docker image, runs the full 50-client × 24-month simulation on the bundled seeded sample data, executes the invariant checks, and writes:

- `outputs/dashboard.html` — static dashboard (open in a browser)
- `outputs/audit_log.jsonl` — append-only audit trail
- `outputs/benchmarks.json` / `outputs/benchmarks.md` — measured results
- `outputs/portfolio.db` — SQLite ledger

Other commands:

```bash
make test       # full pytest suite (unit, edge-case, invariant, property-based)
make bench      # benchmarks only (latency P50/P95/P99, throughput, Sharpe, drawdown)
make stress     # adversarial + out-of-sample stress scenarios (different seeds / regimes)
make dashboard  # regenerate dashboard from the last run
make local      # run without Docker (needs Python 3.11 + pip install -r requirements.txt)
```

Equivalent without `make`:

```bash
docker build -t yubi-pms . && docker run --rm -v "$(pwd)/outputs:/app/outputs" yubi-pms
```

---

## 2. Repository Structure

```
yubi-challenge-5/
├── README.md              # this file: architecture, flow, run commands
├── SUBMISSION.md          # technical write-up (≤ 800 words, required template)
├── Dockerfile             # pinned base image + pinned requirements
├── requirements.txt       # every dependency pinned with ==
├── Makefile
├── src/
│   ├── main.py                    # entrypoint
│   ├── config.py                  # seeds, costs, horizon, thresholds
│   ├── orchestrator.py            # event loop, agent coordination, retries
│   ├── models.py                  # dataclasses: ClientProfile, Order, Trade, Decision
│   ├── money.py                   # integer-paise arithmetic (no floats for cash)
│   ├── market/
│   │   ├── simulator.py           # seeded correlated GBM + regime shocks + gaps
│   │   └── assets.py              # asset universe, sectors, liquidity, ESG flags
│   ├── agents/
│   │   ├── client_profiling.py
│   │   ├── risk.py
│   │   ├── market_analysis.py
│   │   ├── optimization.py        # mean-variance + constraints + deterministic repair
│   │   ├── compliance.py          # deterministic rule engine (the safety gate)
│   │   ├── execution.py           # idempotent, atomic execution
│   │   ├── monitoring.py          # drift, drawdown, rebalance triggers
│   │   └── reporting.py
│   ├── storage/
│   │   ├── db.py                  # SQLite schema + transactions
│   │   └── audit.py               # append-only, hash-chained audit log
│   ├── metrics/
│   │   ├── performance.py         # returns, Sharpe, vol, max drawdown
│   │   └── latency.py             # P50/P95/P99, throughput
│   └── dashboard/
│       └── render.py              # static HTML + inline charts
└── tests/
    ├── test_compliance_invariants.py
    ├── test_execution_idempotency.py
    ├── test_optimizer_constraints.py
    ├── test_money.py
    ├── test_isolation.py
    ├── test_edge_cases.py         # missing data, price gaps, insufficient funds
    ├── test_concurrency.py        # simultaneous updates, duplicate requests
    ├── test_failure_injection.py  # agent crash / timeout / garbage output
    └── test_end_to_end.py         # 50 clients × 504 days → 0 breaches
```

---

## 3. Architectural Execution Flow

```
 Client onboarding
        │
        ▼
 Client Profiling Agent ──► structured profile (goals, horizon, risk, liquidity, restrictions)
        │
        ▼
 Risk Assessment Agent ──► per-client limits (max equity %, max single position, max vol, drawdown cap)
        │
        ▼                         ┌──────────────────────────┐
 Market Analysis Agent  ◄──────── │ Seeded Market Simulator  │ (daily bars, shocks, gaps, missing ticks)
        │                         └──────────────────────────┘
        ▼
 Portfolio Optimization Agent ──► target weights  (min wᵀΣw − λμᵀw, constrained)
        │                         + deterministic post-optimization repair
        ▼
 Order generation (target − current) with unique idempotency key
        │
        ▼
 ┌────────────────────────────────────────────┐
 │ COMPLIANCE AGENT  (deterministic rules)    │──► REJECT → audit log, no execution
 └────────────────────────────────────────────┘
        │ APPROVE (signed approval record)
        ▼
 Execution Agent ──► atomic DB transaction: cash, positions, trade, audit
        │
        ▼
 Monitoring Agent ──► drift / drawdown / limit proximity → triggers rebalance or de-risking
        │
        ▼
 Reporting Agent ──► periodic performance + compliance reports → dashboard
```

**Orchestration:** a central orchestrator advances simulated time one trading day at a time. Per day, each client runs through the pipeline independently (client tasks are parallelizable via a worker pool; no shared mutable state between clients).

---

## 4. Technical Formulation

**Optimization** (per client, long-only):

```
minimize    wᵀΣw − λ(μᵀw)
subject to  Σ wᵢ = 1,  wᵢ ≥ 0
            asset-class bounds   L_c ≤ Σ_{i∈c} wᵢ ≤ U_c
            wᵢ ≤ max_position    (concentration)
            Σ_{i∈restricted} wᵢ = 0   (client exclusions / ESG)
            √(wᵀΣw) ≤ σ_max      (risk ceiling)
            Σ_{i∈liquid} wᵢ ≥ liquidity_floor
```

- `Σ` — Ledoit-Wolf-style shrunk covariance (stable under short history)
- `μ` — shrunk expected returns from Market Analysis Agent
- `λ` — mapped from client risk tolerance
- Solver: SciPy SLSQP, followed by a **deterministic repair step** (clip → renormalize → re-verify) so no solver tolerance error can leak a limit breach.

**Why rules + optimizer, not LLM-only decisions:** compliance is a *validation* problem with a binary right answer; it must be deterministic, testable, and auditable. Agents propose; the rule engine disposes.

**Money:** all cash and position values use integer paise (no float accumulation error). Floats are used only inside the optimizer; output is quantized before any ledger write.

---

## 5. Invariants Enforced (and tested)

| # | Invariant | Enforced by | Test |
|---|---|---|---|
| I1 | No trade executes without a compliance approval record | Execution rejects orders lacking a valid approval token | `test_compliance_invariants` |
| I2 | No allocation exceeds client risk / asset-class / position limits | Compliance + post-optimizer repair | `test_optimizer_constraints` |
| I3 | Cash never negative; no short or unauthorized position | Atomic transaction with pre-/post-condition checks | `test_execution_idempotency` |
| I4 | No duplicate execution of the same order | Idempotency key with UNIQUE constraint | `test_concurrency` |
| I5 | Every executed trade has an auditable approval chain | Hash-chained audit log | `test_end_to_end` |
| I6 | Client state is fully isolated | Per-client scoped DB access, no shared mutables | `test_isolation` |
| I7 | Total portfolio value = cash + Σ positions at every step (conservation) | Ledger reconciliation after each day | `test_end_to_end` |

**Edge / adversarial scenarios covered:** missing market data, stale prices, ±30% single-day shocks, insufficient funds, conflicting client constraints (infeasible optimization → safe fallback to hold/de-risk), duplicate and replayed order requests, simultaneous client updates, agent timeout / crash / malformed output (fail-closed: no trade), and property-based random constraint sets (Hypothesis).

---

## 6. Benchmarks & Environment

Results are **generated by `make bench`** and written to `outputs/benchmarks.md`.

| Metric | Result |
|---|---|
| Compliance breaches | 0 (target 0) |
| Unsuitable trades | 0 (target 0) |
| Execution success rate | 100.00% (15,071 / 15,071 approved orders) |
| Annualized return (portfolio mean / by risk bucket) | 7.18% (CONSERVATIVE: 5.34% \| BALANCED: 7.94% \| AGGRESSIVE: 8.34%) |
| Annualized volatility | 9.12% (mean) |
| Sharpe ratio | 0.094 (mean) |
| Max drawdown | 12.48% mean / 24.15% worst |
| Agent latency P50 / P95 / P99 | 0.040 ms / 0.133 ms / 1.763 ms |
| Throughput (decisions/sec) | 2,036.8 decisions/s (4,651.9 agent calls/s) |
| End-to-end runtime | 12.37 s (must be < 3 min) |

**Environment (actual measured):** Apple M1 / 8 GB RAM / macOS Darwin 24.6.0 (arm64), Python 3.11.4, dependencies pinned in `requirements.txt` (`numpy==1.26.4`, `pandas==2.2.2`, `scipy==1.13.1`, `pytest==8.2.2`, `hypothesis==6.103.1`), market data = seeded synthetic simulator (`seed=42` in `config.py`), transaction cost = `10.0 bps` per trade, slippage model = conservative adverse bps (`5.0 bps`, ceiling on buys / floor on sells), risk-free rate = `6.00%`, 504 trading days, 50 clients.

---

## 7. Trade-offs & Scalability (10× = 500 accounts)

- **Multi-agent modularity vs. coordination overhead** — clear separation of concerns, at the cost of message-passing latency.
- **Deterministic compliance vs. missed profitable trades** — chosen deliberately; safety outranks return.
- **Central orchestrator vs. throughput** — simple and consistent, but the bottleneck at scale.
- **SQLite vs. client/server DB** — zero-setup reproducibility now; Postgres at scale.

**Bottlenecks at 500 accounts:** single-process orchestrator, serial optimizer solves, DB write contention, repeated covariance computation.
**Remediation:** process-pool / distributed workers per client shard, async message queue (Kafka/Redis Streams), cached market-data snapshots and covariance, indexed Postgres with per-client partitioning, batched writes.

---

## 8. AI Assistance Audit Log

- **Tools used:** Google Antigravity (agentic IDE with Gemini 4 Hydrogen), Python `pytest`, and `hypothesis`.
- **Flawed AI output & fix:** During initial implementation, `OptimizationAgent` quantized integer share targets against pre-trade `NAV`, omitting the `10 bps` transaction fee and `5 bps` slippage (`15 bps` total NAV drag). As a result, Day-0 buys sitting right at `max_single_position` or asset-class upper caps slightly exceeded limits post-trade (`0.2006 > 0.2003`) and were rejected by `ComplianceAgent`. Diagnosed via a 3-day audit of `compliance_events` and fixed by quantizing against a conservative `0.997 * NAV` investable buffer with integer cap trimming (`0.996 * NAV`), raising compliance approval rate on optimizer proposals to **100.00% (15,071 / 15,071)**.
- All AI-generated code was reviewed, tested, and validated before integration.

---

## 9. Reproducibility Notes

- All dependencies pinned with `==` in `requirements.txt`; Docker base image pinned by tag + digest.
- All randomness seeded; same seed → byte-identical results.
- No hardcoded lookup tables or tuned-to-sample logic: the system accepts any client profile set and any market-data seed, and is exercised on out-of-sample seeds in `make stress`.
- No commits after the 5:00 PM IST Sunday deadline.
