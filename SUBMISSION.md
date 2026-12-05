Submission Header: Problem 5 – Autonomous Portfolio Management System
Candidate Name: Praneeth Kumar Potupu Reddy
Institution & Roll Identifier: VIT-AP University | 23BCE7194
GitHub Repository Link: https://github.com/praneethkumar69/Autonomous-Portfolio-Management-System
Target Commit Hash: 93ebfe56aaaf545c3fdd0fbb9152b623136da20f

## 1. Problem Definition
The objective is to engineer an autonomous multi-agent portfolio management system managing **50 distinct client accounts** over a simulated **two-year horizon (504 trading days)**. Each client has unique goals, investment horizons, risk tolerance, liquidity needs, ESG/sector exclusions, and allocation bounds. The system must continuously monitor market conditions, optimize allocations, and execute trades with **zero compliance breaches and zero unsuitable trades**.

## 2. Solution Approach with Use Case
Specialized agents coordinate under a centralized `Orchestrator`:
1. Client registers goals, horizon, risk tolerance, liquidity needs, and restrictions.
2. `ClientProfilingAgent` creates structured profiles across archetypes (plus 2 deliberately conflicting profiles).
3. `RiskAgent` derives numerical limits (`max_equity_pct`, `max_single_position`, `volatility_ceiling`, `drawdown_cap`, `liquidity_floor`).
4. `MarketAnalysisAgent` processes daily prices from the seeded GBM simulator to compute shrunk covariance and expected returns.
5. `OptimizationAgent` generates constrained target weights and integer share quantities.
6. `ComplianceAgent` validates every order against client rules and issues an HMAC-SHA256 approval token (or rejects and logs).
7. `ExecutionAgent` executes only approved orders atomically in SQLite.
8. `MonitoringAgent` tracks drift, volatility, and drawdown to trigger rebalances or de-risking.
9. `ReportingAgent` generates periodic performance and compliance reports.

**Decision trade-offs:** Safety and suitability take strict priority over aggressive returns; deterministic rule-based validation replaces probabilistic LLM-only decisions, and infeasible constraints fall back safely to hold/de-risk.

## 3. User Interface Design
`src/dashboard/render.py` generates a static, self-contained `outputs/dashboard.html` (hosted live at https://praneethkumar69.github.io/Autonomous-Portfolio-Management-System/ via GitHub Pages) providing: a 50-client overview table, per-client allocation bars and 24-month NAV inspector, risk-exposure vs. volatility-ceiling charts, simulated market regime and `±30%` shock updates, filterable trade/approval history, SHA-256 audit logs, and a two-year risk-bucket vs. equal-weight benchmark comparison chart.

## 4. System Architecture & Technical Approach
Optimization solves the long-only mean-variance problem per client:
`min wᵀΣw - λ(μᵀw)` subject to `Σwᵢ = 1`, `wᵢ ≥ 0`, `wᵢ = 0` on exclusions, `wᵢ ≤ max_position`, `L_c ≤ Σ_{i∈c} wᵢ ≤ U_c`, `Σ_{i∈liquid} wᵢ ≥ liquidity_floor`, and `√(wᵀΣw) ≤ σ_max`.
`Σ` uses Ledoit-Wolf-style OAS shrinkage for positive-definiteness; `μ` shrinks sample returns toward asset-class priors. SciPy `SLSQP` (with analytical Jacobians) is followed by a **deterministic repair step** (water-filling class/cap projection + convex bisection with the min-variance feasible portfolio) so solver tolerance errors never breach limits. Monetary ledgers use **integer paise** (`Decimal` quantization). SQLite WAL storage enforces `CHECK` constraints, `UNIQUE` idempotency keys, and a SHA-256 hash-chained `audit_log`.

## 5. Invariants, Concurrency & Edge Conditions
Enforced invariants: **(I1)** no trade without HMAC-signed compliance approval; **(I2)** no allocation beyond client risk/class/position caps; **(I3)** cash `≥ 0`, no short positions; **(I4)** idempotency keys prevent duplicate executions; **(I5)** tamper-evident SHA-256 audit chain; **(I6)** strict `client_id` isolation; **(I7)** daily conservation (`NAV = cash + Σ qty·price`). Automated tests cover missing/stale ticks, `±30%` shocks, insufficient cash, conflicting constraints, concurrent duplicate requests, simultaneous client updates, Hypothesis random constraints, and fail-closed agent crashes/timeouts.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Apple M1 (8 GB RAM), macOS Darwin 24.6.0 (arm64), Python 3.11.4 (`numpy==1.26.4`, `pandas==2.2.2`, `scipy==1.13.1`, `pytest==8.2.2`, `hypothesis==6.103.1`), `seed=42`, 50 clients × 504 days, `10 bps` transaction fee, `5 bps` slippage, `6.00%` risk-free rate.

**Measured results (`make local` / `make bench`):**
- **Compliance breaches / Unsuitable trades:** `0` / `0`
- **Execution success rate:** `100.00%` (`15,071 / 15,071` approved orders)
- **Mean annualized return:** `7.18%` (Conservative `5.34%`, Balanced `7.94%`, Aggressive `8.34%`)
- **Annualized volatility / Sharpe / Max drawdown:** `9.12%` / `0.094` / `12.48%` mean (`24.15%` worst)
- **Agent latency P50 / P95 / P99:** `0.040 ms` / `0.133 ms` / `1.763 ms`
- **Throughput / Runtime:** `2,036.8 decisions/s` | `12.37 s` end-to-end
- **Stress runs (`make stress`):** 3 unseen-seed crisis/shock runs passed with `0` breaches and `0` unsuitable trades.

## 7. Trade-Off Analysis & Scalability Limits
Multi-agent modularity improves auditability at slight coordination overhead; deterministic compliance prioritizes safety over marginal alpha; SQLite simplifies zero-config reproducibility. At `10×` scale (`500` accounts), bottlenecks are single-process orchestration, SQLite write-lock contention, and serial `SLSQP` solves. Remediation: distributed client-sharded worker processes, asynchronous queues (Redis/Kafka), daily shared covariance caching, and partitioned PostgreSQL with batched ledger writes.

## 8. AI Assistance Audit Log (Mandatory)
- **AI and development tools:** Google Antigravity (Gemini 4 Hydrogen), Python `pytest`, `hypothesis`.
- **AI-generated error and diagnosis:** Initial `OptimizationAgent` quantized integer shares against pre-trade `NAV`, ignoring `15 bps` post-trade fee/slippage drag, causing `ComplianceAgent` to reject valid Day-0 buys (`0.2006 > 0.2003` cap). Diagnosed via 3-day `compliance_events` inspection and fixed using a conservative `0.997 × NAV` quantization buffer plus integer cap trimming, raising approval rate to `100.00%`. All generated code was reviewed and validated before integration.
