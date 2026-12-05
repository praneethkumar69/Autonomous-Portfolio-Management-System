"""Client Profiling Agent: parameterized generation of diverse client portfolios."""

from __future__ import annotations

import numpy as np

from src.agents.base import BaseAgent
from src.models import AssetClass, ClientProfile, Goal, Sector

ARCHETYPE_SPECS = (
    {
        "archetype": "CONSERVATIVE_RETIREE",
        "goals": (Goal.RETIREMENT, Goal.INCOME),
        "horizon": (3, 9),
        "risk_tol": (0.14, 0.28),
        "liq_need": (0.20, 0.35),
        "esg_prob": 0.20,
        "max_pos": (0.18, 0.26),
        "bounds": {
            AssetClass.EQUITY: ((0.05, 0.12), (0.22, 0.32)),
            AssetClass.BONDS: ((0.30, 0.42), (0.58, 0.70)),
            AssetClass.GOLD: ((0.03, 0.08), (0.14, 0.20)),
            AssetClass.LIQUID: ((0.18, 0.28), (0.38, 0.50)),
            AssetClass.REIT: ((0.00, 0.00), (0.08, 0.12)),
        },
        "capital_lakhs": (20, 90),
    },
    {
        "archetype": "CAPITAL_PRESERVATION",
        "goals": (Goal.CAPITAL_PRESERVATION, Goal.INCOME),
        "horizon": (2, 7),
        "risk_tol": (0.10, 0.24),
        "liq_need": (0.25, 0.40),
        "esg_prob": 0.15,
        "max_pos": (0.20, 0.28),
        "bounds": {
            AssetClass.EQUITY: ((0.00, 0.08), (0.16, 0.26)),
            AssetClass.BONDS: ((0.35, 0.45), (0.62, 0.75)),
            AssetClass.GOLD: ((0.02, 0.06), (0.12, 0.18)),
            AssetClass.LIQUID: ((0.22, 0.32), (0.42, 0.55)),
            AssetClass.REIT: ((0.00, 0.00), (0.05, 0.10)),
        },
        "capital_lakhs": (25, 100),
    },
    {
        "archetype": "BALANCED_ACCUMULATOR",
        "goals": (Goal.EDUCATION, Goal.WEALTH_GROWTH, Goal.RETIREMENT),
        "horizon": (7, 15),
        "risk_tol": (0.38, 0.58),
        "liq_need": (0.10, 0.22),
        "esg_prob": 0.25,
        "max_pos": (0.16, 0.24),
        "bounds": {
            AssetClass.EQUITY: ((0.25, 0.35), (0.48, 0.58)),
            AssetClass.BONDS: ((0.20, 0.28), (0.40, 0.50)),
            AssetClass.GOLD: ((0.03, 0.08), (0.14, 0.20)),
            AssetClass.LIQUID: ((0.08, 0.14), (0.25, 0.35)),
            AssetClass.REIT: ((0.00, 0.04), (0.10, 0.16)),
        },
        "capital_lakhs": (15, 75),
    },
    {
        "archetype": "GROWTH_INVESTOR",
        "goals": (Goal.WEALTH_GROWTH, Goal.EDUCATION),
        "horizon": (10, 20),
        "risk_tol": (0.60, 0.78),
        "liq_need": (0.08, 0.18),
        "esg_prob": 0.20,
        "max_pos": (0.18, 0.26),
        "bounds": {
            AssetClass.EQUITY: ((0.40, 0.50), (0.65, 0.75)),
            AssetClass.BONDS: ((0.10, 0.16), (0.28, 0.36)),
            AssetClass.GOLD: ((0.00, 0.05), (0.12, 0.18)),
            AssetClass.LIQUID: ((0.05, 0.10), (0.20, 0.28)),
            AssetClass.REIT: ((0.00, 0.04), (0.10, 0.18)),
        },
        "capital_lakhs": (15, 80),
    },
    {
        "archetype": "AGGRESSIVE_ALPHA",
        "goals": (Goal.WEALTH_GROWTH,),
        "horizon": (14, 25),
        "risk_tol": (0.78, 0.94),
        "liq_need": (0.05, 0.14),
        "esg_prob": 0.10,
        "max_pos": (0.20, 0.30),
        "bounds": {
            AssetClass.EQUITY: ((0.48, 0.58), (0.74, 0.84)),
            AssetClass.BONDS: ((0.04, 0.10), (0.20, 0.28)),
            AssetClass.GOLD: ((0.00, 0.04), (0.10, 0.15)),
            AssetClass.LIQUID: ((0.04, 0.08), (0.16, 0.24)),
            AssetClass.REIT: ((0.00, 0.05), (0.12, 0.20)),
        },
        "capital_lakhs": (20, 100),
    },
    {
        "archetype": "ESG_FOCUSED",
        "goals": (Goal.RETIREMENT, Goal.WEALTH_GROWTH),
        "horizon": (8, 18),
        "risk_tol": (0.40, 0.68),
        "liq_need": (0.10, 0.22),
        "esg_prob": 1.00,
        "max_pos": (0.18, 0.26),
        "bounds": {
            AssetClass.EQUITY: ((0.22, 0.34), (0.50, 0.62)),
            AssetClass.BONDS: ((0.18, 0.26), (0.40, 0.50)),
            AssetClass.GOLD: ((0.03, 0.07), (0.14, 0.18)),
            AssetClass.LIQUID: ((0.08, 0.14), (0.25, 0.35)),
            AssetClass.REIT: ((0.00, 0.03), (0.08, 0.14)),
        },
        "capital_lakhs": (18, 85),
    },
)


class ClientProfilingAgent(BaseAgent[list[ClientProfile]]):
    """Generates parameterized, diverse client profiles from seeded archetypes."""

    def __init__(self, timeout_sec: float = 5.0) -> None:
        super().__init__(name="ClientProfilingAgent", timeout_sec=timeout_sec)

    def run(
        self,
        num_clients: int,
        seed: int,
        include_infeasible: bool = True,
    ) -> list[ClientProfile]:
        rng = np.random.default_rng(seed + 101)
        profiles: list[ClientProfile] = []
        optional_exclusions = (Sector.ENERGY, Sector.REAL_ESTATE)

        for idx in range(num_clients):
            spec = ARCHETYPE_SPECS[idx % len(ARCHETYPE_SPECS)]
            client_id = f"CL_{idx + 1:03d}"
            goal = spec["goals"][int(rng.integers(0, len(spec["goals"])))]
            horizon = int(rng.integers(spec["horizon"][0], spec["horizon"][1] + 1))
            risk_tol = round(float(rng.uniform(*spec["risk_tol"])), 4)
            liq_need = round(float(rng.uniform(*spec["liq_need"])), 4)
            esg_only = bool(rng.random() < spec["esg_prob"])
            max_pos = round(float(rng.uniform(*spec["max_pos"])), 4)

            excluded_sectors: set[Sector] = set()
            if rng.random() < 0.25:
                sec = optional_exclusions[int(rng.integers(0, len(optional_exclusions)))]
                excluded_sectors.add(sec)

            bounds: dict[AssetClass, tuple[float, float]] = {}
            for ac, (lo_rng, hi_rng) in spec["bounds"].items():
                lo = round(float(rng.uniform(*lo_rng)), 4)
                hi = round(float(rng.uniform(*hi_rng)), 4)
                if ac == AssetClass.REIT and Sector.REAL_ESTATE in excluded_sectors:
                    lo, hi = 0.0, 0.0
                if hi < lo:
                    hi = lo
                bounds[ac] = (lo, hi)

            # Ensure liquid upper bound accommodates liquidity floor
            liq_lo, liq_hi = bounds[AssetClass.LIQUID]
            if liq_hi < liq_need:
                bounds[AssetClass.LIQUID] = (liq_lo, min(0.60, round(liq_need + 0.12, 4)))

            # Guarantee feasible sum of lower bounds <= 0.85 for normal profiles
            total_lo = sum(v[0] for v in bounds.values())
            if total_lo > 0.85:
                scale = 0.80 / total_lo
                bounds = {ac: (round(lo * scale, 4), hi) for ac, (lo, hi) in bounds.items()}

            cap_lakhs = int(rng.integers(spec["capital_lakhs"][0], spec["capital_lakhs"][1] + 1))
            initial_capital_paise = cap_lakhs * 100_000 * 100  # 1 lakh = 100,000 INR = 10,000,000 paise

            profiles.append(
                ClientProfile(
                    client_id=client_id,
                    archetype=str(spec["archetype"]),
                    goal=goal,
                    horizon_years=horizon,
                    risk_tolerance=risk_tol,
                    liquidity_need=liq_need,
                    esg_only=esg_only,
                    excluded_sectors=frozenset(excluded_sectors),
                    excluded_assets=frozenset(),
                    max_position=max_pos,
                    asset_class_bounds=bounds,
                    initial_capital_paise=initial_capital_paise,
                    is_deliberately_infeasible=False,
                )
            )

        if include_infeasible and num_clients >= 20:
            # Inject two deliberately conflicting/infeasible constraint profiles
            c_idx1 = num_clients - 2
            p1 = profiles[c_idx1]
            infeasible_bounds_1 = dict(p1.asset_class_bounds)
            infeasible_bounds_1[AssetClass.EQUITY] = (0.70, 0.85)
            infeasible_bounds_1[AssetClass.BONDS] = (0.50, 0.65)
            profiles[c_idx1] = ClientProfile(
                client_id=p1.client_id,
                archetype="CONFLICTING_BOUNDS",
                goal=p1.goal,
                horizon_years=p1.horizon_years,
                risk_tolerance=p1.risk_tolerance,
                liquidity_need=p1.liquidity_need,
                esg_only=p1.esg_only,
                excluded_sectors=p1.excluded_sectors,
                excluded_assets=p1.excluded_assets,
                max_position=p1.max_position,
                asset_class_bounds=infeasible_bounds_1,
                initial_capital_paise=p1.initial_capital_paise,
                is_deliberately_infeasible=True,
            )

            c_idx2 = num_clients - 1
            p2 = profiles[c_idx2]
            profiles[c_idx2] = ClientProfile(
                client_id=p2.client_id,
                archetype="OVERCONSTRAINED_CAP",
                goal=p2.goal,
                horizon_years=p2.horizon_years,
                risk_tolerance=p2.risk_tolerance,
                liquidity_need=p2.liquidity_need,
                esg_only=True,
                excluded_sectors=frozenset({Sector.TECHNOLOGY, Sector.FINANCIALS}),
                excluded_assets=p2.excluded_assets,
                max_position=0.04,  # <= 4% per asset across < 12 eligible ESG assets -> max sum < 0.48 < 1.0
                asset_class_bounds=p2.asset_class_bounds,
                initial_capital_paise=p2.initial_capital_paise,
                is_deliberately_infeasible=True,
            )

        return profiles
