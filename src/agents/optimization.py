"""Portfolio Optimization Agent: mean-variance SLSQP + deterministic repair + safe fallback."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize

from src.agents.base import BaseAgent
from src.models import (
    Asset,
    AssetClass,
    ClientProfile,
    LiquidityTier,
    MarketAnalysisOutput,
    MarketSnapshot,
    OptimizationResult,
    PortfolioState,
    RiskLimits,
)
from src.money import quantize_weights_to_quantities


def _distribute_within_class(
    raw_sub: np.ndarray, target_sum: float, cap: float
) -> np.ndarray | None:
    """Water-fill non-negative weights in an asset class to sum to target_sum with w_i <= cap."""
    k = len(raw_sub)
    if target_sum < -1e-9 or k * cap < target_sum - 1e-9:
        return None
    if target_sum <= 1e-12 or k == 0:
        return np.zeros(k, dtype=np.float64)

    w = np.maximum(0.0, raw_sub.astype(np.float64).copy())
    if w.sum() <= 1e-12:
        w = np.ones(k, dtype=np.float64)

    fixed = np.zeros(k, dtype=bool)
    remaining = target_sum
    for _ in range(k + 2):
        free = ~fixed
        if not np.any(free):
            break
        free_sum = float(w[free].sum())
        if free_sum <= 1e-14:
            w[free] = remaining / float(np.sum(free))
        else:
            w[free] = w[free] * (remaining / free_sum)
        over = free & (w > cap)
        if not np.any(over):
            break
        w[over] = cap
        fixed[over] = True
        remaining = max(0.0, target_sum - float(w[fixed].sum()))
    return np.clip(w, 0.0, cap)


def check_linear_feasibility(
    eligible_mask: np.ndarray,
    liquid_mask: np.ndarray,
    class_indices: dict[AssetClass, list[int]],
    class_bounds: dict[AssetClass, tuple[float, float]],
    max_pos: float,
    liquidity_floor: float,
) -> tuple[bool, str]:
    """Deterministically verify whether linear constraints define a non-empty polytope."""
    if max_pos <= 0 or liquidity_floor < 0 or liquidity_floor > 1.0 + 1e-9:
        return False, "Invalid max_pos or liquidity_floor"

    sum_lo = 0.0
    sum_eff_hi = 0.0
    max_liq_total = 0.0
    min_nonliq_total = 0.0

    for ac, (lo, hi) in class_bounds.items():
        if lo < -1e-9 or hi < lo - 1e-9:
            return False, f"Invalid bounds for {ac.value}: ({lo}, {hi})"
        elig_idx = [i for i in class_indices.get(ac, []) if eligible_mask[i]]
        cap_c = len(elig_idx) * max_pos
        eff_hi = min(hi, cap_c)
        if eff_hi < lo - 1e-9:
            return False, f"Insufficient eligible capacity in {ac.value}: cap={cap_c:.4f} < lo={lo:.4f}"
        sum_lo += lo
        sum_eff_hi += eff_hi

        n_liq = sum(1 for i in elig_idx if liquid_mask[i])
        max_liq_c = min(eff_hi, n_liq * max_pos)
        max_liq_total += max_liq_c
        min_nonliq_c = max(0.0, lo - n_liq * max_pos)
        min_nonliq_total += min_nonliq_c

    if sum_lo > 1.0 + 1e-7:
        return False, f"Sum of class lower bounds {sum_lo:.4f} > 1.0"
    if sum_eff_hi < 1.0 - 1e-7:
        return False, f"Sum of effective class upper bounds {sum_eff_hi:.4f} < 1.0"
    if max_liq_total < liquidity_floor - 1e-7:
        return False, f"Max liquid capacity {max_liq_total:.4f} < floor {liquidity_floor:.4f}"
    if 1.0 - min_nonliq_total < liquidity_floor - 1e-7:
        return False, f"Forced non-liquid lower bounds violate liquidity floor {liquidity_floor:.4f}"
    return True, "OK"


def linear_repair(
    raw_weights: np.ndarray,
    eligible_mask: np.ndarray,
    liquid_mask: np.ndarray,
    class_indices: dict[AssetClass, list[int]],
    class_bounds: dict[AssetClass, tuple[float, float]],
    max_pos: float,
    liquidity_floor: float,
) -> np.ndarray | None:
    """Deterministically project weights onto exact linear constraint polytope."""
    ok, _ = check_linear_feasibility(
        eligible_mask, liquid_mask, class_indices, class_bounds, max_pos, liquidity_floor
    )
    if not ok:
        return None

    n = len(raw_weights)
    w = np.where(eligible_mask, np.maximum(0.0, raw_weights.astype(np.float64)), 0.0)

    elig_by_class: dict[AssetClass, list[int]] = {
        ac: [i for i in class_indices.get(ac, []) if eligible_mask[i]]
        for ac in class_bounds
    }
    eff_bounds: dict[AssetClass, tuple[float, float]] = {}
    class_totals: dict[AssetClass, float] = {}
    for ac, (lo, hi) in class_bounds.items():
        eff_hi = min(hi, len(elig_by_class[ac]) * max_pos)
        eff_lo = max(0.0, min(lo, eff_hi))
        eff_bounds[ac] = (eff_lo, eff_hi)
        raw_c = float(w[elig_by_class[ac]].sum()) if elig_by_class[ac] else 0.0
        class_totals[ac] = float(np.clip(raw_c, eff_lo, eff_hi))

    # Balance sum(class_totals) == 1.0 within [eff_lo, eff_hi]
    for _ in range(30):
        diff = 1.0 - sum(class_totals.values())
        if abs(diff) <= 1e-12:
            break
        if diff > 0:
            slacks = {ac: max(0.0, eff_bounds[ac][1] - class_totals[ac]) for ac in class_bounds}
            tot_slack = sum(slacks.values())
            if tot_slack <= 1e-14:
                return None
            for ac, sl in slacks.items():
                if sl > 0:
                    class_totals[ac] = min(eff_bounds[ac][1], class_totals[ac] + diff * (sl / tot_slack))
        else:
            slacks = {ac: max(0.0, class_totals[ac] - eff_bounds[ac][0]) for ac in class_bounds}
            tot_slack = sum(slacks.values())
            if tot_slack <= 1e-14:
                return None
            for ac, sl in slacks.items():
                if sl > 0:
                    class_totals[ac] = max(eff_bounds[ac][0], class_totals[ac] + diff * (sl / tot_slack))

    repaired = np.zeros(n, dtype=np.float64)
    for ac, idx_list in elig_by_class.items():
        if not idx_list:
            continue
        sub = _distribute_within_class(w[idx_list], class_totals[ac], max_pos)
        if sub is None:
            return None
        repaired[idx_list] = sub

    # Enforce liquidity_floor via intra-class then inter-class transfers
    liq_sum = float(repaired[liquid_mask].sum())
    if liq_sum < liquidity_floor - 1e-9:
        # 1) Intra-class shift from non-liquid to liquid
        for ac, idx_list in elig_by_class.items():
            if liq_sum >= liquidity_floor - 1e-10:
                break
            liq_idx = [i for i in idx_list if liquid_mask[i]]
            non_idx = [i for i in idx_list if not liquid_mask[i]]
            if not liq_idx or not non_idx:
                continue
            avail_give = float(repaired[non_idx].sum())
            avail_take = float(np.sum(max_pos - repaired[liq_idx]))
            shift = min(liquidity_floor - liq_sum, avail_give, avail_take)
            if shift > 1e-12:
                # Take proportionally from non-liquid, give to liquid with cap
                repaired[non_idx] *= (avail_give - shift) / max(1e-14, avail_give)
                sub_liq = _distribute_within_class(
                    repaired[liq_idx] + shift / len(liq_idx),
                    float(repaired[liq_idx].sum()) + shift,
                    max_pos,
                )
                if sub_liq is not None:
                    repaired[liq_idx] = sub_liq
                    liq_sum = float(repaired[liquid_mask].sum())

        # 2) Inter-class shift from non-liquid classes above lo to liquid classes below eff_hi
        for _ in range(50):
            liq_sum = float(repaired[liquid_mask].sum())
            if liq_sum >= liquidity_floor - 1e-10:
                break
            need = liquidity_floor - liq_sum
            donor_classes = []
            for ac, idx_list in elig_by_class.items():
                non_idx = [i for i in idx_list if not liquid_mask[i]]
                c_sum = float(repaired[idx_list].sum())
                giveable = min(c_sum - eff_bounds[ac][0], float(repaired[non_idx].sum()))
                if giveable > 1e-12:
                    donor_classes.append((ac, non_idx, giveable))
            recv_classes = []
            for ac, idx_list in elig_by_class.items():
                liq_idx = [i for i in idx_list if liquid_mask[i]]
                c_sum = float(repaired[idx_list].sum())
                takeable = min(eff_bounds[ac][1] - c_sum, float(np.sum(max_pos - repaired[liq_idx])))
                if takeable > 1e-12:
                    recv_classes.append((ac, liq_idx, takeable))
            if not donor_classes or not recv_classes:
                break
            tot_give = sum(x[2] for x in donor_classes)
            tot_take = sum(x[2] for x in recv_classes)
            step = min(need, tot_give, tot_take)
            if step <= 1e-12:
                break
            for _, non_idx, g in donor_classes:
                delta = step * (g / tot_give)
                cur = float(repaired[non_idx].sum())
                if cur > 1e-14:
                    repaired[non_idx] *= max(0.0, (cur - delta) / cur)
            for _, liq_idx, t_cap in recv_classes:
                delta = step * (t_cap / tot_take)
                sub_liq = _distribute_within_class(
                    repaired[liq_idx] + delta / len(liq_idx),
                    float(repaired[liq_idx].sum()) + delta,
                    max_pos,
                )
                if sub_liq is not None:
                    repaired[liq_idx] = sub_liq

    # Final exact normalization & strict cap clamp
    repaired = np.where(eligible_mask, np.clip(repaired, 0.0, max_pos), 0.0)
    err = 1.0 - float(repaired.sum())
    if abs(err) > 1e-12:
        for ac, idx_list in elig_by_class.items():
            if abs(err) <= 1e-12:
                break
            c_sum = float(repaired[idx_list].sum())
            if err > 0:
                c_room = eff_bounds[ac][1] - c_sum
                for i in idx_list:
                    if err <= 1e-12 or c_room <= 1e-14:
                        break
                    add = min(err, c_room, max_pos - repaired[i])
                    if add > 0:
                        repaired[i] += add
                        err -= add
                        c_room -= add
            else:
                c_room = c_sum - eff_bounds[ac][0]
                for i in idx_list:
                    if err >= -1e-12 or c_room <= 1e-14:
                        break
                    sub_v = min(-err, c_room, repaired[i])
                    if sub_v > 0:
                        repaired[i] -= sub_v
                        err += sub_v
                        c_room -= sub_v
    return repaired


def verify_portfolio_constraints(
    weights: np.ndarray,
    eligible_mask: np.ndarray,
    liquid_mask: np.ndarray,
    class_indices: dict[AssetClass, list[int]],
    class_bounds: dict[AssetClass, tuple[float, float]],
    max_pos: float,
    liquidity_floor: float,
    cov_matrix: np.ndarray,
    sigma_max: float,
    tol: float = 1e-6,
) -> tuple[bool, str]:
    """Verify every portfolio optimization constraint strictly."""
    if not np.all(np.isfinite(weights)):
        return False, "Non-finite weights"
    if abs(float(weights.sum()) - 1.0) > tol:
        return False, f"Sum of weights {weights.sum():.8f} != 1.0"
    if np.any(weights < -tol):
        return False, f"Negative weight min={weights.min():.8f}"
    if np.any(weights[~eligible_mask] > tol):
        return False, "Non-zero weight on excluded/ineligible asset"
    if np.any(weights > max_pos + tol):
        return False, f"Position cap exceeded: max={weights.max():.6f} > {max_pos:.6f}"
    for ac, (lo, hi) in class_bounds.items():
        idx = class_indices.get(ac, [])
        c_sum = float(weights[idx].sum()) if idx else 0.0
        if c_sum < lo - tol or c_sum > hi + tol:
            return False, f"Class {ac.value} sum {c_sum:.6f} outside [{lo:.6f}, {hi:.6f}]"
    liq_sum = float(weights[liquid_mask].sum())
    if liq_sum < liquidity_floor - tol:
        return False, f"Liquidity {liq_sum:.6f} < floor {liquidity_floor:.6f}"
    port_vol = float(np.sqrt(max(0.0, float(weights @ cov_matrix @ weights))))
    if port_vol > sigma_max + tol:
        return False, f"Volatility {port_vol:.6f} > ceiling {sigma_max:.6f}"
    return True, "OK"


def optimize_and_repair(
    mu: np.ndarray,
    cov_matrix: np.ndarray,
    risk_lambda: float,
    eligible_mask: np.ndarray,
    liquid_mask: np.ndarray,
    class_indices: dict[AssetClass, list[int]],
    class_bounds: dict[AssetClass, tuple[float, float]],
    max_pos: float,
    liquidity_floor: float,
    sigma_max: float,
) -> tuple[np.ndarray | None, bool, bool, str]:
    """Solve mean-variance optimization with SLSQP (analytical gradients) and deterministic repair.

    Returns (weights, feasible, was_repaired, reason).
    """
    n = len(mu)
    ok_lin, reason = check_linear_feasibility(
        eligible_mask, liquid_mask, class_indices, class_bounds, max_pos, liquidity_floor
    )
    if not ok_lin:
        return None, False, False, reason

    # Seed: inverse-variance weights repaired onto linear polytope
    diag_var = np.maximum(1e-6, np.diag(cov_matrix))
    inv_var = np.where(eligible_mask, 1.0 / diag_var, 0.0)
    w_seed = linear_repair(
        inv_var, eligible_mask, liquid_mask, class_indices, class_bounds, max_pos, liquidity_floor
    )
    if w_seed is None:
        return None, False, False, "Linear repair failed on initial seed"

    bounds = [(0.0, max_pos if eligible_mask[i] else 0.0) for i in range(n)]
    ones = np.ones(n, dtype=np.float64)
    lin_constraints: list[dict] = [
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: ones}
    ]
    for ac, (lo, hi) in class_bounds.items():
        idx = class_indices.get(ac, [])
        if idx:
            vec = np.zeros(n, dtype=np.float64)
            vec[idx] = 1.0
            lin_constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda w, v=vec, l=lo: float(v @ w) - l,
                    "jac": lambda w, v=vec: v,
                }
            )
            lin_constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda w, v=vec, h=hi: h - float(v @ w),
                    "jac": lambda w, v=vec: -v,
                }
            )
    liq_vec = np.where(liquid_mask & eligible_mask, 1.0, 0.0)
    if liquidity_floor > 0 and float(liq_vec.sum()) > 0:
        lin_constraints.append(
            {
                "type": "ineq",
                "fun": lambda w, v=liq_vec, lf=liquidity_floor: float(v @ w) - lf,
                "jac": lambda w, v=liq_vec: v,
            }
        )

    sigma_max_sq = sigma_max ** 2
    full_constraints = list(lin_constraints) + [
        {
            "type": "ineq",
            "fun": lambda w, sm2=sigma_max_sq: sm2 - float(w @ cov_matrix @ w),
            "jac": lambda w: -2.0 * (cov_matrix @ w),
        }
    ]

    # 1) Solve Mean-Variance portfolio with analytical gradient and Jacobian
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Values in x were outside bounds during a minimize step",
            category=RuntimeWarning,
        )
        res_opt = minimize(
            lambda w: float(w @ cov_matrix @ w) - risk_lambda * float(mu @ w),
            w_seed,
            jac=lambda w: 2.0 * (cov_matrix @ w) - risk_lambda * mu,
            method="SLSQP",
            bounds=bounds,
            constraints=full_constraints,
            options={"maxiter": 100, "ftol": 1e-8},
        )
    w_raw = res_opt.x if (res_opt.x is not None and np.all(np.isfinite(res_opt.x))) else w_seed
    w_lin = linear_repair(
        w_raw, eligible_mask, liquid_mask, class_indices, class_bounds, max_pos, liquidity_floor
    )
    if w_lin is None:
        w_lin = w_seed

    was_repaired = bool(np.max(np.abs(w_lin - w_raw)) > 1e-7)
    vol_lin = float(np.sqrt(max(0.0, float(w_lin @ cov_matrix @ w_lin))))

    w_final = w_lin
    if vol_lin > sigma_max:
        # 2) Solve Minimum-Variance portfolio only when needed for feasibility/repair
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Values in x were outside bounds during a minimize step",
                category=RuntimeWarning,
            )
            res_mv = minimize(
                lambda w: float(w @ cov_matrix @ w),
                w_seed,
                jac=lambda w: 2.0 * (cov_matrix @ w),
                method="SLSQP",
                bounds=bounds,
                constraints=lin_constraints,
                options={"maxiter": 100, "ftol": 1e-8},
            )
        w_mv_raw = res_mv.x if (res_mv.x is not None and np.all(np.isfinite(res_mv.x))) else w_seed
        w_mv = linear_repair(
            w_mv_raw, eligible_mask, liquid_mask, class_indices, class_bounds, max_pos, liquidity_floor
        )
        if w_mv is None:
            w_mv = w_seed
        vol_mv = float(np.sqrt(max(0.0, float(w_mv @ cov_matrix @ w_mv))))
        vol_seed = float(np.sqrt(max(0.0, float(w_seed @ cov_matrix @ w_seed))))
        if vol_seed < vol_mv:
            w_mv, vol_mv = w_seed, vol_seed

        if vol_mv > sigma_max + 1e-6:
            return None, False, False, f"Min achievable vol {vol_mv:.4f} > ceiling {sigma_max:.4f}"

        lo_b, hi_b = 0.0, 1.0
        for _ in range(40):
            mid = 0.5 * (lo_b + hi_b)
            cand = (1.0 - mid) * w_lin + mid * w_mv
            vol_cand = float(np.sqrt(max(0.0, float(cand @ cov_matrix @ cand))))
            if vol_cand <= sigma_max - 1e-7:
                hi_b = mid
            else:
                lo_b = mid
        w_final = (1.0 - hi_b) * w_lin + hi_b * w_mv
        was_repaired = True

    ok_all, ver_msg = verify_portfolio_constraints(
        w_final,
        eligible_mask,
        liquid_mask,
        class_indices,
        class_bounds,
        max_pos,
        liquidity_floor,
        cov_matrix,
        sigma_max,
    )
    if not ok_all:
        return None, False, was_repaired, ver_msg

    return w_final, True, was_repaired, "OK"


class OptimizationAgent(BaseAgent[OptimizationResult]):
    """Solves per-client constrained portfolio optimization with deterministic repair and fallback."""

    def __init__(self, assets: tuple[Asset, ...], timeout_sec: float = 5.0) -> None:
        super().__init__(name="OptimizationAgent", timeout_sec=timeout_sec)
        self.assets = assets
        self.asset_ids = tuple(a.asset_id for a in assets)
        self.class_indices: dict[AssetClass, list[int]] = {ac: [] for ac in AssetClass}
        for i, a in enumerate(assets):
            self.class_indices[a.asset_class].append(i)
        self.liquid_mask = np.array(
            [a.liquidity_tier == LiquidityTier.HIGH for a in assets], dtype=bool
        )

    def run(
        self,
        profile: ClientProfile,
        limits: RiskLimits,
        analysis: MarketAnalysisOutput,
        snapshot: MarketSnapshot,
        state: PortfolioState,
        valuation_prices: dict[str, int],
        de_risk: bool = False,
    ) -> OptimizationResult:
        n = len(self.assets)
        bad_ticks = snapshot.missing_assets | snapshot.stale_assets

        eligible_mask = np.ones(n, dtype=bool)
        for i, asset in enumerate(self.assets):
            if asset.asset_id in profile.excluded_assets:
                eligible_mask[i] = False
            elif asset.sector in profile.excluded_sectors:
                eligible_mask[i] = False
            elif profile.esg_only and not asset.esg_compliant:
                eligible_mask[i] = False
            elif limits.effective_class_bounds[asset.asset_class][1] <= 0.0:
                eligible_mask[i] = False

        # If an asset has a missing/stale tick today, avoid trading into it
        tradable_eligible = eligible_mask & np.array(
            [a.asset_id not in bad_ticks for a in self.assets], dtype=bool
        )

        sigma_max = limits.volatility_ceiling * (0.75 if de_risk else 1.0)
        class_bounds = dict(limits.effective_class_bounds)
        if de_risk:
            eq_lo, eq_hi = class_bounds[AssetClass.EQUITY]
            new_eq_hi = max(eq_lo, round(eq_hi * 0.70, 4))
            class_bounds[AssetClass.EQUITY] = (eq_lo, new_eq_hi)

        # Compute current NAV in integer paise
        nav_paise = state.cash_paise + sum(
            qty * valuation_prices[aid] for aid, qty in state.holdings.items() if qty > 0
        )

        w_opt, feasible, repaired, msg = optimize_and_repair(
            mu=analysis.expected_returns,
            cov_matrix=analysis.cov_matrix,
            risk_lambda=limits.risk_aversion_lambda,
            eligible_mask=tradable_eligible,
            liquid_mask=self.liquid_mask,
            class_indices=self.class_indices,
            class_bounds=class_bounds,
            max_pos=limits.max_single_position,
            liquidity_floor=limits.liquidity_floor,
            sigma_max=sigma_max,
        )
        if not feasible and de_risk:
            # Relax de-risk multiplier back to exact client limits before falling back
            w_opt, feasible, repaired, msg = optimize_and_repair(
                mu=analysis.expected_returns,
                cov_matrix=analysis.cov_matrix,
                risk_lambda=limits.risk_aversion_lambda * 0.5,
                eligible_mask=tradable_eligible,
                liquid_mask=self.liquid_mask,
                class_indices=self.class_indices,
                class_bounds=limits.effective_class_bounds,
                max_pos=limits.max_single_position,
                liquidity_floor=limits.liquidity_floor,
                sigma_max=limits.volatility_ceiling,
            )

        if not feasible or w_opt is None:
            # Safe fallback: de-risk any excluded/missing-free holdings into cash, or hold safely
            target_weights: dict[str, float] = {}
            target_quantities: dict[str, int] = {}
            for i, asset in enumerate(self.assets):
                aid = asset.asset_id
                cur_qty = state.holdings.get(aid, 0)
                if cur_qty > 0 and not eligible_mask[i] and aid not in bad_ticks:
                    target_quantities[aid] = 0
                else:
                    target_quantities[aid] = cur_qty
                target_weights[aid] = (
                    (target_quantities[aid] * valuation_prices[aid]) / nav_paise
                    if nav_paise > 0
                    else 0.0
                )
            return OptimizationResult(
                client_id=profile.client_id,
                day=snapshot.day,
                target_weights=target_weights,
                target_quantities=target_quantities,
                expected_return=0.0,
                expected_vol=0.0,
                repaired=repaired,
                feasible=False,
                fallback_action=f"HOLD_OR_DERISK ({msg})",
            )

        target_weights = {self.asset_ids[i]: float(w_opt[i]) for i in range(n)}
        # Account for conservative post-trade fee/slippage NAV drag when quantizing shares
        investable_nav = int(nav_paise * 0.997)
        target_quantities = quantize_weights_to_quantities(
            target_weights, investable_nav, valuation_prices
        )

        # Strictly ensure quantized holdings cannot breach position or class upper caps post-fees
        post_nav_floor = max(1, int(nav_paise * 0.996))
        for aid in self.asset_ids:
            price = valuation_prices.get(aid, 0)
            if price > 0 and target_quantities[aid] > 0:
                max_qty_pos = int((limits.max_single_position * post_nav_floor) // price)
                if target_quantities[aid] > max_qty_pos:
                    target_quantities[aid] = max(0, max_qty_pos)
        for ac, idx_list in self.class_indices.items():
            _, ac_hi = class_bounds[ac]
            max_class_paise = int(ac_hi * post_nav_floor)
            cur_class_paise = sum(
                target_quantities[self.asset_ids[i]] * valuation_prices[self.asset_ids[i]]
                for i in idx_list
            )
            while cur_class_paise > max_class_paise:
                trimmed = False
                for i in idx_list:
                    aid = self.asset_ids[i]
                    if target_quantities[aid] > 0:
                        target_quantities[aid] -= 1
                        cur_class_paise -= valuation_prices[aid]
                        trimmed = True
                        if cur_class_paise <= max_class_paise:
                            break
                if not trimmed:
                    break

        # Do not alter quantities of assets whose price is missing/stale today
        for i, aid in enumerate(self.asset_ids):
            if aid in bad_ticks:
                target_quantities[aid] = state.holdings.get(aid, 0)

        exp_ret = float(w_opt @ analysis.expected_returns)
        exp_vol = float(np.sqrt(max(0.0, float(w_opt @ analysis.cov_matrix @ w_opt))))

        return OptimizationResult(
            client_id=profile.client_id,
            day=snapshot.day,
            target_weights=target_weights,
            target_quantities=target_quantities,
            expected_return=exp_ret,
            expected_vol=exp_vol,
            repaired=repaired,
            feasible=True,
            fallback_action=None,
        )
