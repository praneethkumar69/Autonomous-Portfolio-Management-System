"""Integer-paise monetary arithmetic (no floating-point accumulation errors)."""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP

PAISE_PER_RUPEE = 100
_BPS_DIVISOR = Decimal("10000")


def _require_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def rupees_to_paise(amount: int | float | str | Decimal) -> int:
    """Convert an INR amount to exact integer paise via Decimal rounding."""
    if isinstance(amount, bool):
        raise TypeError("amount cannot be bool")
    dec = amount if isinstance(amount, Decimal) else Decimal(str(amount))
    return int((dec * PAISE_PER_RUPEE).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def paise_to_rupees(paise: int) -> float:
    """Convert integer paise to float rupees for reporting/display only."""
    _require_int(paise, "paise")
    return paise / PAISE_PER_RUPEE


def format_inr(paise: int) -> str:
    """Format integer paise as an INR string."""
    _require_int(paise, "paise")
    sign = "-" if paise < 0 else ""
    abs_p = abs(paise)
    rupees, rem = divmod(abs_p, PAISE_PER_RUPEE)
    return f"{sign}₹{rupees:,}.{rem:02d}"


def bps_fee(gross_paise: int, bps: float) -> int:
    """Compute transaction fee in integer paise from gross notional and basis points."""
    _require_int(gross_paise, "gross_paise")
    if gross_paise < 0:
        raise ValueError("gross_paise must be non-negative")
    if bps < 0:
        raise ValueError("bps must be non-negative")
    if gross_paise == 0 or bps == 0:
        return 0
    raw = (Decimal(gross_paise) * Decimal(str(bps))) / _BPS_DIVISOR
    fee = int(raw.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return max(1, fee)


def apply_slippage(price_paise: int, slippage_bps: float, is_buy: bool) -> int:
    """Apply conservative adverse slippage in integer paise."""
    _require_int(price_paise, "price_paise")
    if price_paise <= 0:
        raise ValueError("price_paise must be positive")
    if slippage_bps < 0:
        raise ValueError("slippage_bps must be non-negative")
    if slippage_bps == 0:
        return price_paise
    frac = Decimal(str(slippage_bps)) / _BPS_DIVISOR
    if is_buy:
        adjusted = Decimal(price_paise) * (Decimal("1") + frac)
        return int(adjusted.to_integral_value(rounding=ROUND_CEILING))
    adjusted = Decimal(price_paise) * (Decimal("1") - frac)
    return max(1, int(adjusted.to_integral_value(rounding=ROUND_FLOOR)))


def compute_position_value(qty: int, price_paise: int) -> int:
    """Compute exact integer-paise value of a single non-negative position."""
    _require_int(qty, "qty")
    _require_int(price_paise, "price_paise")
    if qty < 0:
        raise ValueError("qty cannot be negative")
    if price_paise <= 0:
        raise ValueError("price_paise must be positive")
    return qty * price_paise


def compute_portfolio_value(
    cash_paise: int,
    holdings: dict[str, int],
    prices_paise: dict[str, int],
) -> int:
    """Compute total portfolio value in integer paise: cash + sum(qty * price)."""
    _require_int(cash_paise, "cash_paise")
    if cash_paise < 0:
        raise ValueError("cash_paise cannot be negative")
    total = cash_paise
    for asset_id, qty in holdings.items():
        if qty == 0:
            continue
        if asset_id not in prices_paise:
            raise KeyError(f"Missing price for held asset {asset_id}")
        total += compute_position_value(qty, prices_paise[asset_id])
    return total


def quantize_weights_to_quantities(
    weights: dict[str, float],
    nav_paise: int,
    prices_paise: dict[str, int],
) -> dict[str, int]:
    """Quantize target portfolio weights into integer share quantities (floor)."""
    _require_int(nav_paise, "nav_paise")
    if nav_paise < 0:
        raise ValueError("nav_paise cannot be negative")
    quantities: dict[str, int] = {}
    for asset_id, weight in weights.items():
        if weight <= 0.0:
            quantities[asset_id] = 0
            continue
        price = prices_paise.get(asset_id, 0)
        if price <= 0:
            quantities[asset_id] = 0
            continue
        target_paise = int(
            (Decimal(nav_paise) * Decimal(str(weight))).to_integral_value(
                rounding=ROUND_FLOOR
            )
        )
        quantities[asset_id] = max(0, target_paise // price)
    return quantities
