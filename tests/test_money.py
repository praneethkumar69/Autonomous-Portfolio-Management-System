"""Tests for integer-paise monetary arithmetic."""

from decimal import Decimal
import pytest

from src.money import (
    apply_slippage,
    bps_fee,
    compute_portfolio_value,
    compute_position_value,
    format_inr,
    paise_to_rupees,
    quantize_weights_to_quantities,
    rupees_to_paise,
)


def test_rupees_to_paise_exactness():
    assert rupees_to_paise("123.45") == 12345
    assert rupees_to_paise(100) == 10000
    assert rupees_to_paise(Decimal("0.015")) == 2
    assert paise_to_rupees(12345) == 123.45
    assert format_inr(123456) == "₹1,234.56"
    assert format_inr(-500) == "-₹5.00"


def test_no_float_or_bool_for_integer_paise():
    with pytest.raises(TypeError):
        compute_position_value(10, 100.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compute_position_value(True, 100)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        bps_fee(100.0, 10.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_portfolio_value(-1, {}, {})


def test_fee_and_slippage_conservation():
    assert bps_fee(0, 10.0) == 0
    assert bps_fee(10_000, 10.0) == 10
    assert bps_fee(50, 10.0) == 1  # minimum 1 paisa for non-zero trade

    assert apply_slippage(10_000, 5.0, is_buy=True) == 10_005
    assert apply_slippage(10_000, 5.0, is_buy=False) == 9_995
    assert apply_slippage(100, 5.0, is_buy=True) == 101  # ceiling
    assert apply_slippage(100, 5.0, is_buy=False) == 99  # floor


def test_quantize_weights_floor_never_exceeds_nav():
    weights = {"A": 0.4, "B": 0.6}
    prices = {"A": 33_300, "B": 17_700}
    nav = 10_000_000
    qtys = quantize_weights_to_quantities(weights, nav, prices)
    total = sum(qtys[k] * prices[k] for k in weights)
    assert total <= nav
    assert all(isinstance(q, int) and q >= 0 for q in qtys.values())
