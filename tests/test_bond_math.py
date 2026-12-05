from datetime import date
from decimal import Decimal
from src.pricing.curves import NelsonSiegelCurve, price_bond_act365f, solve_ytm_from_clean_price


def test_par_bond_clean_price_equals_face_on_coupon_date() -> None:
    res = price_bond_act365f(
        face_value=Decimal("100"),
        coupon_rate_pct=Decimal("8.00"),
        ytm_pct=8.0,
        settlement_date=date(2026, 12, 5),
        maturity_date=date(2029, 12, 5),
        frequency=2,
    )
    assert res["accrued_interest"] == Decimal("0.0000")
    assert abs(res["clean_price"] - Decimal("100.0000")) <= Decimal("0.0500")
    assert res["dirty_price"] == res["clean_price"] + res["accrued_interest"]


def test_dirty_equals_clean_plus_accrued_mid_period() -> None:
    res = price_bond_act365f(
        face_value=Decimal("100"),
        coupon_rate_pct=Decimal("9.25"),
        ytm_pct=8.60,
        settlement_date=date(2026, 12, 5),
        maturity_date=date(2031, 9, 15),
        frequency=2,
    )
    assert res["accrued_interest"] > Decimal("0")
    assert res["dirty_price"] == res["clean_price"] + res["accrued_interest"]


def test_ytm_solver_round_trip_parity() -> None:
    s_date = date(2026, 12, 5)
    m_date = date(2030, 6, 15)
    target_ytm = 9.45
    priced = price_bond_act365f(
        face_value=Decimal("100"),
        coupon_rate_pct=Decimal("8.75"),
        ytm_pct=target_ytm,
        settlement_date=s_date,
        maturity_date=m_date,
        frequency=2,
    )
    recovered_ytm = solve_ytm_from_clean_price(
        target_clean_price=float(priced["clean_price"]),
        face_value=Decimal("100"),
        coupon_rate_pct=Decimal("8.75"),
        settlement_date=s_date,
        maturity_date=m_date,
        frequency=2,
    )
    assert abs(recovered_ytm - target_ytm) < 1e-4


def test_nelson_siegel_curve_continuity_near_zero() -> None:
    curve = NelsonSiegelCurve()
    y_zero = curve.zero_yield_pct(0.0)
    y_tiny = curve.zero_yield_pct(1e-5)
    assert abs(y_zero - y_tiny) < 1e-4