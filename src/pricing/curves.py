from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN
import math
from scipy.optimize import brentq


CENT = Decimal("0.0001")
HUNDRED = Decimal("100")


def quantize_price(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_EVEN)


@dataclass(frozen=True)
class NelsonSiegelCurve:
    beta0: float = 6.95
    beta1: float = -0.55
    beta2: float = 0.45
    tau: float = 2.25

    def zero_yield_pct(self, tenor_years: float) -> float:
        t = max(float(tenor_years), 1e-6)
        x = t / self.tau
        factor1 = (1.0 - math.exp(-x)) / x
        factor2 = factor1 - math.exp(-x)
        return self.beta0 + self.beta1 * factor1 + self.beta2 * factor2

    def shock(self, parallel_bps: float = 0.0, slope_bps: float = 0.0) -> "NelsonSiegelCurve":
        return NelsonSiegelCurve(
            beta0=self.beta0 + parallel_bps / 100.0,
            beta1=self.beta1 + slope_bps / 100.0,
            beta2=self.beta2,
            tau=self.tau,
        )


def _subtract_months(d: date, months: int) -> date:
    year = d.year + (d.month - 1 - months) // 12
    month = (d.month - 1 - months) % 12 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def generate_coupon_schedule(
    settlement_date: date,
    maturity_date: date,
    frequency: int = 2,
) -> tuple[date, list[date]]:
    if maturity_date <= settlement_date:
        raise ValueError("Maturity date must be strictly after settlement date.")
    if frequency not in (1, 2, 4):
        raise ValueError("Coupon frequency must be 1, 2, or 4.")

    months_step = 12 // frequency
    schedule: list[date] = []
    step_idx = 0
    cursor = maturity_date
    while cursor > settlement_date:
        schedule.append(cursor)
        step_idx += 1
        cursor = _subtract_months(maturity_date, step_idx * months_step)
    last_coupon = cursor
    schedule.reverse()
    return last_coupon, schedule


def price_bond_act365f(
    face_value: Decimal,
    coupon_rate_pct: Decimal,
    ytm_pct: float,
    settlement_date: date,
    maturity_date: date,
    frequency: int = 2,
) -> dict[str, Decimal | float]:
    last_coupon, future_dates = generate_coupon_schedule(
        settlement_date, maturity_date, frequency
    )
    accrued_days = Decimal((settlement_date - last_coupon).days)
    annual_coupon = face_value * (coupon_rate_pct / HUNDRED)
    accrued_interest = annual_coupon * (accrued_days / Decimal("365"))

    y = float(ytm_pct) / 100.0
    freq_f = float(frequency)
    period_coupon = float(annual_coupon) / freq_f
    fv = float(face_value)

    dirty_val = 0.0
    mod_dur_num = 0.0
    for idx, cf_date in enumerate(future_dates):
        t_years = max((cf_date - settlement_date).days / 365.0, 1e-6)
        cf = period_coupon + (fv if idx == len(future_dates) - 1 else 0.0)
        df = (1.0 + y / freq_f) ** (-freq_f * t_years)
        pv = cf * df
        dirty_val += pv
        mod_dur_num += t_years * pv

    dirty_dec = quantize_price(Decimal(str(dirty_val)))
    accrued_dec = quantize_price(accrued_interest)
    clean_dec = quantize_price(dirty_dec - accrued_dec)
    mod_duration = (mod_dur_num / max(dirty_val, 1e-9)) / (1.0 + y / freq_f)

    return {
        "dirty_price": dirty_dec,
        "clean_price": clean_dec,
        "accrued_interest": accrued_dec,
        "modified_duration": round(mod_duration, 6),
    }


def solve_ytm_from_clean_price(
    target_clean_price: float,
    face_value: Decimal,
    coupon_rate_pct: Decimal,
    settlement_date: date,
    maturity_date: date,
    frequency: int = 2,
) -> float:
    def objective(ytm_candidate: float) -> float:
        res = price_bond_act365f(
            face_value=face_value,
            coupon_rate_pct=coupon_rate_pct,
            ytm_pct=ytm_candidate,
            settlement_date=settlement_date,
            maturity_date=maturity_date,
            frequency=frequency,
        )
        return float(res["clean_price"]) - target_clean_price

    return float(brentq(objective, -2.0, 45.0, xtol=1e-7))