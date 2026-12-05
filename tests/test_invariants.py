from datetime import date, timedelta
from hypothesis import given, settings, strategies as st
import pandas as pd
import pytest
from src.data.market_simulator import RATINGS, SECTORS, engineer_features, generate_bond_panel
from src.invariants.verifier import verify_batch_invariants
from src.models.conformal import NormalizedConformalCalibrator
from src.models.spread_estimator import MonotonicQuantileSpreadModel


@pytest.fixture(scope="module")
def fitted_calibrator() -> NormalizedConformalCalibrator:
    train_df, _ = generate_bond_panel(n_samples=4000, seed=11, regime="normal")
    cal_df, _ = generate_bond_panel(n_samples=1500, seed=22, regime="normal")
    model = MonotonicQuantileSpreadModel(alpha=0.10, random_state=11).fit(train_df)
    calibrator = NormalizedConformalCalibrator(base_model=model, alpha=0.10)
    calibrator.calibrate(cal_df)
    return calibrator


def test_invariant_conformal_coverage_and_monotonicity(
    fitted_calibrator: NormalizedConformalCalibrator,
) -> None:
    test_df, curve = generate_bond_panel(n_samples=1000, seed=33, regime="normal")
    preds = fitted_calibrator.predict(test_df, curve=curve)
    status = verify_batch_invariants(preds, fitted_calibrator, min_coverage=0.885)
    assert status["bracket_integrity_passed"] is True
    assert status["rating_monotonicity_passed"] is True
    assert status["staleness_uncertainty_passed"] is True
    assert status["empirical_coverage"] >= 0.885


@given(
    rating=st.sampled_from(RATINGS),
    sector=st.sampled_from(SECTORS),
    tenor=st.floats(min_value=0.3, max_value=14.0),
    days_stale=st.integers(min_value=0, max_value=365),
    lot_size=st.floats(min_value=0.1, max_value=1000.0),
    vol_30d=st.floats(min_value=0.0, max_value=500.0),
    debt_eq=st.floats(min_value=0.1, max_value=10.0),
    coupon=st.floats(min_value=4.0, max_value=16.0),
)
@settings(max_examples=60, deadline=None)
def test_property_bracket_and_positive_spread_invariants(
    fitted_calibrator: NormalizedConformalCalibrator,
    rating: str,
    sector: str,
    tenor: float,
    days_stale: int,
    lot_size: float,
    vol_30d: float,
    debt_eq: float,
    coupon: float,
) -> None:
    s_date = date(2026, 12, 5)
    m_date = s_date + timedelta(days=max(45, int(round(tenor * 365))))
    row = pd.DataFrame(
        [
            {
                "isin": "INE999999X01",
                "rating": rating,
                "sector": sector,
                "residual_tenor_years": tenor,
                "days_since_last_trade": days_stale,
                "lot_size_lakhs": lot_size,
                "trailing_30d_volume_cr": vol_30d,
                "issuer_debt_to_equity": debt_eq,
                "coupon_rate_pct": coupon,
                "settlement_date": s_date.isoformat(),
                "maturity_date": m_date.isoformat(),
            }
        ]
    )
    pred = fitted_calibrator.predict(engineer_features(row))
    r = pred.iloc[0]
    assert 0.0 < r["pred_clean_price_low"] <= r["pred_clean_price"] <= r["pred_clean_price_high"]
    assert r["rf_yield_pct"] < r["pred_ytm_low_pct"] <= r["pred_ytm_pct"] <= r["pred_ytm_high_pct"]