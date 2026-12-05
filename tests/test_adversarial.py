from datetime import date, timedelta
import pandas as pd
from src.data.market_simulator import engineer_features, generate_bond_panel
from src.invariants.verifier import apply_wealth_policy, load_policy, verify_batch_invariants
from src.models.conformal import NormalizedConformalCalibrator
from src.models.spread_estimator import MonotonicQuantileSpreadModel


def test_adversarial_extreme_staleness_and_odd_lot_triggers_illiquid_hold() -> None:
    train_df, _ = generate_bond_panel(n_samples=2000, seed=7, regime="normal")
    cal_df, _ = generate_bond_panel(n_samples=800, seed=8, regime="normal")
    model = MonotonicQuantileSpreadModel(alpha=0.10, random_state=7).fit(train_df)
    calibrator = NormalizedConformalCalibrator(base_model=model, alpha=0.10)
    calibrator.calibrate(cal_df)
    policy = load_policy()

    s_date = date(2026, 12, 5)
    adversarial_df = pd.DataFrame(
        [
            {
                "isin": "INEADV0001",
                "rating": "BBB-",
                "sector": "REAL_ESTATE",
                "residual_tenor_years": 9.5,
                "days_since_last_trade": 365,
                "lot_size_lakhs": 0.10,
                "trailing_30d_volume_cr": 0.0,
                "issuer_debt_to_equity": 8.0,
                "coupon_rate_pct": 11.50,
                "settlement_date": s_date.isoformat(),
                "maturity_date": (s_date + timedelta(days=3467)).isoformat(),
            },
            {
                "isin": "INELIQ0002",
                "rating": "AAA",
                "sector": "PSU_INFRA",
                "residual_tenor_years": 2.0,
                "days_since_last_trade": 1,
                "lot_size_lakhs": 250.0,
                "trailing_30d_volume_cr": 180.0,
                "issuer_debt_to_equity": 0.6,
                "coupon_rate_pct": 7.45,
                "settlement_date": s_date.isoformat(),
                "maturity_date": (s_date + timedelta(days=730)).isoformat(),
            },
        ]
    )
    preds = apply_wealth_policy(calibrator.predict(engineer_features(adversarial_df)), policy)
    verify_batch_invariants(preds, calibrator)

    assert preds.loc[0, "execution_confidence_tier"] == "ILLIQUID_HOLD"
    assert preds.loc[0, "price_width_bps"] > preds.loc[1, "price_width_bps"] * 3.0
    assert preds.loc[1, "execution_confidence_tier"] == "AUTO_QUOTE"