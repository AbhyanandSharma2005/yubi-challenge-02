from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from src.data.market_simulator import RATINGS, engineer_features
from src.models.conformal import NormalizedConformalCalibrator


class InvariantViolationError(AssertionError):
    pass


def load_policy(policy_path: str | Path = "policies/yubi_wealth_policy.yaml") -> dict:
    with open(policy_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def apply_wealth_policy(df: pd.DataFrame, policy: dict) -> pd.DataFrame:
    out = df.copy()
    tiers_cfg = policy["execution_confidence_tiers"]
    auto_cfg = tiers_cfg["auto_quote"]
    desk_cfg = tiers_cfg["desk_review"]

    tiers: list[str] = []
    suitability: list[str] = []

    for row in out.itertuples(index=False):
        width_bps = float(row.price_width_bps)
        stale = int(row.days_since_last_trade)
        rating = str(row.rating)
        rating_ord = float(row.rating_ordinal)
        tenor = float(row.residual_tenor_years)

        if (
            width_bps <= auto_cfg["max_price_width_bps"]
            and stale <= auto_cfg["max_days_stale"]
            and rating in auto_cfg["eligible_ratings"]
        ):
            tier = "AUTO_QUOTE"
        elif (
            width_bps <= desk_cfg["max_price_width_bps"]
            and stale <= desk_cfg["max_days_stale"]
            and rating in desk_cfg["eligible_ratings"]
        ):
            tier = "DESK_REVIEW"
        else:
            tier = "ILLIQUID_HOLD"
        tiers.append(tier)

        if rating_ord <= 2 and tenor <= 5.0 and tier == "AUTO_QUOTE":
            suit = "CONSERVATIVE"
        elif rating_ord <= 5 and tenor <= 10.0 and tier in ("AUTO_QUOTE", "DESK_REVIEW"):
            suit = "MODERATE"
        else:
            suit = "YIELD_SEEKING"
        suitability.append(suit)

    out["execution_confidence_tier"] = tiers
    out["sebi_obpp_suitability"] = suitability
    return out


def verify_batch_invariants(
    pred_df: pd.DataFrame,
    calibrator: NormalizedConformalCalibrator,
    min_coverage: float = 0.885,
) -> dict[str, bool | float]:
    p_low = pred_df["pred_clean_price_low"].to_numpy()
    p_mid = pred_df["pred_clean_price"].to_numpy()
    p_high = pred_df["pred_clean_price_high"].to_numpy()

    y_rf = pred_df["rf_yield_pct"].to_numpy()
    y_low = pred_df["pred_ytm_low_pct"].to_numpy()
    y_mid = pred_df["pred_ytm_pct"].to_numpy()
    y_high = pred_df["pred_ytm_high_pct"].to_numpy()

    if not np.all((p_low > 0.0) & (p_low <= p_mid + 1e-6) & (p_mid <= p_high + 1e-6)):
        raise InvariantViolationError("Price bracket invariant violated: P_low <= P_mid <= P_high failed.")

    if not np.all((y_rf < y_low) & (y_low <= y_mid + 1e-6) & (y_mid <= y_high + 1e-6)):
        raise InvariantViolationError("Yield & positive credit spread invariant violated.")

    base_probe = pd.DataFrame(
        [
            {
                "isin": f"PROBE_{r}",
                "rating": r,
                "sector": "CORPORATE_MFG",
                "residual_tenor_years": 4.0,
                "days_since_last_trade": 20,
                "lot_size_lakhs": 25.0,
                "trailing_30d_volume_cr": 15.0,
                "issuer_debt_to_equity": 1.6,
                "coupon_rate_pct": 8.25,
                "settlement_date": "2026-12-05",
                "maturity_date": "2030-12-05",
            }
            for r in ["AAA", "AA", "A", "BBB"]
        ]
    )
    probe_rated = calibrator.predict(engineer_features(base_probe))
    spreads = probe_rated["pred_spread_pct"].to_numpy()
    if not np.all(np.diff(spreads) >= -1e-6):
        raise InvariantViolationError(f"Credit rating monotonicity violated: {spreads}")

    stale_probe = pd.DataFrame(
        [
            {
                "isin": f"STALE_{d}",
                "rating": "AA",
                "sector": "NBFC_PRIME",
                "residual_tenor_years": 3.5,
                "days_since_last_trade": d,
                "lot_size_lakhs": 10.0,
                "trailing_30d_volume_cr": 10.0,
                "issuer_debt_to_equity": 2.1,
                "coupon_rate_pct": 8.50,
                "settlement_date": "2026-12-05",
                "maturity_date": "2030-06-05",
            }
            for d in [1, 30, 90, 180]
        ]
    )
    probe_stale = calibrator.predict(engineer_features(stale_probe))
    widths = (probe_stale["pred_ytm_high_pct"] - probe_stale["pred_ytm_low_pct"]).to_numpy()
    if not np.all(np.diff(widths) > 0.0):
        raise InvariantViolationError(f"Staleness uncertainty expansion violated: {widths}")

    coverage = float("nan")
    if "true_ytm_pct" in pred_df.columns and len(pred_df) >= 250:
        y_true = pred_df["true_ytm_pct"].to_numpy()
        covered = (y_true >= y_low) & (y_true <= y_high)
        coverage = float(np.mean(covered))
        if coverage < min_coverage:
            raise InvariantViolationError(
                f"Empirical conformal coverage {coverage:.4f} below threshold {min_coverage:.4f}."
            )

    return {
        "bracket_integrity_passed": True,
        "positive_spread_passed": True,
        "rating_monotonicity_passed": True,
        "staleness_uncertainty_passed": True,
        "empirical_coverage": round(coverage, 4) if not np.isnan(coverage) else None,
    }