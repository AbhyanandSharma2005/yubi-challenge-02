from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from src.pricing.curves import NelsonSiegelCurve


RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-"]
RATING_TO_ORD = {r: idx for idx, r in enumerate(RATINGS)}

SECTORS = ["PSU_INFRA", "BANKING", "NBFC_PRIME", "NBFC_MID", "CORPORATE_MFG", "REAL_ESTATE"]
SECTOR_TO_CODE = {s: idx for idx, s in enumerate(SECTORS)}
SECTOR_BASE_BPS = {
    "PSU_INFRA": 12.0,
    "BANKING": 18.0,
    "NBFC_PRIME": 45.0,
    "NBFC_MID": 95.0,
    "CORPORATE_MFG": 55.0,
    "REAL_ESTATE": 145.0,
}

FEATURE_COLUMNS = [
    "rating_ordinal",
    "days_since_last_trade",
    "log_lot_size",
    "log_volume_30d",
    "issuer_debt_to_equity",
    "residual_tenor_years",
    "coupon_rate_pct",
    "sector_code",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "rating_ordinal" not in out.columns:
        out["rating_ordinal"] = out["rating"].map(RATING_TO_ORD).fillna(9).astype(float)
    if "sector_code" not in out.columns:
        out["sector_code"] = out["sector"].map(SECTOR_TO_CODE).fillna(4).astype(float)
    out["log_lot_size"] = np.log1p(np.clip(out["lot_size_lakhs"].astype(float), 0.01, None))
    out["log_volume_30d"] = np.log1p(np.clip(out["trailing_30d_volume_cr"].astype(float), 0.0, None))
    return out


def generate_bond_panel(
    n_samples: int,
    seed: int = 42,
    regime: str = "normal",
    settlement_date: date = date(2026, 12, 5),
) -> tuple[pd.DataFrame, NelsonSiegelCurve]:
    rng = np.random.default_rng(seed)
    curve = NelsonSiegelCurve()

    rate_shock_bps = 0.0
    nbfc_shock_bps = 0.0
    staleness_multiplier = 1.0

    if regime == "rbi_rate_hike_150bps":
        curve = curve.shock(parallel_bps=150.0, slope_bps=35.0)
        rate_shock_bps = 15.0
    elif regime == "nbfc_credit_widening":
        nbfc_shock_bps = 110.0
    elif regime == "liquidity_freeze_90d_stale":
        staleness_multiplier = 2.4
        rate_shock_bps = 35.0
    elif regime != "normal":
        raise ValueError(f"Unsupported regime: {regime}")

    rating_probs = np.array([0.18, 0.14, 0.15, 0.12, 0.10, 0.09, 0.07, 0.06, 0.05, 0.04])
    rating_ords = rng.choice(len(RATINGS), size=n_samples, p=rating_probs)
    ratings = [RATINGS[i] for i in rating_ords]

    sector_codes = rng.choice(len(SECTORS), size=n_samples, p=[0.20, 0.18, 0.22, 0.14, 0.18, 0.08])
    sectors = [SECTORS[i] for i in sector_codes]

    tenors = np.round(rng.uniform(0.5, 12.0, size=n_samples), 3)
    base_days_stale = rng.exponential(scale=28.0, size=n_samples) * staleness_multiplier
    days_stale = np.clip(np.round(base_days_stale), 0, 365).astype(int)

    lot_sizes = np.round(np.exp(rng.uniform(np.log(0.1), np.log(500.0), size=n_samples)), 2)
    vol_30d = np.round(
        np.clip(rng.gamma(shape=1.8, scale=18.0, size=n_samples) / (1.0 + days_stale / 25.0), 0.0, 500.0),
        2,
    )
    debt_to_equity = np.round(
        np.clip(0.8 + 0.35 * rating_ords + rng.normal(0.0, 0.45, size=n_samples), 0.2, 8.5),
        2,
    )

    rf_yields = np.array([curve.zero_yield_pct(t) for t in tenors])
    sector_bps = np.array([SECTOR_BASE_BPS[s] + (nbfc_shock_bps if "NBFC" in s else 0.0) for s in sectors])

    credit_bps = 22.0 + 24.5 * (rating_ords ** 1.28) + 4.2 * tenors * (1.0 + 0.12 * rating_ords)
    leverage_bps = 11.0 * np.maximum(debt_to_equity - 1.0, 0.0)
    odd_lot_bps = 32.0 / (1.0 + np.log1p(lot_sizes))
    staleness_bps = 0.42 * days_stale + 0.0012 * (days_stale ** 2)
    volume_discount_bps = -8.5 * np.log1p(vol_30d)

    true_spread_bps = np.maximum(
        8.0,
        credit_bps + sector_bps + leverage_bps + odd_lot_bps + staleness_bps + volume_discount_bps + rate_shock_bps,
    )

    heteroscedastic_sigma_bps = (
        6.0
        + 0.24 * days_stale
        + 3.2 * rating_ords
        + 12.0 / (1.0 + np.log1p(lot_sizes))
    )
    noise_bps = rng.normal(0.0, heteroscedastic_sigma_bps)
    observed_spread_bps = np.maximum(4.0, true_spread_bps + noise_bps)
    observed_spread_pct = observed_spread_bps / 100.0

    coupon_rates = np.round(rf_yields + (true_spread_bps / 100.0) + rng.normal(0.0, 0.15, size=n_samples), 2)
    maturity_dates = [
        (settlement_date + timedelta(days=max(30, int(round(t * 365))))).isoformat()
        for t in tenors
    ]

    df = pd.DataFrame(
        {
            "isin": [f"INE{100000 + i:06d}A01" for i in range(n_samples)],
            "rating": ratings,
            "rating_ordinal": rating_ords.astype(float),
            "sector": sectors,
            "sector_code": sector_codes.astype(float),
            "residual_tenor_years": tenors,
            "days_since_last_trade": days_stale,
            "lot_size_lakhs": lot_sizes,
            "trailing_30d_volume_cr": vol_30d,
            "issuer_debt_to_equity": debt_to_equity,
            "coupon_rate_pct": coupon_rates,
            "face_value": 100.0,
            "coupon_frequency": 2,
            "settlement_date": settlement_date.isoformat(),
            "maturity_date": maturity_dates,
            "rf_yield_pct": np.round(rf_yields, 4),
            "true_spread_pct": np.round(observed_spread_pct, 4),
            "true_ytm_pct": np.round(rf_yields + observed_spread_pct, 4),
        }
    )
    return engineer_features(df), curve


def load_external_csv(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {
        "isin",
        "rating",
        "sector",
        "residual_tenor_years",
        "days_since_last_trade",
        "lot_size_lakhs",
        "trailing_30d_volume_cr",
        "issuer_debt_to_equity",
        "coupon_rate_pct",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing required columns: {sorted(missing)}")
    return engineer_features(df)