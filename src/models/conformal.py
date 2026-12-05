from __future__ import annotations

from datetime import date
from decimal import Decimal
import numpy as np
import pandas as pd
from src.models.spread_estimator import MonotonicQuantileSpreadModel
from src.pricing.curves import NelsonSiegelCurve, price_bond_act365f


class NormalizedConformalCalibrator:
    def __init__(
        self,
        base_model: MonotonicQuantileSpreadModel,
        alpha: float = 0.10,
        min_spread_pct: float = 0.04,
    ) -> None:
        self.base_model = base_model
        self.alpha = alpha
        self.min_spread_pct = min_spread_pct
        self.q_hat: float = 0.0
        self.is_calibrated: bool = False

    def calibrate(self, cal_df: pd.DataFrame, target_col: str = "true_spread_pct") -> float:
        q_low, _, q_high = self.base_model.predict_quantiles(cal_df)
        y_true = cal_df[target_col].to_numpy(dtype=float)

        scale = np.maximum(q_high - q_low, 0.05)
        scores = np.maximum(q_low - y_true, y_true - q_high) / scale

        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.q_hat = float(np.quantile(scores, level, method="higher"))
        self.is_calibrated = True
        return self.q_hat

    def predict(
        self,
        df: pd.DataFrame,
        curve: NelsonSiegelCurve | None = None,
    ) -> pd.DataFrame:
        if not self.is_calibrated:
            raise RuntimeError("Calibrator must be fitted on calibration split before inference.")

        q_low, q_mid, q_high = self.base_model.predict_quantiles(df)
        scale = np.maximum(q_high - q_low, 0.05)

        staleness = df["days_since_last_trade"].to_numpy(dtype=float)
        staleness_floor_pct = 0.04 + 0.0045 * staleness

        margin = self.q_hat * scale
        raw_low = q_low - margin
        raw_high = q_high + margin

        center = 0.5 * (raw_low + raw_high)
        base_half_width = 0.5 * (raw_high - raw_low) + 0.0020 * staleness
        half_width = np.maximum(base_half_width, 0.5 * staleness_floor_pct)

        spread_low = np.maximum(self.min_spread_pct, center - half_width)
        spread_high = np.maximum(spread_low + staleness_floor_pct, center + half_width)
        spread_mid = np.clip(q_mid, spread_low, spread_high)

        if "rf_yield_pct" in df.columns and curve is None:
            rf = df["rf_yield_pct"].to_numpy(dtype=float)
        else:
            active_curve = curve or NelsonSiegelCurve()
            rf = np.array([active_curve.zero_yield_pct(t) for t in df["residual_tenor_years"]])

        ytm_low = rf + spread_low
        ytm_mid = rf + spread_mid
        ytm_high = rf + spread_high

        clean_low = np.zeros(len(df), dtype=float)
        clean_mid = np.zeros(len(df), dtype=float)
        clean_high = np.zeros(len(df), dtype=float)
        dirty_mid = np.zeros(len(df), dtype=float)
        mod_dur = np.zeros(len(df), dtype=float)

        for idx, row in enumerate(df.itertuples(index=False)):
            fv = Decimal(str(getattr(row, "face_value", 100.0)))
            cpn = Decimal(str(row.coupon_rate_pct))
            freq = int(getattr(row, "coupon_frequency", 2))
            s_date = date.fromisoformat(str(getattr(row, "settlement_date", "2026-12-05")))
            m_date = date.fromisoformat(str(row.maturity_date))

            p_high_yield = price_bond_act365f(fv, cpn, float(ytm_high[idx]), s_date, m_date, freq)
            p_mid_yield = price_bond_act365f(fv, cpn, float(ytm_mid[idx]), s_date, m_date, freq)
            p_low_yield = price_bond_act365f(fv, cpn, float(ytm_low[idx]), s_date, m_date, freq)

            c_low = float(p_high_yield["clean_price"])
            c_mid = float(p_mid_yield["clean_price"])
            c_high = float(p_low_yield["clean_price"])

            clean_low[idx] = min(c_low, c_mid)
            clean_high[idx] = max(c_high, c_mid)
            clean_mid[idx] = float(np.clip(c_mid, clean_low[idx], clean_high[idx]))
            dirty_mid[idx] = float(p_mid_yield["dirty_price"])
            mod_dur[idx] = float(p_mid_yield["modified_duration"])

        result = df.copy()
        result["rf_yield_pct"] = np.round(rf, 4)
        result["pred_spread_low_pct"] = np.round(spread_low, 4)
        result["pred_spread_pct"] = np.round(spread_mid, 4)
        result["pred_spread_high_pct"] = np.round(spread_high, 4)
        result["pred_ytm_low_pct"] = np.round(ytm_low, 4)
        result["pred_ytm_pct"] = np.round(ytm_mid, 4)
        result["pred_ytm_high_pct"] = np.round(ytm_high, 4)
        result["pred_clean_price_low"] = np.round(clean_low, 4)
        result["pred_clean_price"] = np.round(clean_mid, 4)
        result["pred_clean_price_high"] = np.round(clean_high, 4)
        result["pred_dirty_price"] = np.round(dirty_mid, 4)
        result["modified_duration"] = mod_dur
        result["price_width_bps"] = np.round(
            ((clean_high - clean_low) / np.maximum(clean_mid, 1e-6)) * 10000.0, 2
        )
        return result