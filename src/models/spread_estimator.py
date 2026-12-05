from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from src.data.market_simulator import FEATURE_COLUMNS


MONOTONIC_CONSTRAINTS = [
    1,   # rating_ordinal: worse credit rating -> higher spread
    1,   # days_since_last_trade: staler quote -> higher spread
    -1,  # log_lot_size: larger institutional lot -> tighter spread
    -1,  # log_volume_30d: higher 30d liquidity -> tighter spread
    1,   # issuer_debt_to_equity: higher leverage -> higher spread
    0,   # residual_tenor_years
    0,   # coupon_rate_pct
    0,   # sector_code
]


class MonotonicQuantileSpreadModel:
    def __init__(self, alpha: float = 0.10, random_state: int = 42) -> None:
        self.alpha = alpha
        self.random_state = random_state
        self.q_low_val = alpha / 2.0
        self.q_high_val = 1.0 - (alpha / 2.0)

        self.model_low = self._build_estimator(self.q_low_val)
        self.model_mid = self._build_estimator(0.50)
        self.model_high = self._build_estimator(self.q_high_val)

    def _build_estimator(self, quantile: float) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            max_iter=220,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=25,
            l2_regularization=1.0,
            monotonic_cst=MONOTONIC_CONSTRAINTS,
            categorical_features=[7],
            random_state=self.random_state,
        )

    def fit(self, df: pd.DataFrame, target_col: str = "true_spread_pct") -> "MonotonicQuantileSpreadModel":
        X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
        y = df[target_col].to_numpy(dtype=float)
        self.model_low.fit(X, y)
        self.model_mid.fit(X, y)
        self.model_high.fit(X, y)
        return self

    def predict_quantiles(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
        raw_low = self.model_low.predict(X)
        raw_mid = self.model_mid.predict(X)
        raw_high = self.model_high.predict(X)

        q_low = np.maximum(0.02, np.minimum(raw_low, raw_mid))
        q_high = np.maximum(raw_high, raw_mid)
        q_mid = np.clip(raw_mid, q_low, q_high)
        return q_low, q_mid, q_high