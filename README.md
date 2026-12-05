# Yubi Engineering Campus Challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

Deterministic, conformal-calibrated fixed-income valuation engine engineered for thinly traded Indian corporate bonds and NBFC debentures.

## Architecture Flow

```mermaid
flowchart LR
    A[Bond Term Sheet & Market Features] --> B[Nelson-Siegel Sovereign G-Sec Curve]
    A --> C[Monotonic Quantile GBDT Spread Estimator]
    C --> D[Normalized Split Conformal Calibrator - CQR]
    B --> E[Decimal ACT/365F Cash-Flow & Clean/Dirty Pricer]
    D --> E
    E --> F[Runtime Financial Invariant Shield & SEBI OBPP Policy Gate]
    F --> G[Point Price + Calibrated Confidence Band + Execution Tier]