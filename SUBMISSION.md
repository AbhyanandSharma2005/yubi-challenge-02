- **Submission Header:** Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration
- **Candidate Name:** Abhyanand Sharma
- **Institution & Roll Identifier:** VIT Bhopal University | 23BAI11047
- **GitHub Repository Link:** https://github.com/AbhyanandSharma2005/yubi-challenge-02
- **Target Commit Hash:** 9a9664827d71bdb2a2f7dc45316b3e049ec2300

## 1. Problem Definition
Over 90% of corporate bonds and NBFC debentures in Indian secondary fixed-income markets lack daily traded quotes. Returning an uncalibrated point price for illiquid ISINs exposes Online Bond Platform Providers (OBPPs) and wealth desks to adverse selection on wide spreads and quote rejections on tight spreads. The engineering objective is to price non-actively traded fixed-income instruments using deterministic cash-flow conventions alongside mathematically calibrated confidence intervals that expand dynamically under liquidity stress while preserving financial arbitrage and monotonicity invariants.

## 2. Solution Approach with Use Case
From a Yubi Wealth / Aspero RFQ desk workflow perspective, the system executes in five stages:
1. **Sovereign Curve Bootstrapping:** Maps residual maturity to a continuous Nelson-Siegel G-Sec benchmark yield.
2. **Structural Spread Estimation:** Predicts the 5th, 50th, and 95th conditional spread percentiles across credit rating, sector, issuer leverage, retail-vs-institutional lot size, trailing 30-day volume, and quote staleness.
3. **Conformal Interval Calibration:** Applies Normalized Split Conformalized Quantile Regression (CQR) on a held-out calibration split (with 250-instrument rolling recalibration under shock regimes) to guarantee finite-sample coverage.
4. **Deterministic Fixed-Income Pricing:** Converts yield bounds inversely into clean and dirty prices using `Decimal` (`ROUND_HALF_EVEN`) and `ACT/365F` calendar-month coupon schedules.
5. **Invariant & Policy Gate:** Verifies runtime financial invariants and classifies each quote into `AUTO_QUOTE`, `DESK_REVIEW`, or `ILLIQUID_HOLD` via externalized YAML policy rules (`policies/yubi_wealth_policy.yaml`).

**Key Trade-Off Rationale:** We paired monotonic Gradient Boosted Trees with Normalized CQR rather than deep neural ensembles or Gaussian Processes because GBDTs enforce native feature monotonicity (`rating`, `staleness`, `lot_size`), train in under two seconds on CPU without GPU dependencies, and achieve distribution-free finite-sample coverage guarantees.

## 3. User Interface Design
The system exposes a deterministic CLI (`python -m src.cli`) and one-command container routine (`make run`) emitting structured `artifacts/benchmark_report.json` and `artifacts/valuations_sample.csv` tables containing point clean/dirty prices, lower/upper confidence bounds, basis-point interval widths, and SEBI OBPP suitability tags.

## 4. System Architecture & Technical Approach
Total yield is decomposed additively as $\hat{y}_i = y_{\text{rf}}(\tau_i) + \hat{s}_i$. The sovereign benchmark uses the parametric Nelson-Siegel formulation $y_{\text{rf}}(\tau) = \beta_0 + \beta_1\frac{1-e^{-\tau/\lambda}}{\tau/\lambda} + \beta_2\left(\frac{1-e^{-\tau/\lambda}}{\tau/\lambda} - e^{-\tau/\lambda}\right)$. Credit and illiquidity spreads are modeled via three `HistGradientBoostingRegressor` quantile estimators (`0.05`, `0.50`, `0.95`) constrained with `monotonic_cst=[+1, +1, -1, -1, +1, 0, 0, 0]`. Calibration computes normalized non-conformity scores $E_i = \max(\hat{q}_{\text{low}}(X_i) - s_i, s_i - \hat{q}_{\text{high}}(X_i)) / \sigma_i$, expanding lower and upper quantile bounds by $\hat{Q}_{1-\alpha}(E)\cdot\sigma(X)$ plus a monotone staleness dispersion floor.

## 5. Invariants, Concurrency & Edge Conditions
Five non-negotiable invariants are enforced at runtime (`src/invariants/verifier.py`) and verified via `pytest` and `hypothesis` property-based tests:
1. **Bracket Integrity:** $0 < P_{\text{low}} \le P_{\text{point}} \le P_{\text{high}}$ and $y_{\text{rf}} < y_{\text{low}} \le y_{\text{point}} \le y_{\text{high}}$.
2. **Positive Credit Spread:** Corporate yields strictly exceed same-tenor sovereign yields ($\hat{s}_{\text{low}} \ge 4\text{ bps}$).
3. **Credit Rating Monotonicity:** Counterfactual probes guarantee $\hat{s}(\text{AAA}) \le \hat{s}(\text{AA}) \le \hat{s}(\text{A}) \le \hat{s}(\text{BBB})$.
4. **Staleness-Uncertainty Monotonicity:** Interval width strictly expands as days since last trade increases (`1d < 30d < 90d < 180d`).
5. **Empirical Coverage Floor:** Out-of-sample PICP satisfies $\ge 88.5\%$ at $90\%$ nominal target.
Edge cases tested include `365`-day stale `BBB-` odd-lots (`₹10,000`), near-zero tenor continuity ($\tau \to 0^+$), and exact calendar-month `ACT/365F` coupon accrual parity.

## 6. Empirical Benchmarks & Performance Metrics
Benchmarked across `4,000` training, `1,500` calibration, and `1,000` out-of-sample instruments per regime (`seed=42`, Python 3.11 Linux container):
* **Normal Regime:** Point YTM MAE `24.00 bps` (RMSE `32.21 bps`), PICP coverage `93.2%`, Mean Price Interval Width `511.10 bps`, p50/p99 latency `380.71 / 543.88 µs/bond`.
* **Stress Regimes:** `+150 bps` RBI rate hike (`93.9%` coverage, `94.3%` routed to `ILLIQUID_HOLD`), NBFC credit widening (`93.6%` coverage, `31.36 bps` MAE), and `90d` liquidity freeze (`96.0%` coverage). Total multi-regime execution completed in `5.055 seconds`, and full container pipeline + test suite finished in `~19 seconds` (vs. `180s` limit).

## 7. Trade-Off Analysis & Scalability Limits
**Trade-Off:** Exact `Decimal` cash-flow discounting per bond trades raw vectorized float speed for exact accounting parity (`Dirty = Clean + Accrued`).
**10x Bottleneck & Remediation:** At 10x scale (`100,000+` ISINs/sec), the Python row-level `Decimal` discounting loop becomes CPU-bound. At scale, we would vectorize cash-flow discount factor tensors in NumPy/Rust (PyO3) for intraday pricing while retaining `Decimal` verification on final RFQ settlement tickets.

## 8. AI Assistance Audit Log (Mandatory)
* **Tools Used:** Gemini (system architecture, conformal calibration design, and `hypothesis` test scaffolding).
* **Bug Diagnosed & Fixed:** Initial AI-generated CQR prediction code applied the conformal margin $\hat{Q}_{1-\alpha}\cdot\sigma(X)$ symmetrically around the median prediction `q_mid` instead of expanding the outer quantile bounds `[q_low, q_high]`. Because `q_hat` (`0.1278`) measures residual error *outside* the base 90% quantile band, centering it on `q_mid` collapsed interval widths and dropped empirical coverage to `29.2%`, triggering our runtime `InvariantViolationError`. Re-anchoring the conformal margin outward from `q_low` and `q_high` restored empirical coverage to `93.2%`.
