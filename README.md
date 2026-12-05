# Yubi Engineering Campus Challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

Deterministic, conformal-calibrated fixed-income valuation engine engineered for thinly traded Indian corporate bonds and NBFC debentures. Combines parametric Nelson-Siegel sovereign curve bootstrapping, monotonic quantile gradient-boosted spread estimation, Normalized Split Conformalized Quantile Regression (CQR), and exact `Decimal` (`ACT/365F`) cash-flow discounting behind a hard runtime invariant shield.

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
```

## One-Command Execution (< 20s End-to-End)

### Docker (Linux / macOS / Bash)
```bash
docker build -t yubi-challenge-02:latest . && docker run --rm yubi-challenge-02:latest
```

### Docker (Windows PowerShell)
```powershell
docker build -t yubi-challenge-02:latest .; if ($?) { docker run --rm yubi-challenge-02:latest }
```

### Local Python 3.11+ Environment
```bash
make install && make run
```

## Custom Evaluation Dataset Execution

Score any external CSV adhering to the input schema (`isin, rating, sector, residual_tenor_years, days_since_last_trade, lot_size_lakhs, trailing_30d_volume_cr, issuer_debt_to_equity, coupon_rate_pct`):

```bash
python -m src.cli --input-csv path/to/eval.csv --output-dir artifacts
```

## Multi-Regime Benchmark Results (`seed=42`, Python 3.11 Linux)

| Market Regime | Samples | Point YTM MAE | PICP Coverage (Target 90%) | Mean Price Interval Width | p99 Latency / Bond | Invariants |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal Market** | 1,000 | 24.00 bps | 93.2% | 511.10 bps | 543.88 µs | Passed |
| **RBI Rate Hike (+150 bps)** | 1,000 | 109.26 bps | 93.9% | 1,679.05 bps | 554.84 µs | Passed |
| **NBFC Credit Widening** | 1,000 | 31.36 bps | 93.6% | 613.12 bps | 420.58 µs | Passed |
| **Liquidity Freeze (90d Stale)** | 1,000 | 35.31 bps | 96.0% | 767.14 bps | 473.77 µs | Passed |

## Guaranteed Financial & Statistical Invariants

1. **Bracket Integrity:** $0 < P_{\text{low}} \le P_{\text{point}} \le P_{\text{high}}$ and $y_{\text{rf}} < y_{\text{low}} \le y_{\text{point}} \le y_{\text{high}}$ for every instrument.
2. **Positive Credit Spread:** Corporate yields strictly exceed same-tenor sovereign G-Sec yields ($\hat{s}_{\text{low}} \ge 4\text{ bps}$).
3. **Credit Rating Monotonicity:** Counterfactual probes guarantee $\hat{s}(\text{AAA}) \le \hat{s}(\text{AA}) \le \hat{s}(\text{A}) \le \hat{s}(\text{BBB})$.
4. **Staleness-Uncertainty Monotonicity:** Confidence interval width strictly expands as `days_since_last_trade` increases.
5. **Empirical Coverage Floor:** Out-of-sample PICP satisfies $\ge 88.5\%$ at $90\%$ nominal coverage.

## Repository Structure

```text
yubi-challenge-02/
├── README.md                        # Architecture flow, run commands, and benchmark summary
├── SUBMISSION.md                    # Technical engineering report (<= 800 words)
├── Dockerfile                       # Deterministic Python 3.11 production container
├── Makefile                         # One-command build, benchmark, and test targets
├── pyproject.toml                   # Strictly pinned dependency versions
├── policies/
│   └── yubi_wealth_policy.yaml      # Externalized RFQ confidence tiers & SEBI OBPP rules
├── src/
│   ├── cli.py                       # Multi-regime benchmark runner & external CSV scorer
│   ├── data/market_simulator.py     # Indian corporate bond / NBFC NCD panel generator
│   ├── pricing/curves.py            # Nelson-Siegel G-Sec curve & Decimal ACT/365F pricer
│   ├── models/spread_estimator.py   # Monotonic Quantile GBDT spread estimator
│   ├── models/conformal.py          # Normalized Split Conformal (CQR) calibrator
│   └── invariants/verifier.py       # Runtime invariant shield & policy classifier
└── tests/
    ├── test_bond_math.py            # Clean/dirty parity, YTM round-trip & curve continuity
    ├── test_invariants.py           # Hypothesis property-based & conformal coverage tests
    └── test_adversarial.py          # 365-day stale odd-lot & stress regime verification
```