from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from src.data.market_simulator import generate_bond_panel, load_external_csv
from src.invariants.verifier import apply_wealth_policy, load_policy, verify_batch_invariants
from src.models.conformal import NormalizedConformalCalibrator
from src.models.spread_estimator import MonotonicQuantileSpreadModel


REGIMES = [
    "normal",
    "rbi_rate_hike_150bps",
    "nbfc_credit_widening",
    "liquidity_freeze_90d_stale",
]


def evaluate_regime(
    calibrator: NormalizedConformalCalibrator,
    policy: dict,
    n_test: int,
    seed: int,
    regime: str,
) -> tuple[dict, pd.DataFrame]:
    base_q_hat = calibrator.q_hat
    if regime != "normal":
        recent_market_df, _ = generate_bond_panel(n_samples=250, seed=seed - 50, regime=regime)
        calibrator.calibrate(recent_market_df)

    test_df, curve = generate_bond_panel(n_samples=n_test, seed=seed, regime=regime)

    latencies_us: list[float] = []
    step = max(1, len(test_df) // 20)
    chunks = [test_df.iloc[i : i + step] for i in range(0, len(test_df), step)]
    scored_chunks: list[pd.DataFrame] = []

    for chunk in chunks:
        t0 = time.perf_counter()
        scored = calibrator.predict(chunk, curve=curve)
        elapsed_us = ((time.perf_counter() - t0) * 1_000_000.0) / max(len(chunk), 1)
        latencies_us.append(elapsed_us)
        scored_chunks.append(scored)

    pred_df = apply_wealth_policy(pd.concat(scored_chunks, ignore_index=True), policy)
    min_cov = policy["conformal"]["min_empirical_coverage"]
    inv_status = verify_batch_invariants(pred_df, calibrator, min_coverage=min_cov)
    calibrator.q_hat = base_q_hat

    y_true = pred_df["true_ytm_pct"].to_numpy()
    y_pred = pred_df["pred_ytm_pct"].to_numpy()
    y_low = pred_df["pred_ytm_low_pct"].to_numpy()
    y_high = pred_df["pred_ytm_high_pct"].to_numpy()

    alpha = policy["conformal"]["nominal_coverage"]
    tail = 1.0 - alpha
    width = y_high - y_low
    below = np.maximum(0.0, y_low - y_true)
    above = np.maximum(0.0, y_true - y_high)
    winkler = float(np.mean(width + (2.0 / tail) * (below + above)))

    metrics = {
        "regime": regime,
        "samples": int(len(pred_df)),
        "ytm_mae_bps": round(float(np.mean(np.abs(y_true - y_pred)) * 100.0), 2),
        "ytm_rmse_bps": round(float(np.sqrt(np.mean((y_true - y_pred) ** 2)) * 100.0), 2),
        "picp_coverage": round(float(np.mean((y_true >= y_low) & (y_true <= y_high))), 4),
        "mpiw_yield_bps": round(float(np.mean(width) * 100.0), 2),
        "mpiw_price_bps": round(float(np.mean(pred_df["price_width_bps"])), 2),
        "winkler_score_pct": round(winkler, 4),
        "latency_p50_us_per_bond": round(float(np.percentile(latencies_us, 50)), 2),
        "latency_p95_us_per_bond": round(float(np.percentile(latencies_us, 95)), 2),
        "latency_p99_us_per_bond": round(float(np.percentile(latencies_us, 99)), 2),
        "tier_distribution": pred_df["execution_confidence_tier"].value_counts().to_dict(),
        "invariants": inv_status,
    }
    return metrics, pred_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi Challenge 02: Illiquid Asset Valuation Engine")
    parser.add_argument("--n-train", type=int, default=4000)
    parser.add_argument("--n-cal", type=int, default=1500)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input-csv", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="artifacts")
    args = parser.parse_args()

    t_start = time.perf_counter()
    policy = load_policy()
    alpha = 1.0 - float(policy["conformal"]["nominal_coverage"])

    train_df, _ = generate_bond_panel(n_samples=args.n_train, seed=args.seed, regime="normal")
    cal_df, _ = generate_bond_panel(n_samples=args.n_cal, seed=args.seed + 101, regime="normal")

    model = MonotonicQuantileSpreadModel(alpha=alpha, random_state=args.seed).fit(train_df)
    calibrator = NormalizedConformalCalibrator(
        base_model=model,
        alpha=alpha,
        min_spread_pct=float(policy["conformal"]["min_interval_spread_bps"]) / 100.0,
    )
    q_hat = calibrator.calibrate(cal_df)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.input_csv:
        ext_df = load_external_csv(args.input_csv)
        scored_ext = apply_wealth_policy(calibrator.predict(ext_df), policy)
        inv = verify_batch_invariants(scored_ext, calibrator)
        scored_ext.to_csv(out_dir / "external_valuations.csv", index=False)
        report = {
            "mode": "external_csv",
            "conformal_q_hat": round(q_hat, 4),
            "rows_scored": int(len(scored_ext)),
            "invariants": inv,
            "total_runtime_sec": round(time.perf_counter() - t_start, 3),
        }
    else:
        regime_reports = []
        normal_sample = pd.DataFrame()
        for idx, regime in enumerate(REGIMES):
            m, scored = evaluate_regime(
                calibrator=calibrator,
                policy=policy,
                n_test=args.n_test,
                seed=args.seed + 500 + idx,
                regime=regime,
            )
            regime_reports.append(m)
            if regime == "normal":
                normal_sample = scored.head(100)

        normal_sample.to_csv(out_dir / "valuations_sample.csv", index=False)
        report = {
            "mode": "multi_regime_benchmark",
            "conformal_q_hat": round(q_hat, 4),
            "nominal_coverage_target": policy["conformal"]["nominal_coverage"],
            "regimes": regime_reports,
            "total_runtime_sec": round(time.perf_counter() - t_start, 3),
        }

    report_path = out_dir / "benchmark_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()