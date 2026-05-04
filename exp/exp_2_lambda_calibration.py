"""
Experiment 2: Training-Period Lambda Calibration for MACD+Lambda and VP-MACD.

Evaluates lambda candidates from 0.80 to 1.00 in steps of 0.02 on training data
(2018-2022) for both Strategy B and Strategy C.

Reports six calibration metrics: win ratio, total PnL, PnL ratio, Sharpe,
max drawdown, and expectancy.
"""

import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.calibration import (
    LAMBDA_GRID,
    PUBLISHED_LAMBDAS,
    calibrate_lambda_b,
    calibrate_lambda_c,
    run_full_calibration,
    select_lambda_diagnostic,
)
from src.data_loader import load_all_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

VP_N = 20
VP_SIGMA_MODE = "rolling_range_std"


def run_experiment_2():
    """Run the lambda calibration experiment."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("EXPERIMENT 2: Lambda Calibration on Training Period")
    logger.info("Lambda grid: %s", LAMBDA_GRID)
    logger.info("VP-MACD: N=%d, sigma_mode=%s", VP_N, VP_SIGMA_MODE)
    logger.info("=" * 60)

    # Load data
    all_data = load_all_data(cache_dir=DATA_DIR)

    calib_tables_b = {}
    calib_tables_c = {}
    selected_lambdas_b = {}
    selected_lambdas_c = {}

    for ticker in ["SPY", "QQQ", "DIA"]:
        logger.info("\n--- Calibrating %s ---", ticker)
        train_df = all_data[ticker]["train"]
        logger.info("%s training observations: %d", ticker, len(train_df))

        # Strategy B calibration
        logger.info("Running Strategy B lambda grid search...")
        calib_b = calibrate_lambda_b(train_df, ticker)
        calib_tables_b[ticker] = calib_b

        # Strategy C calibration
        logger.info("Running Strategy C lambda grid search...")
        calib_c = calibrate_lambda_c(train_df, ticker, vp_n=VP_N, sigma_mode=VP_SIGMA_MODE)
        calib_tables_c[ticker] = calib_c

        # Diagnostic lambda selection
        diag_lam_b = select_lambda_diagnostic(calib_b)
        diag_lam_c = select_lambda_diagnostic(calib_c)
        selected_lambdas_b[ticker] = diag_lam_b
        selected_lambdas_c[ticker] = diag_lam_c

        pub_b = PUBLISHED_LAMBDAS["B"][ticker]
        pub_c = PUBLISHED_LAMBDAS["C"][ticker]

        logger.info(
            "%s Strategy B: diagnostic=%.2f, published=%.2f, match=%s",
            ticker, diag_lam_b, pub_b, "✓" if diag_lam_b == pub_b else "✗",
        )
        logger.info(
            "%s Strategy C: diagnostic=%.2f, published=%.2f, match=%s",
            ticker, diag_lam_c, pub_c, "✓" if diag_lam_c == pub_c else "✗",
        )

        # Save calibration tables
        calib_b_path = os.path.join(RESULTS_DIR, f"exp2_calib_B_{ticker}.csv")
        calib_c_path = os.path.join(RESULTS_DIR, f"exp2_calib_C_{ticker}.csv")
        calib_b.to_csv(calib_b_path)
        calib_c.to_csv(calib_c_path)
        logger.info("Saved calibration tables for %s", ticker)

    # Print summary tables
    print("\n" + "=" * 80)
    print("EXPERIMENT 2: Lambda Calibration Summary")
    print("=" * 80)

    for ticker in ["SPY", "QQQ", "DIA"]:
        print(f"\n{ticker} - Strategy B (MACD+Lambda) Calibration:")
        display_cols = ["n_trades", "win_ratio", "total_pnl", "pnl_ratio",
                        "expectancy", "sharpe", "max_drawdown"]
        available_cols = [c for c in display_cols if c in calib_tables_b[ticker].columns]
        print(calib_tables_b[ticker][available_cols].to_string())

        print(f"\n{ticker} - Strategy C (VP-MACD+Lambda) Calibration:")
        available_cols = [c for c in display_cols if c in calib_tables_c[ticker].columns]
        print(calib_tables_c[ticker][available_cols].to_string())

    # Lambda selection comparison
    print("\n" + "=" * 60)
    print("LAMBDA SELECTION COMPARISON")
    print("=" * 60)
    print(f"{'Ticker':<8} {'Strat':<8} {'Diagnostic':<12} {'Published':<12} {'Match'}")
    print("-" * 50)
    for ticker in ["SPY", "QQQ", "DIA"]:
        for strat, diag, pub in [
            ("B", selected_lambdas_b[ticker], PUBLISHED_LAMBDAS["B"][ticker]),
            ("C", selected_lambdas_c[ticker], PUBLISHED_LAMBDAS["C"][ticker]),
        ]:
            match = "✓" if diag == pub else "✗"
            print(f"{ticker:<8} {strat:<8} {diag:<12.2f} {pub:<12.2f} {match}")

    # Generate lambda profile plots
    logger.info("Generating lambda profile plots")
    _plot_lambda_profiles(calib_tables_b, calib_tables_c, RESULTS_DIR)

    # Save summary
    summary_rows = []
    for ticker in ["SPY", "QQQ", "DIA"]:
        summary_rows.append({
            "ticker": ticker,
            "strategy": "B",
            "diagnostic_lambda": selected_lambdas_b[ticker],
            "published_lambda": PUBLISHED_LAMBDAS["B"][ticker],
            "match": selected_lambdas_b[ticker] == PUBLISHED_LAMBDAS["B"][ticker],
        })
        summary_rows.append({
            "ticker": ticker,
            "strategy": "C",
            "diagnostic_lambda": selected_lambdas_c[ticker],
            "published_lambda": PUBLISHED_LAMBDAS["C"][ticker],
            "match": selected_lambdas_c[ticker] == PUBLISHED_LAMBDAS["C"][ticker],
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(RESULTS_DIR, "exp2_lambda_selection_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    logger.info("Lambda selection summary saved to %s", summary_path)

    return calib_tables_b, calib_tables_c, selected_lambdas_b, selected_lambdas_c


def _plot_lambda_profiles(
    calib_b: dict,
    calib_c: dict,
    results_dir: str,
) -> None:
    """Generate lambda profile plots for all tickers and strategies."""
    metrics_to_plot = ["sharpe", "total_pnl", "win_ratio", "max_drawdown", "expectancy", "n_trades"]
    metric_labels = {
        "sharpe": "Sharpe Ratio",
        "total_pnl": "Total PnL ($)",
        "win_ratio": "Win Ratio",
        "max_drawdown": "Max Drawdown (%)",
        "expectancy": "Expectancy ($)",
        "n_trades": "Number of Trades",
    }

    for ticker in ["SPY", "QQQ", "DIA"]:
        for strat_name, calib_table in [("B", calib_b[ticker]), ("C", calib_c[ticker])]:
            fig, axes = plt.subplots(2, 3, figsize=(15, 8))
            fig.suptitle(
                f"{ticker} Strategy {strat_name}: Lambda Profile (Training Period)",
                fontsize=13, fontweight="bold",
            )

            pub_lam = PUBLISHED_LAMBDAS[strat_name][ticker]

            for ax, metric in zip(axes.flatten(), metrics_to_plot):
                if metric not in calib_table.columns:
                    ax.set_visible(False)
                    continue

                values = calib_table[metric]
                lambdas = calib_table.index.tolist()

                ax.plot(lambdas, values, "b-o", markersize=5, linewidth=1.5)
                ax.axvline(x=pub_lam, color="red", linestyle="--",
                           linewidth=1.5, label=f"Published λ={pub_lam}")
                ax.set_xlabel("Lambda")
                ax.set_ylabel(metric_labels.get(metric, metric))
                ax.set_title(metric_labels.get(metric, metric))
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)

            plt.tight_layout()
            plot_path = os.path.join(
                results_dir, f"exp2_lambda_profile_{ticker}_strat{strat_name}.png"
            )
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close()
            logger.info("Lambda profile plot saved: %s", plot_path)


if __name__ == "__main__":
    run_experiment_2()
