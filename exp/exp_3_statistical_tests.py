"""
Experiment 3: Daily Return Statistical Significance Tests for Strategy Comparisons.

Tests whether newer strategies have positive mean daily return advantage over
older benchmarks using one-sided t-tests and Newey-West HAC-adjusted tests.

Test period: 2023-01-01 to 2026-02-28
Pairs: B vs A, C vs A, C vs B for each ticker.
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

from src.data_loader import load_all_data
from src.stats_tests import run_all_tests, newey_west_lag
from exp.exp_1_core_reproduction import run_experiment_1

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# Paper-published expected p-values for validation
PAPER_PVALUES_STANDARD = {
    "SPY": {"Pair1_B_vs_A": 0.0432, "Pair2_C_vs_A": 0.3096, "Pair3_C_vs_B": 0.8120},
    "QQQ": {"Pair1_B_vs_A": 0.0481, "Pair2_C_vs_A": 0.0488, "Pair3_C_vs_B": 0.3781},
    "DIA": {"Pair1_B_vs_A": 0.0736, "Pair2_C_vs_A": 0.1004, "Pair3_C_vs_B": 0.0442},
}

PAPER_PVALUES_NW = {
    "SPY": {"Pair1_B_vs_A": 0.0288, "Pair2_C_vs_A": 0.2978, "Pair3_C_vs_B": 0.8394},
    "QQQ": {"Pair1_B_vs_A": 0.0452, "Pair2_C_vs_A": 0.0425, "Pair3_C_vs_B": 0.3637},
    "DIA": {"Pair1_B_vs_A": 0.7452, "Pair2_C_vs_A": 0.0974, "Pair3_C_vs_B": 0.0368},
}


def run_experiment_3(test_returns: dict = None):
    """
    Run statistical significance tests on test-period daily returns.

    Parameters
    ----------
    test_returns : dict, optional
        Pre-computed test returns from Experiment 1. If None, runs Exp 1 first.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("EXPERIMENT 3: Statistical Significance Tests")
    logger.info("=" * 60)

    # Get test returns from Experiment 1 if not provided
    if test_returns is None:
        logger.info("Running Experiment 1 to generate test returns...")
        _, test_returns, _ = run_experiment_1()

    # Run all pairwise tests
    logger.info("Running pairwise statistical tests...")
    results_df = run_all_tests(test_returns)

    # Save results
    results_path = os.path.join(RESULTS_DIR, "exp3_statistical_tests.csv")
    results_df.to_csv(results_path, index=False)
    logger.info("Statistical test results saved to %s", results_path)

    # Print formatted results
    print("\n" + "=" * 80)
    print("EXPERIMENT 3: Statistical Significance Tests (Test Period 2023-2026)")
    print("=" * 80)

    print("\nStandard One-Sided t-Test Results:")
    print("-" * 70)
    print(f"{'Ticker':<8} {'Pair':<20} {'Mean Diff':>10} {'t-stat':>10} {'p-value':>10} {'Sig@5%':>8}")
    print("-" * 70)
    for _, row in results_df.iterrows():
        sig = "✓" if row["significant_5pct"] else ""
        print(
            f"{row['ticker']:<8} {row['pair']:<20} "
            f"{row['mean_diff']:>10.6f} {row['t_stat']:>10.4f} "
            f"{row['p_value']:>10.4f} {sig:>8}"
        )

    print("\nNewey-West HAC-Adjusted One-Sided t-Test Results:")
    print("-" * 70)
    print(f"{'Ticker':<8} {'Pair':<20} {'Mean Diff':>10} {'NW t-stat':>10} {'NW p-val':>10} {'Sig@5%':>8} {'Lag':>5}")
    print("-" * 70)
    for _, row in results_df.iterrows():
        sig = "✓" if row["nw_significant_5pct"] else ""
        print(
            f"{row['ticker']:<8} {row['pair']:<20} "
            f"{row['mean_diff']:>10.6f} {row['nw_t_stat']:>10.4f} "
            f"{row['nw_p_value']:>10.4f} {sig:>8} {row['nw_lag']:>5}"
        )

    # Validation against paper
    print("\n" + "=" * 60)
    print("VALIDATION AGAINST PAPER PUBLISHED P-VALUES")
    print("=" * 60)
    _validate_against_paper(results_df)

    # Generate plots
    _plot_return_differences(test_returns, RESULTS_DIR)
    _plot_significance_heatmap(results_df, RESULTS_DIR)

    return results_df


def _validate_against_paper(results_df: pd.DataFrame) -> None:
    """Compare computed p-values against paper's published values."""
    pair_map = {
        "Pair1_B_vs_A": "Pair1_B_vs_A",
        "Pair2_C_vs_A": "Pair2_C_vs_A",
        "Pair3_C_vs_B": "Pair3_C_vs_B",
    }

    print(f"\n{'Ticker':<8} {'Pair':<20} {'Computed p':>12} {'Paper p':>12} {'NW Computed':>12} {'NW Paper':>12}")
    print("-" * 80)

    for _, row in results_df.iterrows():
        ticker = row["ticker"]
        pair = row["pair"]
        pair_key = pair.replace("Pair1_B_vs_A", "Pair1_B_vs_A").replace(
            "Pair2_C_vs_A", "Pair2_C_vs_A"
        ).replace("Pair3_C_vs_B", "Pair3_C_vs_B")

        paper_p = PAPER_PVALUES_STANDARD.get(ticker, {}).get(pair_key, np.nan)
        paper_nw = PAPER_PVALUES_NW.get(ticker, {}).get(pair_key, np.nan)

        print(
            f"{ticker:<8} {pair:<20} "
            f"{row['p_value']:>12.4f} {paper_p:>12.4f} "
            f"{row['nw_p_value']:>12.4f} {paper_nw:>12.4f}"
        )

    # Note DIA Pair 1 inconsistency
    print("\nNote: DIA Pair1 NW p-value in paper (0.7452) suggests negative mean diff")
    print("despite positive standard t-stat (0.0736). This is flagged as a paper inconsistency.")


def _plot_return_differences(test_returns: dict, results_dir: str) -> None:
    """Plot daily return difference distributions."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle("Daily Return Differences: Test Period Distributions", fontsize=13)

    pair_labels = ["B-A", "C-A", "C-B"]
    tickers = ["SPY", "QQQ", "DIA"]

    for i, ticker in enumerate(tickers):
        ra = test_returns[ticker]["A"]
        rb = test_returns[ticker]["B"]
        rc = test_returns[ticker]["C"]

        common = ra.index.intersection(rb.index).intersection(rc.index)
        diffs = [rb.reindex(common) - ra.reindex(common),
                 rc.reindex(common) - ra.reindex(common),
                 rc.reindex(common) - rb.reindex(common)]

        for j, (diff, label) in enumerate(zip(diffs, pair_labels)):
            ax = axes[i][j]
            diff_clean = diff.dropna()
            ax.hist(diff_clean.values, bins=40, color="steelblue", alpha=0.7, edgecolor="white")
            ax.axvline(x=0, color="red", linestyle="--", linewidth=1.5)
            ax.axvline(x=diff_clean.mean(), color="green", linestyle="-",
                       linewidth=1.5, label=f"mean={diff_clean.mean():.5f}")
            ax.set_title(f"{ticker}: {label}")
            ax.set_xlabel("Return Difference")
            ax.set_ylabel("Frequency")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(results_dir, "exp3_return_differences.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Return difference plots saved to %s", plot_path)


def _plot_significance_heatmap(results_df: pd.DataFrame, results_dir: str) -> None:
    """Plot significance heatmap for all ticker-pair combinations."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Statistical Significance Heatmap (p < 0.05)", fontsize=13)

    for ax, (col, title) in zip(axes, [
        ("p_value", "Standard t-Test"),
        ("nw_p_value", "Newey-West HAC"),
    ]):
        pivot = results_df.pivot(index="ticker", columns="pair", values=col)
        # Reorder columns
        col_order = ["Pair1_B_vs_A", "Pair2_C_vs_A", "Pair3_C_vs_B"]
        pivot = pivot.reindex(columns=[c for c in col_order if c in pivot.columns])

        sns.heatmap(
            pivot,
            ax=ax,
            annot=True,
            fmt=".4f",
            cmap="RdYlGn_r",
            vmin=0,
            vmax=0.1,
            linewidths=0.5,
            cbar_kws={"label": "p-value"},
        )
        ax.set_title(title)
        ax.set_xlabel("Strategy Pair")
        ax.set_ylabel("Ticker")

    plt.tight_layout()
    plot_path = os.path.join(results_dir, "exp3_significance_heatmap.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Significance heatmap saved to %s", plot_path)


if __name__ == "__main__":
    run_experiment_3()
