"""
Experiment 5: Ambiguity-Diagnostic Replication of VP-MACD Construction.

Systematically investigates unresolved implementation ambiguities:
- Lookback N in {5, 9, 12, 20, 26}
- Sigma interpretation modes
- Timing of P_t* (include/exclude current day)

Identifies which assumptions best match paper's published trade counts.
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
from src.sensitivity import (
    PAPER_TRADE_COUNTS,
    build_config_grid,
    find_best_configs,
    run_full_sensitivity,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def run_experiment_5():
    """Run VP-MACD sensitivity analysis."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("EXPERIMENT 5: VP-MACD Sensitivity Analysis")
    logger.info("=" * 60)

    # Load data
    all_data = load_all_data(cache_dir=DATA_DIR)
    test_data = {ticker: all_data[ticker]["test"] for ticker in ["SPY", "QQQ", "DIA"]}

    # Build configuration grid
    configs = build_config_grid(
        n_values=[5, 9, 12, 20, 26],
        sigma_modes=["rolling_range_std", "normalized_range"],
        include_current_day_options=[False, True],
    )
    logger.info("Testing %d configurations per ticker", len(configs))

    # Run sensitivity analysis
    logger.info("Running sensitivity analysis...")
    sensitivity_df = run_full_sensitivity(
        test_data=test_data,
        configs=configs,
        use_published_lambdas=True,
    )

    # Save full results
    full_path = os.path.join(RESULTS_DIR, "exp5_sensitivity_full.csv")
    sensitivity_df.to_csv(full_path, index=False)
    logger.info("Full sensitivity results saved to %s", full_path)

    # Find best configurations
    best_configs = find_best_configs(sensitivity_df, top_n=5)
    best_path = os.path.join(RESULTS_DIR, "exp5_best_configs.csv")
    best_configs.to_csv(best_path, index=False)

    # Print results
    print("\n" + "=" * 80)
    print("EXPERIMENT 5: VP-MACD Sensitivity Analysis")
    print("=" * 80)

    print("\nPaper Target Trade Counts:")
    for ticker, count in PAPER_TRADE_COUNTS.items():
        print(f"  {ticker}: {count} trades")

    print("\nTop 5 Configurations by Distance to Paper (per ticker):")
    print("-" * 80)
    display_cols = ["ticker", "config_label", "n_trades", "distance_to_paper",
                    "sharpe", "total_pnl", "max_drawdown"]
    available_cols = [c for c in display_cols if c in best_configs.columns]
    print(best_configs[available_cols].to_string(index=False))

    # Summary: which N and sigma_mode best match paper
    print("\n" + "=" * 60)
    print("SENSITIVITY SUMMARY: Trade Count vs Paper Targets")
    print("=" * 60)
    _print_trade_count_summary(sensitivity_df)

    # Generate plots
    _plot_sensitivity_heatmaps(sensitivity_df, RESULTS_DIR)
    _plot_trade_count_comparison(sensitivity_df, RESULTS_DIR)

    # Identify preferred assumption set
    preferred = _identify_preferred_config(sensitivity_df)
    print("\n" + "=" * 60)
    print("PREFERRED ASSUMPTION SET (closest to paper overall)")
    print("=" * 60)
    for ticker, config in preferred.items():
        print(f"\n{ticker}:")
        print(f"  N={config.get('n', 'N/A')}, sigma_mode={config.get('sigma_mode', 'N/A')}")
        print(f"  include_current_day={config.get('include_current_day', 'N/A')}")
        print(f"  Trades: {config.get('n_trades', 'N/A')} (paper: {PAPER_TRADE_COUNTS[ticker]})")
        print(f"  Distance to paper: {config.get('distance_to_paper', 'N/A'):.2f}")

    return sensitivity_df, best_configs


def _print_trade_count_summary(sensitivity_df: pd.DataFrame) -> None:
    """Print trade count summary across configurations."""
    for ticker in ["SPY", "QQQ", "DIA"]:
        paper_n = PAPER_TRADE_COUNTS[ticker]
        sub = sensitivity_df[sensitivity_df["ticker"] == ticker].copy()

        if "n_trades" not in sub.columns:
            continue

        sub_valid = sub.dropna(subset=["n_trades"])
        if len(sub_valid) == 0:
            continue

        exact_match = sub_valid[sub_valid["n_trades"] == paper_n]
        closest = sub_valid.loc[sub_valid["n_trades"].sub(paper_n).abs().idxmin()]

        print(f"\n{ticker} (paper target: {paper_n} trades):")
        print(f"  Exact matches: {len(exact_match)}/{len(sub_valid)} configs")
        if len(exact_match) > 0:
            print(f"  Matching configs: {exact_match['config_label'].tolist()[:3]}")
        print(
            f"  Closest: {closest['config_label']} "
            f"({int(closest['n_trades'])} trades, dist={closest['distance_to_paper']:.2f})"
        )


def _identify_preferred_config(sensitivity_df: pd.DataFrame) -> dict:
    """Identify the preferred configuration per ticker."""
    preferred = {}
    for ticker in ["SPY", "QQQ", "DIA"]:
        sub = sensitivity_df[sensitivity_df["ticker"] == ticker].copy()
        sub_valid = sub.dropna(subset=["distance_to_paper"])
        if len(sub_valid) == 0:
            preferred[ticker] = {}
            continue
        best_row = sub_valid.loc[sub_valid["distance_to_paper"].idxmin()]
        preferred[ticker] = best_row.to_dict()
    return preferred


def _plot_sensitivity_heatmaps(sensitivity_df: pd.DataFrame, results_dir: str) -> None:
    """Plot heatmaps of trade counts across N and sigma_mode."""
    for ticker in ["SPY", "QQQ", "DIA"]:
        sub = sensitivity_df[sensitivity_df["ticker"] == ticker].copy()
        if "n_trades" not in sub.columns:
            continue

        # Separate by include_current_day
        for include_current in [False, True]:
            sub_filt = sub[sub["include_current_day"] == include_current].copy()
            if len(sub_filt) == 0:
                continue

            try:
                pivot = sub_filt.pivot_table(
                    index="n", columns="sigma_mode", values="n_trades", aggfunc="first"
                )
            except Exception:
                continue

            fig, ax = plt.subplots(figsize=(8, 5))
            paper_n = PAPER_TRADE_COUNTS[ticker]

            sns.heatmap(
                pivot,
                ax=ax,
                annot=True,
                fmt=".0f",
                cmap="YlOrRd",
                linewidths=0.5,
                cbar_kws={"label": "Trade Count"},
            )
            timing = "incl_current" if include_current else "excl_current"
            ax.set_title(
                f"{ticker}: Trade Counts by N and Sigma Mode\n"
                f"(timing={timing}, paper target={paper_n})",
                fontsize=11,
            )
            ax.set_xlabel("Sigma Mode")
            ax.set_ylabel("Lookback N")

            plt.tight_layout()
            plot_path = os.path.join(
                results_dir,
                f"exp5_{ticker}_trade_count_heatmap_{timing}.png",
            )
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close()
            logger.info("Heatmap saved: %s", plot_path)


def _plot_trade_count_comparison(sensitivity_df: pd.DataFrame, results_dir: str) -> None:
    """Plot trade count distributions vs paper targets."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("VP-MACD Trade Counts Across Configurations vs Paper Targets", fontsize=13)

    for ax, ticker in zip(axes, ["SPY", "QQQ", "DIA"]):
        sub = sensitivity_df[sensitivity_df["ticker"] == ticker].copy()
        if "n_trades" not in sub.columns:
            ax.set_visible(False)
            continue

        sub_valid = sub.dropna(subset=["n_trades"])
        paper_n = PAPER_TRADE_COUNTS[ticker]

        ax.hist(sub_valid["n_trades"].values, bins=20, color="steelblue",
                alpha=0.7, edgecolor="white", label="Configurations")
        ax.axvline(x=paper_n, color="red", linestyle="--",
                   linewidth=2, label=f"Paper target={paper_n}")
        ax.set_title(ticker)
        ax.set_xlabel("Number of Trades")
        ax.set_ylabel("Count of Configurations")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(results_dir, "exp5_trade_count_distribution.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Trade count distribution plot saved to %s", plot_path)


if __name__ == "__main__":
    run_experiment_5()
