"""
Experiment 1: Core Out-of-Sample Reproduction of Baseline MACD, MACD+Lambda,
and VP-MACD+Lambda on SPY, QQQ, and DIA.

Reproduces the paper's primary out-of-sample comparison of three strategies:
A) Traditional MACD signal-line crossover
B) MACD with asymmetric lambda-adjusted buy threshold
C) VP-MACD with lambda-adjusted buy threshold

Test period: 2023-01-01 to 2026-02-28
Uses paper's published lambda values directly.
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

from src.backtester import run_backtest, INITIAL_CAPITAL, COST_RATE
from src.calibration import PUBLISHED_LAMBDAS
from src.data_loader import load_all_data
from src.indicators import (
    compute_macd,
    compute_vp_macd,
    generate_strategy_a_signals,
    generate_strategy_b_signals,
    generate_strategy_c_signals,
)
from src.metrics import build_metrics_table, compute_all_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# VP-MACD implementation assumptions (documented)
VP_N = 20  # Lookback N — paper omits this value; using 20 trading days
VP_SIGMA_MODE = "rolling_range_std"  # sigma = rolling std of (H-L) / Close

# Paper-published trade count targets for validation
PAPER_TRADE_COUNTS = {
    "SPY": {"A": 40, "B": 36, "C": 6},
    "QQQ": {"A": 35, "B": 31, "C": 21},
    "DIA": {"A": 40, "B": 34, "C": 13},
}


def run_experiment_1():
    """Run the core out-of-sample reproduction experiment."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("EXPERIMENT 1: Core Out-of-Sample Reproduction")
    logger.info("VP-MACD assumptions: N=%d, sigma_mode=%s", VP_N, VP_SIGMA_MODE)
    logger.info("=" * 60)

    # Step 1: Load data
    logger.info("Step 1: Loading OHLCV data from Yahoo Finance")
    all_data = load_all_data(cache_dir=DATA_DIR)

    all_results = {}
    all_test_returns = {}

    for ticker in ["SPY", "QQQ", "DIA"]:
        logger.info("\n--- Processing %s ---", ticker)
        full_df = all_data[ticker]["full"]
        train_df = all_data[ticker]["train"]
        test_df = all_data[ticker]["test"]

        logger.info(
            "%s: train=%d obs, test=%d obs",
            ticker, len(train_df), len(test_df),
        )

        # Step 2: Compute standard MACD on full data (for warm-up continuity)
        logger.info("Step 2: Computing standard MACD (12,26,9)")
        macd_line, signal_line = compute_macd(full_df["Close"])

        # Slice to test period
        macd_test = macd_line.loc[test_df.index]
        signal_test = signal_line.loc[test_df.index]

        # Step 3: Strategy A signals
        logger.info("Step 3: Generating Strategy A signals (standard crossover)")
        buy_a, sell_a = generate_strategy_a_signals(macd_test, signal_test)

        # Step 4: Strategy B signals with published lambda
        lam_b = PUBLISHED_LAMBDAS["B"][ticker]
        logger.info("Step 4: Generating Strategy B signals (lambda=%.2f)", lam_b)
        buy_b, sell_b = generate_strategy_b_signals(macd_test, signal_test, lam_b)

        # Step 5-6: VP-MACD computation on full data
        logger.info(
            "Step 5-6: Computing VP-MACD (N=%d, sigma=%s)", VP_N, VP_SIGMA_MODE
        )
        vp_macd_line, vp_signal_line, p_star = compute_vp_macd(
            full_df, n=VP_N, sigma_mode=VP_SIGMA_MODE
        )

        vp_macd_test = vp_macd_line.loc[test_df.index]
        vp_signal_test = vp_signal_line.loc[test_df.index]

        # Strategy C signals with published lambda
        lam_c = PUBLISHED_LAMBDAS["C"][ticker]
        logger.info("Step 6: Generating Strategy C signals (lambda=%.2f)", lam_c)
        buy_c, sell_c = generate_strategy_c_signals(vp_macd_test, vp_signal_test, lam_c)

        # Step 7: Backtest all strategies on test period
        logger.info("Step 7: Running backtests on test period")
        results = {}
        for strat_name, (buy, sell) in [("A", (buy_a, sell_a)), ("B", (buy_b, sell_b)), ("C", (buy_c, sell_c))]:
            result = run_backtest(
                ohlcv=test_df,
                buy_signal=buy,
                sell_signal=sell,
                ticker=ticker,
                strategy=strat_name,
                initial_capital=INITIAL_CAPITAL,
                cost_rate=COST_RATE,
            )
            results[strat_name] = result

        all_results[ticker] = results

        # Collect test returns
        all_test_returns[ticker] = {
            "A": results["A"].daily_returns,
            "B": results["B"].daily_returns,
            "C": results["C"].daily_returns,
        }

        # Step 8-9: Compute metrics
        logger.info("Step 8-9: Computing performance metrics")
        for strat_name, result in results.items():
            m = compute_all_metrics(result, INITIAL_CAPITAL)
            paper_trades = PAPER_TRADE_COUNTS[ticker][strat_name]
            logger.info(
                "%s Strategy %s: trades=%d (paper=%d), PnL=%.2f, Sharpe=%.4f, "
                "MaxDD=%.2f%%, WinRatio=%.4f, Expectancy=%.2f",
                ticker, strat_name,
                m["n_trades"], paper_trades,
                m["total_pnl"], m["sharpe"],
                m["max_drawdown"], m["win_ratio"] if not np.isnan(m["win_ratio"]) else 0,
                m["expectancy"] if not np.isnan(m["expectancy"]) else 0,
            )

    # Step 10: Build and save metrics table
    logger.info("\nStep 10: Building summary metrics table")
    metrics_df = build_metrics_table(all_results, INITIAL_CAPITAL)
    metrics_path = os.path.join(RESULTS_DIR, "exp1_metrics_table.csv")
    metrics_df.to_csv(metrics_path, index=False)
    logger.info("Metrics table saved to %s", metrics_path)

    # Print formatted table
    print("\n" + "=" * 80)
    print("EXPERIMENT 1 RESULTS: Out-of-Sample Performance (2023-01-01 to 2026-02-28)")
    print("=" * 80)
    display_cols = ["ticker", "strategy", "n_trades", "win_ratio", "total_pnl",
                    "pnl_ratio", "expectancy", "sharpe", "max_drawdown"]
    print(metrics_df[display_cols].to_string(index=False))

    # Validation against paper trade counts
    print("\n" + "=" * 60)
    print("TRADE COUNT VALIDATION vs PAPER TARGETS")
    print("=" * 60)
    for ticker in ["SPY", "QQQ", "DIA"]:
        for strat in ["A", "B", "C"]:
            row = metrics_df[(metrics_df["ticker"] == ticker) & (metrics_df["strategy"] == strat)]
            if len(row) > 0:
                actual = int(row["n_trades"].values[0])
                paper = PAPER_TRADE_COUNTS[ticker][strat]
                match = "✓" if actual == paper else f"✗ (diff={actual-paper:+d})"
                print(f"  {ticker} Strategy {strat}: actual={actual}, paper={paper} {match}")

    # Generate equity curve plots
    logger.info("Generating equity curve plots")
    _plot_equity_curves(all_results, RESULTS_DIR)

    # Save test returns for downstream experiments
    returns_path = os.path.join(RESULTS_DIR, "exp1_test_returns.pkl")
    returns_df_dict = {}
    for ticker, strat_returns in all_test_returns.items():
        for strat, ret in strat_returns.items():
            returns_df_dict[f"{ticker}_{strat}"] = ret
    pd.DataFrame(returns_df_dict).to_pickle(returns_path)
    logger.info("Test returns saved to %s", returns_path)

    return all_results, all_test_returns, metrics_df


def _plot_equity_curves(
    all_results: dict,
    results_dir: str,
) -> None:
    """Generate equity curve comparison plots for each ticker."""
    colors = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c"}
    labels = {
        "A": "Strategy A (MACD)",
        "B": "Strategy B (MACD+λ)",
        "C": "Strategy C (VP-MACD+λ)",
    }

    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    fig.suptitle(
        "Equity Curves: Out-of-Sample Test Period (2023-2026)",
        fontsize=14, fontweight="bold",
    )

    for ax, ticker in zip(axes, ["SPY", "QQQ", "DIA"]):
        for strat in ["A", "B", "C"]:
            result = all_results[ticker][strat]
            equity = result.equity_curve / INITIAL_CAPITAL * 100  # normalize to 100
            ax.plot(equity.index, equity.values, color=colors[strat],
                    label=labels[strat], linewidth=1.5)

        ax.set_title(f"{ticker}", fontsize=12)
        ax.set_ylabel("Portfolio Value (base=100)")
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("Date")

    plt.tight_layout()
    plot_path = os.path.join(results_dir, "exp1_equity_curves.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Equity curves saved to %s", plot_path)

    # Individual ticker plots with drawdown
    for ticker in ["SPY", "QQQ", "DIA"]:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        fig.suptitle(f"{ticker}: Strategy Comparison (Test Period)", fontsize=13)

        for strat in ["A", "B", "C"]:
            result = all_results[ticker][strat]
            equity = result.equity_curve / INITIAL_CAPITAL * 100
            ax1.plot(equity.index, equity.values, color=colors[strat],
                     label=labels[strat], linewidth=1.5)

            # Drawdown
            running_peak = equity.cummax()
            drawdown = (equity - running_peak) / running_peak * 100
            ax2.fill_between(drawdown.index, drawdown.values, 0,
                             alpha=0.3, color=colors[strat], label=labels[strat])

        ax1.set_ylabel("Portfolio Value (base=100)")
        ax1.legend(loc="upper left", fontsize=9)
        ax1.grid(True, alpha=0.3)
        ax2.set_ylabel("Drawdown (%)")
        ax2.set_xlabel("Date")
        ax2.legend(loc="lower left", fontsize=9)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = os.path.join(results_dir, f"exp1_{ticker}_equity_drawdown.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    run_experiment_1()
