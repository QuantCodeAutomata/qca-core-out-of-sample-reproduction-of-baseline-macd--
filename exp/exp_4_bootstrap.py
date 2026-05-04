"""
Experiment 4: Circular Block Bootstrap Robustness Test.

Tests whether observed mean return advantages remain significant when
serial dependence is preserved through circular block resampling.

Parameters: 1000 resamples, block length 5 (paper-specified).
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

from src.bootstrap import run_all_bootstrap_tests, BLOCK_LENGTH, N_BOOT
from exp.exp_1_core_reproduction import run_experiment_1

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# Paper-published bootstrap results for validation
PAPER_BOOTSTRAP = {
    "SPY_Pair1_B_vs_A": {"obs_mean": 0.0004, "p_value": 0.024},
    "QQQ_Pair2_C_vs_A": {"obs_mean": 0.0006, "p_value": 0.039},
    "DIA_Pair3_C_vs_B": {"obs_mean": 0.0004, "p_value": 0.028},
}


def run_experiment_4(test_returns: dict = None):
    """
    Run circular block bootstrap robustness tests.

    Parameters
    ----------
    test_returns : dict, optional
        Pre-computed test returns from Experiment 1.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("EXPERIMENT 4: Circular Block Bootstrap")
    logger.info("Block length: %d, Replications: %d", BLOCK_LENGTH, N_BOOT)
    logger.info("=" * 60)

    # Get test returns
    if test_returns is None:
        logger.info("Running Experiment 1 to generate test returns...")
        _, test_returns, _ = run_experiment_1()

    # Run bootstrap tests
    logger.info("Running circular block bootstrap (B=%d, l=%d)...", N_BOOT, BLOCK_LENGTH)
    results_df, boot_means_dict = run_all_bootstrap_tests(
        test_returns,
        block_length=BLOCK_LENGTH,
        n_boot=N_BOOT,
        rng_seed=42,
    )

    # Save results
    results_path = os.path.join(RESULTS_DIR, "exp4_bootstrap_results.csv")
    results_df.to_csv(results_path, index=False)
    logger.info("Bootstrap results saved to %s", results_path)

    # Print results
    print("\n" + "=" * 80)
    print(f"EXPERIMENT 4: Circular Block Bootstrap (l={BLOCK_LENGTH}, B={N_BOOT})")
    print("=" * 80)
    print(f"\n{'Label':<30} {'Obs Mean':>12} {'p-value':>10} {'Sig@5%':>8} {'N obs':>8}")
    print("-" * 70)
    for _, row in results_df.iterrows():
        sig = "✓" if row["significant_5pct"] else ""
        print(
            f"{row['label']:<30} {row['obs_mean']:>12.6f} "
            f"{row['p_value']:>10.4f} {sig:>8} {row['n_obs']:>8}"
        )

    # Validation against paper
    print("\n" + "=" * 60)
    print("VALIDATION AGAINST PAPER BOOTSTRAP RESULTS")
    print("=" * 60)
    _validate_bootstrap(results_df)

    # Generate bootstrap distribution plots for significant cases
    logger.info("Generating bootstrap distribution plots")
    _plot_bootstrap_distributions(results_df, boot_means_dict, RESULTS_DIR)

    return results_df, boot_means_dict


def _validate_bootstrap(results_df: pd.DataFrame) -> None:
    """Compare bootstrap results against paper's published values."""
    print(f"\n{'Label':<30} {'Computed Mean':>14} {'Paper Mean':>12} {'Computed p':>12} {'Paper p':>10}")
    print("-" * 80)

    for label, paper in PAPER_BOOTSTRAP.items():
        row = results_df[results_df["label"] == label]
        if len(row) == 0:
            print(f"{label:<30} {'N/A':>14} {paper['obs_mean']:>12.4f} {'N/A':>12} {paper['p_value']:>10.4f}")
            continue

        computed_mean = row["obs_mean"].values[0]
        computed_p = row["p_value"].values[0]
        print(
            f"{label:<30} {computed_mean:>14.6f} {paper['obs_mean']:>12.4f} "
            f"{computed_p:>12.4f} {paper['p_value']:>10.4f}"
        )

    print("\nExpected significant cases: SPY Pair1, QQQ Pair2, DIA Pair3")
    sig_cases = results_df[results_df["significant_5pct"]]["label"].tolist()
    print(f"Computed significant cases: {sig_cases}")


def _plot_bootstrap_distributions(
    results_df: pd.DataFrame,
    boot_means_dict: dict,
    results_dir: str,
) -> None:
    """Plot bootstrap mean distributions for all pairs."""
    # Identify significant cases for highlighted plots
    sig_labels = results_df[results_df["significant_5pct"]]["label"].tolist()
    paper_sig = list(PAPER_BOOTSTRAP.keys())

    # Plot all 9 combinations
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle(
        f"Bootstrap Mean Distributions (l={BLOCK_LENGTH}, B={N_BOOT})",
        fontsize=13, fontweight="bold",
    )

    tickers = ["SPY", "QQQ", "DIA"]
    pairs = ["Pair1_B_vs_A", "Pair2_C_vs_A", "Pair3_C_vs_B"]
    pair_labels = ["B vs A", "C vs A", "C vs B"]

    for i, ticker in enumerate(tickers):
        for j, (pair, pair_label) in enumerate(zip(pairs, pair_labels)):
            ax = axes[i][j]
            label = f"{ticker}_{pair}"

            if label not in boot_means_dict:
                ax.set_visible(False)
                continue

            boot_means = boot_means_dict[label]
            row = results_df[results_df["label"] == label]

            if len(row) == 0:
                ax.set_visible(False)
                continue

            obs_mean = row["obs_mean"].values[0]
            p_val = row["p_value"].values[0]
            is_sig = row["significant_5pct"].values[0]
            is_paper_sig = label in paper_sig

            color = "steelblue" if not is_sig else "darkgreen"
            ax.hist(boot_means, bins=40, color=color, alpha=0.7, edgecolor="white")
            ax.axvline(x=0, color="red", linestyle="--", linewidth=2, label="Zero")
            ax.axvline(x=obs_mean, color="orange", linestyle="-",
                       linewidth=2, label=f"Obs={obs_mean:.5f}")

            title = f"{ticker}: {pair_label}"
            if is_sig:
                title += " ✓"
            if is_paper_sig and not is_sig:
                title += " (paper sig)"
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Bootstrap Mean")
            ax.set_ylabel("Frequency")
            ax.legend(fontsize=7)
            ax.text(
                0.05, 0.95, f"p={p_val:.4f}",
                transform=ax.transAxes, fontsize=9,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            )
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(results_dir, "exp4_bootstrap_distributions.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Bootstrap distribution plots saved to %s", plot_path)

    # Detailed plots for paper-significant cases
    n_paper_sig = len(paper_sig)
    if n_paper_sig > 0:
        fig, axes = plt.subplots(1, n_paper_sig, figsize=(6 * n_paper_sig, 5))
        if n_paper_sig == 1:
            axes = [axes]
        fig.suptitle("Bootstrap Distributions: Paper-Significant Cases", fontsize=13)

        for ax, label in zip(axes, paper_sig):
            if label not in boot_means_dict:
                continue

            boot_means = boot_means_dict[label]
            row = results_df[results_df["label"] == label]
            if len(row) == 0:
                continue

            obs_mean = row["obs_mean"].values[0]
            p_val = row["p_value"].values[0]
            paper_data = PAPER_BOOTSTRAP[label]

            ax.hist(boot_means, bins=50, color="steelblue", alpha=0.7, edgecolor="white",
                    label="Bootstrap means")
            ax.axvline(x=0, color="red", linestyle="--", linewidth=2, label="Zero")
            ax.axvline(x=obs_mean, color="orange", linestyle="-",
                       linewidth=2, label=f"Obs mean={obs_mean:.5f}")
            ax.axvline(x=paper_data["obs_mean"], color="purple", linestyle=":",
                       linewidth=2, label=f"Paper mean={paper_data['obs_mean']:.4f}")

            ax.set_title(
                f"{label}\np={p_val:.4f} (paper={paper_data['p_value']:.3f})",
                fontsize=11,
            )
            ax.set_xlabel("Bootstrap Mean Return Difference")
            ax.set_ylabel("Frequency")
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = os.path.join(results_dir, "exp4_bootstrap_significant_cases.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Significant case plots saved to %s", plot_path)


if __name__ == "__main__":
    run_experiment_4()
