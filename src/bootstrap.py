"""
Circular block bootstrap for robustness testing of return differences.

Implements the paper's circular block bootstrap with:
- Block length l = 5
- Number of replications B = 1000
- One-sided p-value: fraction of bootstrap means <= 0

Custom implementation — Context7 found no library equivalent for circular block bootstrap.
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BLOCK_LENGTH = 5
N_BOOT = 1000


def circular_block_bootstrap_mean(
    diff: np.ndarray,
    block_length: int = BLOCK_LENGTH,
    n_boot: int = N_BOOT,
    rng_seed: Optional[int] = 42,
) -> Tuple[float, np.ndarray, float]:
    """
    Circular block bootstrap for the mean of a difference series.

    Procedure:
    1. For each bootstrap replication, randomly select starting indices
       uniformly from {0, ..., T-1}.
    2. Take consecutive blocks of length l, wrapping around circularly.
    3. Concatenate blocks to reach length T, truncate to exactly T.
    4. Compute bootstrap sample mean.
    5. One-sided p-value = fraction of bootstrap means <= 0.

    Note: This is an empirical bootstrap (not null-centered).
    The p-value is descriptive of the resampled mass at non-positive means.

    Parameters
    ----------
    diff : np.ndarray
        Return difference series D_t.
    block_length : int
        Block length l (default 5, as specified in paper).
    n_boot : int
        Number of bootstrap replications (default 1000, as specified in paper).
    rng_seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    tuple
        (observed_mean, bootstrap_means_array, one_sided_p_value)
    """
    rng = np.random.default_rng(rng_seed)
    d = np.asarray(diff, dtype=float)
    d = d[~np.isnan(d)]
    T = len(d)

    if T == 0:
        return np.nan, np.array([]), np.nan

    observed_mean = float(np.mean(d))
    n_blocks_needed = int(np.ceil(T / block_length))

    boot_means = np.zeros(n_boot)
    for b in range(n_boot):
        # Draw random starting indices
        starts = rng.integers(0, T, size=n_blocks_needed)
        # Build resampled series by circular wrapping
        resampled = []
        for s in starts:
            for j in range(block_length):
                resampled.append(d[(s + j) % T])
        # Truncate to exactly T
        resampled = np.array(resampled[:T])
        boot_means[b] = np.mean(resampled)

    # One-sided p-value: fraction of bootstrap means <= 0
    p_value = float(np.mean(boot_means <= 0))

    logger.debug(
        "Bootstrap: obs_mean=%.6f, p_value=%.4f, T=%d, l=%d, B=%d",
        observed_mean, p_value, T, block_length, n_boot,
    )

    return observed_mean, boot_means, p_value


def run_bootstrap_tests(
    diff_series: Dict[str, pd.Series],
    block_length: int = BLOCK_LENGTH,
    n_boot: int = N_BOOT,
    rng_seed: int = 42,
) -> pd.DataFrame:
    """
    Run circular block bootstrap for multiple difference series.

    Parameters
    ----------
    diff_series : dict
        Mapping from label (e.g., 'SPY_Pair1') to difference series.
    block_length : int
        Block length for bootstrap.
    n_boot : int
        Number of bootstrap replications.
    rng_seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Results with columns: label, obs_mean, p_value, significant_5pct.
    """
    rows = []
    for label, diff in diff_series.items():
        d = diff.dropna().values
        obs_mean, boot_means, p_val = circular_block_bootstrap_mean(
            d, block_length=block_length, n_boot=n_boot, rng_seed=rng_seed
        )
        rows.append({
            "label": label,
            "obs_mean": round(obs_mean, 6) if not np.isnan(obs_mean) else np.nan,
            "p_value": round(p_val, 4) if not np.isnan(p_val) else np.nan,
            "significant_5pct": bool(p_val < 0.05) if not np.isnan(p_val) else False,
            "n_obs": len(d),
            "_boot_means": boot_means,
        })
        logger.info(
            "%s: obs_mean=%.6f, bootstrap p=%.4f, significant=%s",
            label, obs_mean, p_val, p_val < 0.05 if not np.isnan(p_val) else "N/A",
        )

    return pd.DataFrame(rows)


def run_all_bootstrap_tests(
    test_returns: Dict[str, Dict[str, pd.Series]],
    block_length: int = BLOCK_LENGTH,
    n_boot: int = N_BOOT,
    rng_seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Run circular block bootstrap for all ticker-pair combinations.

    Parameters
    ----------
    test_returns : dict
        Nested dict: {ticker: {'A': series, 'B': series, 'C': series}}.
    block_length : int
        Block length.
    n_boot : int
        Number of replications.
    rng_seed : int
        Random seed.

    Returns
    -------
    tuple
        (results_df, boot_means_dict) where boot_means_dict maps label to array.
    """
    diff_series = {}
    for ticker, strat_returns in test_returns.items():
        common_idx = (
            strat_returns["A"].index
            .intersection(strat_returns["B"].index)
            .intersection(strat_returns["C"].index)
        )
        ra = strat_returns["A"].reindex(common_idx)
        rb = strat_returns["B"].reindex(common_idx)
        rc = strat_returns["C"].reindex(common_idx)

        diff_series[f"{ticker}_Pair1_B_vs_A"] = rb - ra
        diff_series[f"{ticker}_Pair2_C_vs_A"] = rc - ra
        diff_series[f"{ticker}_Pair3_C_vs_B"] = rc - rb

    results_df = run_bootstrap_tests(
        diff_series, block_length=block_length, n_boot=n_boot, rng_seed=rng_seed
    )

    # Extract boot means for plotting
    boot_means_dict = {}
    for _, row in results_df.iterrows():
        boot_means_dict[row["label"]] = row["_boot_means"]

    results_df = results_df.drop(columns=["_boot_means"])
    return results_df, boot_means_dict
