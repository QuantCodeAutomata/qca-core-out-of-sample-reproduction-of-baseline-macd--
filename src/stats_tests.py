"""
Statistical significance tests for strategy return comparisons.

Implements:
1. Standard one-sided t-test (iid assumption)
2. Newey-West HAC-adjusted one-sided t-test

Tests H0: mean(D) <= 0 vs H1: mean(D) > 0 for difference series D = R_new - R_old.

Using statsmodels for HAC covariance — Context7 confirmed.
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm

logger = logging.getLogger(__name__)

# Newey-West lag selection: floor(4 * (T/100)^(2/9))
# This is a standard automatic bandwidth rule
def newey_west_lag(T: int) -> int:
    """
    Compute Newey-West lag using the rule floor(4 * (T/100)^(2/9)).

    Parameters
    ----------
    T : int
        Sample size.

    Returns
    -------
    int
        Number of lags.
    """
    return max(1, int(np.floor(4 * (T / 100) ** (2 / 9))))


def one_sided_ttest(
    diff: pd.Series,
    alternative: str = "greater",
) -> Tuple[float, float, int]:
    """
    Standard one-sided t-test under iid assumption.

    H0: mean(D) <= 0, H1: mean(D) > 0

    Parameters
    ----------
    diff : pd.Series
        Return difference series D_t = R_new_t - R_old_t.
    alternative : str
        'greater' for H1: mean > 0.

    Returns
    -------
    tuple
        (t_statistic, p_value_one_sided, n_obs)
    """
    d = diff.dropna()
    n = len(d)
    if n < 2:
        return np.nan, np.nan, n

    t_stat, p_two_sided = stats.ttest_1samp(d, popmean=0.0)

    if alternative == "greater":
        # One-sided p-value for H1: mean > 0
        p_one_sided = p_two_sided / 2 if t_stat > 0 else 1 - p_two_sided / 2
    else:
        p_one_sided = p_two_sided / 2 if t_stat < 0 else 1 - p_two_sided / 2

    return float(t_stat), float(p_one_sided), n


def newey_west_ttest(
    diff: pd.Series,
    alternative: str = "greater",
    lag: Optional[int] = None,
) -> Tuple[float, float, int, int]:
    """
    Newey-West HAC-adjusted one-sided t-test.

    Fits constant-only OLS: D_t = alpha + e_t
    Uses HAC covariance for robust inference.

    H0: alpha <= 0, H1: alpha > 0

    Parameters
    ----------
    diff : pd.Series
        Return difference series.
    alternative : str
        'greater' for H1: mean > 0.
    lag : int, optional
        Newey-West lag. If None, uses automatic rule floor(4*(T/100)^(2/9)).

    Returns
    -------
    tuple
        (t_statistic, p_value_one_sided, n_obs, lag_used)
    """
    d = diff.dropna().values
    n = len(d)
    if n < 2:
        return np.nan, np.nan, n, 0

    if lag is None:
        lag = newey_west_lag(n)

    # Constant-only OLS: D_t = alpha + e_t
    X = np.ones((n, 1))
    model = sm.OLS(d, X)
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": lag})

    t_stat = float(res.tvalues[0])
    # One-sided p-value from t-distribution with n-1 degrees of freedom
    df_resid = n - 1
    if alternative == "greater":
        p_one_sided = float(stats.t.sf(t_stat, df=df_resid))
    else:
        p_one_sided = float(stats.t.cdf(t_stat, df=df_resid))

    return t_stat, p_one_sided, n, lag


def run_pairwise_tests(
    returns_a: pd.Series,
    returns_b: pd.Series,
    returns_c: pd.Series,
    ticker: str = "",
) -> pd.DataFrame:
    """
    Run all three pairwise strategy comparisons for a single ticker.

    Pairs:
    - Pair 1: B vs A (D1 = R_B - R_A)
    - Pair 2: C vs A (D2 = R_C - R_A)
    - Pair 3: C vs B (D3 = R_C - R_B)

    Parameters
    ----------
    returns_a : pd.Series
        Daily returns for Strategy A.
    returns_b : pd.Series
        Daily returns for Strategy B.
    returns_c : pd.Series
        Daily returns for Strategy C.
    ticker : str
        Ticker name for logging.

    Returns
    -------
    pd.DataFrame
        Test results with columns: pair, mean_diff, t_stat, p_value,
        nw_t_stat, nw_p_value, n_obs, nw_lag, significant_5pct, nw_significant_5pct.
    """
    # Align on common dates
    common_idx = returns_a.index.intersection(returns_b.index).intersection(returns_c.index)
    ra = returns_a.reindex(common_idx)
    rb = returns_b.reindex(common_idx)
    rc = returns_c.reindex(common_idx)

    pairs = {
        "Pair1_B_vs_A": rb - ra,
        "Pair2_C_vs_A": rc - ra,
        "Pair3_C_vs_B": rc - rb,
    }

    rows = []
    for pair_name, diff in pairs.items():
        diff_clean = diff.dropna()
        mean_diff = float(diff_clean.mean())

        t_stat, p_val, n_obs = one_sided_ttest(diff_clean)
        nw_t, nw_p, nw_n, nw_lag = newey_west_ttest(diff_clean)

        row = {
            "ticker": ticker,
            "pair": pair_name,
            "mean_diff": round(mean_diff, 6),
            "t_stat": round(t_stat, 4) if not np.isnan(t_stat) else np.nan,
            "p_value": round(p_val, 4) if not np.isnan(p_val) else np.nan,
            "nw_t_stat": round(nw_t, 4) if not np.isnan(nw_t) else np.nan,
            "nw_p_value": round(nw_p, 4) if not np.isnan(nw_p) else np.nan,
            "n_obs": n_obs,
            "nw_lag": nw_lag,
            "significant_5pct": bool(p_val < 0.05) if not np.isnan(p_val) else False,
            "nw_significant_5pct": bool(nw_p < 0.05) if not np.isnan(nw_p) else False,
        }
        rows.append(row)

        logger.info(
            "%s %s: mean_diff=%.6f, t=%.4f (p=%.4f), NW_t=%.4f (p=%.4f), lag=%d",
            ticker, pair_name, mean_diff, t_stat, p_val, nw_t, nw_p, nw_lag,
        )

    return pd.DataFrame(rows)


def run_all_tests(
    test_returns: Dict[str, Dict[str, pd.Series]],
) -> pd.DataFrame:
    """
    Run pairwise tests for all tickers.

    Parameters
    ----------
    test_returns : dict
        Nested dict: {ticker: {'A': series, 'B': series, 'C': series}}.

    Returns
    -------
    pd.DataFrame
        Combined test results for all tickers.
    """
    all_rows = []
    for ticker, strat_returns in test_returns.items():
        df = run_pairwise_tests(
            returns_a=strat_returns["A"],
            returns_b=strat_returns["B"],
            returns_c=strat_returns["C"],
            ticker=ticker,
        )
        all_rows.append(df)

    return pd.concat(all_rows, ignore_index=True)
