"""
Tests for statistical significance testing module.

Validates:
- One-sided t-test p-values are in [0, 1]
- Newey-West HAC test produces valid results
- Lag selection formula
- Pairwise test structure
"""

import numpy as np
import pandas as pd
import pytest

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.stats_tests import (
    newey_west_lag,
    newey_west_ttest,
    one_sided_ttest,
    run_pairwise_tests,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def positive_diff():
    """Clearly positive difference series (should be significant)."""
    np.random.seed(42)
    return pd.Series(np.random.normal(0.001, 0.005, 500))


@pytest.fixture
def zero_diff():
    """Zero-mean difference series (should not be significant)."""
    np.random.seed(42)
    return pd.Series(np.random.normal(0.0, 0.005, 500))


@pytest.fixture
def negative_diff():
    """Clearly negative difference series (should not be significant for H1: mean > 0)."""
    np.random.seed(42)
    return pd.Series(np.random.normal(-0.001, 0.005, 500))


# ─── Newey-West Lag Tests ─────────────────────────────────────────────────────

def test_nw_lag_formula():
    """Newey-West lag uses floor(4 * (T/100)^(2/9))."""
    T = 791
    expected = int(np.floor(4 * (T / 100) ** (2 / 9)))
    assert newey_west_lag(T) == expected


def test_nw_lag_minimum_one():
    """Newey-West lag is at least 1."""
    assert newey_west_lag(1) >= 1
    assert newey_west_lag(10) >= 1


def test_nw_lag_increases_with_sample():
    """Newey-West lag increases with sample size."""
    assert newey_west_lag(100) <= newey_west_lag(500)
    assert newey_west_lag(500) <= newey_west_lag(1000)


# ─── One-Sided t-Test Tests ───────────────────────────────────────────────────

def test_ttest_p_value_bounds(positive_diff, zero_diff, negative_diff):
    """One-sided t-test p-values are in [0, 1]."""
    for diff in [positive_diff, zero_diff, negative_diff]:
        _, p, _ = one_sided_ttest(diff)
        assert 0.0 <= p <= 1.0


def test_ttest_significant_for_positive_mean(positive_diff):
    """One-sided t-test is significant for clearly positive mean."""
    _, p, _ = one_sided_ttest(positive_diff)
    assert p < 0.05


def test_ttest_not_significant_for_negative_mean(negative_diff):
    """One-sided t-test is not significant for negative mean (H1: mean > 0)."""
    _, p, _ = one_sided_ttest(negative_diff)
    assert p > 0.5


def test_ttest_returns_sample_size(positive_diff):
    """One-sided t-test returns correct sample size."""
    _, _, n = one_sided_ttest(positive_diff)
    assert n == len(positive_diff)


def test_ttest_handles_short_series():
    """One-sided t-test handles very short series."""
    diff = pd.Series([0.001, 0.002])
    t, p, n = one_sided_ttest(diff)
    assert n == 2
    assert 0.0 <= p <= 1.0


def test_ttest_nan_for_single_obs():
    """One-sided t-test returns NaN for single observation."""
    diff = pd.Series([0.001])
    t, p, n = one_sided_ttest(diff)
    assert np.isnan(t) or np.isnan(p)


# ─── Newey-West HAC Test Tests ────────────────────────────────────────────────

def test_nw_ttest_p_value_bounds(positive_diff, zero_diff):
    """Newey-West p-values are in [0, 1]."""
    for diff in [positive_diff, zero_diff]:
        _, p, _, _ = newey_west_ttest(diff)
        assert 0.0 <= p <= 1.0


def test_nw_ttest_significant_for_positive_mean(positive_diff):
    """Newey-West test is significant for clearly positive mean."""
    _, p, _, _ = newey_west_ttest(positive_diff)
    assert p < 0.05


def test_nw_ttest_returns_lag(positive_diff):
    """Newey-West test returns the lag used."""
    _, _, _, lag = newey_west_ttest(positive_diff)
    assert lag >= 1


def test_nw_ttest_custom_lag(positive_diff):
    """Newey-West test uses custom lag when provided."""
    _, _, _, lag = newey_west_ttest(positive_diff, lag=3)
    assert lag == 3


def test_nw_ttest_handles_short_series():
    """Newey-West test handles short series."""
    diff = pd.Series(np.random.normal(0.001, 0.01, 20))
    t, p, n, lag = newey_west_ttest(diff)
    assert 0.0 <= p <= 1.0


# ─── Pairwise Test Structure Tests ───────────────────────────────────────────

def test_pairwise_tests_returns_three_rows():
    """Pairwise tests return exactly 3 rows (one per pair)."""
    np.random.seed(42)
    n = 200
    ra = pd.Series(np.random.normal(0.0005, 0.01, n),
                   index=pd.date_range("2023-01-01", periods=n, freq="B"))
    rb = pd.Series(np.random.normal(0.0008, 0.01, n),
                   index=pd.date_range("2023-01-01", periods=n, freq="B"))
    rc = pd.Series(np.random.normal(0.0006, 0.01, n),
                   index=pd.date_range("2023-01-01", periods=n, freq="B"))

    result = run_pairwise_tests(ra, rb, rc, ticker="TEST")
    assert len(result) == 3


def test_pairwise_tests_pair_names():
    """Pairwise tests have correct pair names."""
    np.random.seed(42)
    n = 100
    idx = pd.date_range("2023-01-01", periods=n, freq="B")
    ra = pd.Series(np.random.randn(n) * 0.01, index=idx)
    rb = pd.Series(np.random.randn(n) * 0.01, index=idx)
    rc = pd.Series(np.random.randn(n) * 0.01, index=idx)

    result = run_pairwise_tests(ra, rb, rc)
    pairs = result["pair"].tolist()
    assert "Pair1_B_vs_A" in pairs
    assert "Pair2_C_vs_A" in pairs
    assert "Pair3_C_vs_B" in pairs


def test_pairwise_tests_columns():
    """Pairwise tests return required columns."""
    np.random.seed(42)
    n = 100
    idx = pd.date_range("2023-01-01", periods=n, freq="B")
    ra = pd.Series(np.random.randn(n) * 0.01, index=idx)
    rb = pd.Series(np.random.randn(n) * 0.01, index=idx)
    rc = pd.Series(np.random.randn(n) * 0.01, index=idx)

    result = run_pairwise_tests(ra, rb, rc)
    required = ["pair", "mean_diff", "t_stat", "p_value", "nw_t_stat", "nw_p_value",
                "n_obs", "significant_5pct", "nw_significant_5pct"]
    for col in required:
        assert col in result.columns, f"Missing column: {col}"


def test_pairwise_p_values_in_bounds():
    """All pairwise p-values are in [0, 1]."""
    np.random.seed(42)
    n = 200
    idx = pd.date_range("2023-01-01", periods=n, freq="B")
    ra = pd.Series(np.random.randn(n) * 0.01, index=idx)
    rb = pd.Series(np.random.randn(n) * 0.01, index=idx)
    rc = pd.Series(np.random.randn(n) * 0.01, index=idx)

    result = run_pairwise_tests(ra, rb, rc)
    for col in ["p_value", "nw_p_value"]:
        valid = result[col].dropna()
        assert (valid >= 0).all() and (valid <= 1).all()
