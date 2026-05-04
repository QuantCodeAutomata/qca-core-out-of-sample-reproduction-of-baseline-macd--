"""
Tests for circular block bootstrap module.

Validates:
- Bootstrap produces correct number of replications
- Circular wrapping works correctly
- P-values are in [0, 1]
- Significant results for clearly positive differences
- Reproducibility with fixed seed
"""

import numpy as np
import pandas as pd
import pytest

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.bootstrap import (
    BLOCK_LENGTH,
    N_BOOT,
    circular_block_bootstrap_mean,
    run_bootstrap_tests,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def positive_diff_array():
    """Clearly positive difference array."""
    np.random.seed(42)
    return np.random.normal(0.002, 0.005, 300)


@pytest.fixture
def zero_diff_array():
    """Zero-mean difference array."""
    np.random.seed(42)
    return np.random.normal(0.0, 0.005, 300)


# ─── Bootstrap Core Tests ─────────────────────────────────────────────────────

def test_bootstrap_returns_correct_n_boot(positive_diff_array):
    """Bootstrap returns exactly n_boot means."""
    _, boot_means, _ = circular_block_bootstrap_mean(
        positive_diff_array, block_length=5, n_boot=100, rng_seed=42
    )
    assert len(boot_means) == 100


def test_bootstrap_p_value_bounds(positive_diff_array, zero_diff_array):
    """Bootstrap p-values are in [0, 1]."""
    for arr in [positive_diff_array, zero_diff_array]:
        _, _, p = circular_block_bootstrap_mean(arr, n_boot=200, rng_seed=42)
        assert 0.0 <= p <= 1.0


def test_bootstrap_significant_for_positive_mean(positive_diff_array):
    """Bootstrap is significant for clearly positive mean difference."""
    _, _, p = circular_block_bootstrap_mean(
        positive_diff_array, block_length=5, n_boot=500, rng_seed=42
    )
    assert p < 0.05


def test_bootstrap_not_significant_for_zero_mean(zero_diff_array):
    """Bootstrap p-value is not very small for zero-mean series."""
    _, _, p = circular_block_bootstrap_mean(
        zero_diff_array, block_length=5, n_boot=500, rng_seed=42
    )
    # Should not be consistently significant
    assert p > 0.01  # Not extremely significant


def test_bootstrap_reproducible_with_seed(positive_diff_array):
    """Bootstrap produces same results with same seed."""
    _, means1, p1 = circular_block_bootstrap_mean(
        positive_diff_array, n_boot=100, rng_seed=42
    )
    _, means2, p2 = circular_block_bootstrap_mean(
        positive_diff_array, n_boot=100, rng_seed=42
    )
    assert np.allclose(means1, means2)
    assert p1 == p2


def test_bootstrap_different_seeds_different_results(positive_diff_array):
    """Different seeds produce different bootstrap distributions."""
    _, means1, _ = circular_block_bootstrap_mean(
        positive_diff_array, n_boot=100, rng_seed=42
    )
    _, means2, _ = circular_block_bootstrap_mean(
        positive_diff_array, n_boot=100, rng_seed=99
    )
    assert not np.allclose(means1, means2)


def test_bootstrap_observed_mean_correct(positive_diff_array):
    """Bootstrap returns correct observed mean."""
    obs_mean, _, _ = circular_block_bootstrap_mean(positive_diff_array, n_boot=10)
    expected = np.mean(positive_diff_array)
    assert abs(obs_mean - expected) < 1e-10


def test_bootstrap_circular_wrapping():
    """Circular wrapping works: blocks can wrap around end of series."""
    # Short series to force wrapping
    diff = np.array([0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007])
    obs_mean, boot_means, p = circular_block_bootstrap_mean(
        diff, block_length=5, n_boot=100, rng_seed=42
    )
    assert len(boot_means) == 100
    assert not np.any(np.isnan(boot_means))


def test_bootstrap_handles_nan_in_input():
    """Bootstrap handles NaN values by dropping them."""
    diff = np.array([0.001, np.nan, 0.002, 0.003, np.nan, 0.004])
    obs_mean, boot_means, p = circular_block_bootstrap_mean(diff, n_boot=50, rng_seed=42)
    assert not np.isnan(obs_mean)
    assert 0.0 <= p <= 1.0


def test_bootstrap_empty_input():
    """Bootstrap handles empty input gracefully."""
    obs_mean, boot_means, p = circular_block_bootstrap_mean(
        np.array([]), n_boot=100, rng_seed=42
    )
    assert np.isnan(obs_mean)
    assert np.isnan(p)


# ─── Bootstrap Tests Runner ───────────────────────────────────────────────────

def test_run_bootstrap_tests_structure():
    """run_bootstrap_tests returns DataFrame with correct structure."""
    np.random.seed(42)
    n = 200
    idx = pd.date_range("2023-01-01", periods=n, freq="B")
    diff_series = {
        "TEST_Pair1": pd.Series(np.random.normal(0.001, 0.005, n), index=idx),
        "TEST_Pair2": pd.Series(np.random.normal(0.0, 0.005, n), index=idx),
    }
    result = run_bootstrap_tests(diff_series, n_boot=100, rng_seed=42)
    assert len(result) == 2
    assert "label" in result.columns
    assert "obs_mean" in result.columns
    assert "p_value" in result.columns
    assert "significant_5pct" in result.columns


def test_run_bootstrap_tests_p_values_valid():
    """All p-values from run_bootstrap_tests are in [0, 1]."""
    np.random.seed(42)
    n = 100
    idx = pd.date_range("2023-01-01", periods=n, freq="B")
    diff_series = {
        f"pair_{i}": pd.Series(np.random.randn(n) * 0.01, index=idx)
        for i in range(3)
    }
    result = run_bootstrap_tests(diff_series, n_boot=50, rng_seed=42)
    valid_p = result["p_value"].dropna()
    assert (valid_p >= 0).all() and (valid_p <= 1).all()


# ─── Paper Parameter Tests ────────────────────────────────────────────────────

def test_paper_block_length():
    """Paper specifies block length = 5."""
    assert BLOCK_LENGTH == 5


def test_paper_n_boot():
    """Paper specifies 1000 bootstrap replications."""
    assert N_BOOT == 1000
