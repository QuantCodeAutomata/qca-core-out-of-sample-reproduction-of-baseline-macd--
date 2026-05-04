"""
Tests for indicator computation: MACD and VP-MACD.

Validates:
- EMA formula correctness
- MACD line and signal line properties
- VP-MACD construction with various sigma modes
- Signal generation logic for all three strategies
"""

import numpy as np
import pandas as pd
import pytest

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.indicators import (
    compute_ema,
    compute_macd,
    compute_vp_macd,
    generate_strategy_a_signals,
    generate_strategy_b_signals,
    generate_strategy_c_signals,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_close():
    """Synthetic close price series (100 days, trending up)."""
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(100) * 0.5)
    return pd.Series(prices, index=pd.date_range("2020-01-01", periods=100, freq="B"))


@pytest.fixture
def sample_ohlcv():
    """Synthetic OHLCV DataFrame (200 days)."""
    np.random.seed(42)
    n = 200
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    open_ = close * (1 + np.random.randn(n) * 0.002)
    high = np.maximum(close, open_) * (1 + np.abs(np.random.randn(n) * 0.003))
    low = np.minimum(close, open_) * (1 - np.abs(np.random.randn(n) * 0.003))
    volume = np.random.randint(1_000_000, 10_000_000, n).astype(float)

    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "Open": open_,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": volume,
    }, index=idx)


# ─── EMA Tests ───────────────────────────────────────────────────────────────

def test_ema_length(sample_close):
    """EMA output has same length as input."""
    ema = compute_ema(sample_close, span=12)
    assert len(ema) == len(sample_close)


def test_ema_first_value(sample_close):
    """EMA first value equals first input value (adjust=False seeding)."""
    ema = compute_ema(sample_close, span=12)
    assert abs(ema.iloc[0] - sample_close.iloc[0]) < 1e-10


def test_ema_convergence():
    """EMA of constant series equals the constant."""
    const = pd.Series([50.0] * 50)
    ema = compute_ema(const, span=12)
    assert abs(ema.iloc[-1] - 50.0) < 1e-10


def test_ema_alpha_formula():
    """Verify EMA formula: EMA_t = alpha*x_t + (1-alpha)*EMA_{t-1}."""
    prices = pd.Series([100.0, 102.0, 101.0, 103.0, 105.0])
    span = 3
    alpha = 2 / (span + 1)  # = 0.5

    ema = compute_ema(prices, span=span)

    # Manual computation
    manual = [prices.iloc[0]]
    for i in range(1, len(prices)):
        manual.append(alpha * prices.iloc[i] + (1 - alpha) * manual[-1])

    for i, (computed, expected) in enumerate(zip(ema.values, manual)):
        assert abs(computed - expected) < 1e-10, f"EMA mismatch at index {i}"


# ─── MACD Tests ──────────────────────────────────────────────────────────────

def test_macd_output_length(sample_close):
    """MACD and signal line have same length as input."""
    macd, signal = compute_macd(sample_close)
    assert len(macd) == len(sample_close)
    assert len(signal) == len(sample_close)


def test_macd_no_nan_after_warmup(sample_close):
    """MACD has no NaN after warm-up period (slow EMA = 26 + signal = 9 = 35)."""
    macd, signal = compute_macd(sample_close)
    # After warm-up, no NaN expected (pandas ewm with adjust=False fills from start)
    assert not macd.isna().any(), "MACD line contains NaN"
    assert not signal.isna().any(), "Signal line contains NaN"


def test_macd_signal_is_ema_of_macd(sample_close):
    """Signal line equals EMA_9 of MACD line."""
    macd, signal = compute_macd(sample_close)
    expected_signal = compute_ema(macd, span=9)
    pd.testing.assert_series_equal(signal, expected_signal, check_names=False)


def test_macd_fast_minus_slow(sample_close):
    """MACD line equals EMA_12 - EMA_26."""
    macd, _ = compute_macd(sample_close)
    ema12 = compute_ema(sample_close, 12)
    ema26 = compute_ema(sample_close, 26)
    expected = ema12 - ema26
    pd.testing.assert_series_equal(macd, expected, check_names=False)


# ─── VP-MACD Tests ───────────────────────────────────────────────────────────

def test_vp_macd_output_length(sample_ohlcv):
    """VP-MACD outputs have same length as input."""
    vp_macd, vp_signal, p_star = compute_vp_macd(sample_ohlcv)
    assert len(vp_macd) == len(sample_ohlcv)
    assert len(vp_signal) == len(sample_ohlcv)
    assert len(p_star) == len(sample_ohlcv)


def test_vp_macd_sigma_modes(sample_ohlcv):
    """VP-MACD computes without error for all sigma modes."""
    for mode in ["rolling_range_std", "normalized_range", "rolling_return_std"]:
        vp_macd, vp_signal, p_star = compute_vp_macd(sample_ohlcv, sigma_mode=mode)
        assert len(vp_macd) == len(sample_ohlcv), f"Length mismatch for sigma_mode={mode}"
        assert not vp_macd.isna().all(), f"All NaN for sigma_mode={mode}"


def test_vp_macd_zero_range_guard(sample_ohlcv):
    """VP-MACD handles zero High-Low range without error."""
    ohlcv_copy = sample_ohlcv.copy()
    # Force zero range on some rows
    ohlcv_copy.loc[ohlcv_copy.index[5:10], "High"] = ohlcv_copy.loc[ohlcv_copy.index[5:10], "Low"]
    vp_macd, vp_signal, p_star = compute_vp_macd(ohlcv_copy)
    assert not np.any(np.isinf(vp_macd.values)), "VP-MACD contains Inf values"


def test_vp_macd_different_n_values(sample_ohlcv):
    """VP-MACD produces different results for different N values."""
    vp1, _, _ = compute_vp_macd(sample_ohlcv, n=5)
    vp2, _, _ = compute_vp_macd(sample_ohlcv, n=20)
    # They should differ (different lookback windows)
    assert not np.allclose(vp1.dropna().values, vp2.dropna().values, atol=1e-10)


def test_vp_macd_p_star_positive(sample_ohlcv):
    """Adjusted price P_t* should be positive (prices are positive)."""
    _, _, p_star = compute_vp_macd(sample_ohlcv)
    p_star_valid = p_star.dropna()
    assert (p_star_valid > 0).all(), "P_t* contains non-positive values"


# ─── Signal Generation Tests ─────────────────────────────────────────────────

def test_strategy_a_signals_boolean(sample_close):
    """Strategy A signals are boolean series."""
    macd, signal = compute_macd(sample_close)
    buy, sell = generate_strategy_a_signals(macd, signal)
    assert buy.dtype == bool
    assert sell.dtype == bool


def test_strategy_a_no_simultaneous_signals(sample_close):
    """Strategy A cannot have buy and sell on the same day."""
    macd, signal = compute_macd(sample_close)
    buy, sell = generate_strategy_a_signals(macd, signal)
    assert not (buy & sell).any(), "Simultaneous buy and sell signals found"


def test_strategy_b_lambda_1_equals_strategy_a(sample_close):
    """Strategy B with lambda=1.0 should equal Strategy A."""
    macd, signal = compute_macd(sample_close)
    buy_a, sell_a = generate_strategy_a_signals(macd, signal)
    buy_b, sell_b = generate_strategy_b_signals(macd, signal, lam=1.0)
    pd.testing.assert_series_equal(buy_a, buy_b, check_names=False)
    pd.testing.assert_series_equal(sell_a, sell_b, check_names=False)


def test_strategy_b_lower_lambda_more_signals(sample_close):
    """Lower lambda in Strategy B should generally produce more or equal buy signals."""
    macd, signal = compute_macd(sample_close)
    buy_high, _ = generate_strategy_b_signals(macd, signal, lam=1.0)
    buy_low, _ = generate_strategy_b_signals(macd, signal, lam=0.80)
    # Lower lambda relaxes buy condition, so should have >= signals
    assert buy_low.sum() >= buy_high.sum()


def test_strategy_c_signals_boolean(sample_ohlcv):
    """Strategy C signals are boolean series."""
    vp_macd, vp_signal, _ = compute_vp_macd(sample_ohlcv)
    buy, sell = generate_strategy_c_signals(vp_macd, vp_signal, lam=0.90)
    assert buy.dtype == bool
    assert sell.dtype == bool


def test_strategy_c_no_simultaneous_signals(sample_ohlcv):
    """Strategy C cannot have buy and sell on the same day."""
    vp_macd, vp_signal, _ = compute_vp_macd(sample_ohlcv)
    buy, sell = generate_strategy_c_signals(vp_macd, vp_signal, lam=0.90)
    assert not (buy & sell).any()


def test_strategy_signals_length_matches_input(sample_close):
    """All signal series have same length as input."""
    macd, signal = compute_macd(sample_close)
    buy_a, sell_a = generate_strategy_a_signals(macd, signal)
    buy_b, sell_b = generate_strategy_b_signals(macd, signal, lam=0.90)
    for s in [buy_a, sell_a, buy_b, sell_b]:
        assert len(s) == len(sample_close)


# ─── Edge Case Tests ─────────────────────────────────────────────────────────

def test_ema_single_value():
    """EMA of single-element series returns that element."""
    s = pd.Series([42.0])
    ema = compute_ema(s, span=12)
    assert abs(ema.iloc[0] - 42.0) < 1e-10


def test_macd_constant_price():
    """MACD of constant price series is zero."""
    const = pd.Series([100.0] * 50)
    macd, signal = compute_macd(const)
    assert np.allclose(macd.values, 0.0, atol=1e-10)
    assert np.allclose(signal.values, 0.0, atol=1e-10)


def test_vp_macd_minimum_data(sample_ohlcv):
    """VP-MACD handles minimum data (n+1 rows) without crashing."""
    small_df = sample_ohlcv.iloc[:30].copy()
    vp_macd, vp_signal, p_star = compute_vp_macd(small_df, n=5)
    assert len(vp_macd) == 30
