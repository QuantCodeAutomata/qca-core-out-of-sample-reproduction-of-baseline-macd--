"""
Tests for lambda calibration module.

Validates:
- Lambda grid covers [0.80, 1.00] in steps of 0.02
- Published lambda values are correct
- Calibration tables have correct structure
- Diagnostic selection returns valid lambda
"""

import numpy as np
import pandas as pd
import pytest

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.calibration import (
    LAMBDA_GRID,
    PUBLISHED_LAMBDAS,
    calibrate_lambda_b,
    get_published_lambda,
    select_lambda_diagnostic,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_ohlcv():
    """Synthetic OHLCV for calibration testing (300 days)."""
    np.random.seed(123)
    n = 300
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    open_ = close * (1 + np.random.randn(n) * 0.002)
    high = np.maximum(close, open_) * (1 + np.abs(np.random.randn(n) * 0.003))
    low = np.minimum(close, open_) * (1 - np.abs(np.random.randn(n) * 0.003))
    volume = np.random.randint(1_000_000, 10_000_000, n).astype(float)

    idx = pd.date_range("2018-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "Open": open_,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": volume,
    }, index=idx)


# ─── Lambda Grid Tests ────────────────────────────────────────────────────────

def test_lambda_grid_range():
    """Lambda grid covers 0.80 to 1.00."""
    assert min(LAMBDA_GRID) == pytest.approx(0.80, abs=1e-10)
    assert max(LAMBDA_GRID) == pytest.approx(1.00, abs=1e-10)


def test_lambda_grid_step():
    """Lambda grid has step size of 0.02."""
    diffs = [round(LAMBDA_GRID[i+1] - LAMBDA_GRID[i], 10) for i in range(len(LAMBDA_GRID)-1)]
    for d in diffs:
        assert abs(d - 0.02) < 1e-10


def test_lambda_grid_count():
    """Lambda grid has 11 values (0.80, 0.82, ..., 1.00)."""
    assert len(LAMBDA_GRID) == 11


# ─── Published Lambda Tests ───────────────────────────────────────────────────

def test_published_lambdas_b():
    """Published Strategy B lambdas match paper values."""
    assert PUBLISHED_LAMBDAS["B"]["SPY"] == pytest.approx(0.90)
    assert PUBLISHED_LAMBDAS["B"]["QQQ"] == pytest.approx(0.84)
    assert PUBLISHED_LAMBDAS["B"]["DIA"] == pytest.approx(0.92)


def test_published_lambdas_c():
    """Published Strategy C lambdas match paper values."""
    assert PUBLISHED_LAMBDAS["C"]["SPY"] == pytest.approx(0.88)
    assert PUBLISHED_LAMBDAS["C"]["QQQ"] == pytest.approx(0.98)
    assert PUBLISHED_LAMBDAS["C"]["DIA"] == pytest.approx(0.86)


def test_get_published_lambda():
    """get_published_lambda returns correct values."""
    assert get_published_lambda("B", "SPY") == pytest.approx(0.90)
    assert get_published_lambda("C", "QQQ") == pytest.approx(0.98)


def test_published_lambdas_in_grid():
    """All published lambdas are within the grid range [0.80, 1.00]."""
    for strat in ["B", "C"]:
        for ticker in ["SPY", "QQQ", "DIA"]:
            lam = PUBLISHED_LAMBDAS[strat][ticker]
            assert 0.80 <= lam <= 1.00, f"{strat}/{ticker} lambda {lam} out of range"


# ─── Calibration Table Tests ──────────────────────────────────────────────────

def test_calibration_b_table_shape(synthetic_ohlcv):
    """Strategy B calibration table has 11 rows (one per lambda)."""
    calib = calibrate_lambda_b(synthetic_ohlcv, ticker="TEST")
    assert len(calib) == 11


def test_calibration_b_table_index(synthetic_ohlcv):
    """Strategy B calibration table is indexed by lambda values."""
    calib = calibrate_lambda_b(synthetic_ohlcv, ticker="TEST")
    for lam in LAMBDA_GRID:
        assert lam in calib.index


def test_calibration_b_table_columns(synthetic_ohlcv):
    """Strategy B calibration table has required metric columns."""
    calib = calibrate_lambda_b(synthetic_ohlcv, ticker="TEST")
    required = ["n_trades", "win_ratio", "total_pnl", "sharpe", "max_drawdown", "expectancy"]
    for col in required:
        assert col in calib.columns, f"Missing column: {col}"


def test_calibration_b_n_trades_non_negative(synthetic_ohlcv):
    """Trade counts in calibration table are non-negative."""
    calib = calibrate_lambda_b(synthetic_ohlcv, ticker="TEST")
    assert (calib["n_trades"] >= 0).all()


def test_calibration_b_win_ratio_bounds(synthetic_ohlcv):
    """Win ratios in calibration table are in [0, 1] or NaN."""
    calib = calibrate_lambda_b(synthetic_ohlcv, ticker="TEST")
    valid = calib["win_ratio"].dropna()
    assert (valid >= 0).all() and (valid <= 1).all()


# ─── Diagnostic Selection Tests ───────────────────────────────────────────────

def test_diagnostic_selection_returns_valid_lambda(synthetic_ohlcv):
    """Diagnostic lambda selection returns a value in the grid."""
    calib = calibrate_lambda_b(synthetic_ohlcv, ticker="TEST")
    selected = select_lambda_diagnostic(calib)
    assert selected in LAMBDA_GRID


def test_diagnostic_selection_handles_all_nan():
    """Diagnostic selection handles all-NaN metrics gracefully."""
    idx = pd.Index(LAMBDA_GRID, name="lambda")
    calib = pd.DataFrame({
        "sharpe": [np.nan] * 11,
        "expectancy": [np.nan] * 11,
        "pnl_ratio": [np.nan] * 11,
        "total_pnl": [np.nan] * 11,
        "max_drawdown": [np.nan] * 11,
        "n_trades": [0] * 11,
    }, index=idx)
    # Should not raise, returns first lambda
    selected = select_lambda_diagnostic(calib)
    assert selected in LAMBDA_GRID
