"""
Tests for performance metrics computation.

Validates:
- Win ratio bounds [0, 1]
- Sharpe ratio formula
- Maximum drawdown (negative)
- Expectancy calculation
- Edge cases: no trades, no losses, no wins
"""

import numpy as np
import pandas as pd
import pytest

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.backtester import BacktestResult, Trade
from src.metrics import (
    compute_all_metrics,
    compute_max_drawdown,
    compute_sharpe,
    compute_trade_metrics,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

def make_trade(entry_price, exit_price, shares=100, entry_cost=0.0, exit_cost=0.0):
    """Helper to create a Trade object."""
    return Trade(
        entry_date=pd.Timestamp("2020-01-10"),
        exit_date=pd.Timestamp("2020-01-20"),
        entry_price=entry_price,
        exit_price=exit_price,
        shares=shares,
        entry_cost=entry_cost,
        exit_cost=exit_cost,
    )


def make_result(equity_values, trades=None):
    """Helper to create a BacktestResult."""
    idx = pd.date_range("2020-01-01", periods=len(equity_values), freq="B")
    equity = pd.Series(equity_values, index=idx, name="portfolio_value")
    returns = equity.pct_change().fillna(0.0)
    returns.name = "daily_return"
    return BacktestResult(
        ticker="TEST",
        strategy="TEST",
        equity_curve=equity,
        daily_returns=returns,
        trades=trades or [],
    )


# ─── Win Ratio Tests ─────────────────────────────────────────────────────────

def test_win_ratio_bounds():
    """Win ratio is between 0 and 1."""
    trades = [make_trade(100, 110), make_trade(100, 90), make_trade(100, 105)]
    m = compute_trade_metrics(trades)
    assert 0.0 <= m["win_ratio"] <= 1.0


def test_win_ratio_all_wins():
    """Win ratio = 1.0 when all trades are profitable."""
    trades = [make_trade(100, 110), make_trade(100, 120)]
    m = compute_trade_metrics(trades)
    assert m["win_ratio"] == 1.0


def test_win_ratio_all_losses():
    """Win ratio = 0.0 when all trades are losses."""
    trades = [make_trade(100, 90), make_trade(100, 80)]
    m = compute_trade_metrics(trades)
    assert m["win_ratio"] == 0.0


def test_win_ratio_no_trades():
    """Win ratio is NaN when no trades."""
    m = compute_trade_metrics([])
    assert np.isnan(m["win_ratio"])


# ─── PnL Ratio Tests ─────────────────────────────────────────────────────────

def test_pnl_ratio_positive():
    """PnL ratio is positive when avg gain > avg loss."""
    trades = [make_trade(100, 120), make_trade(100, 90)]  # gain=20, loss=10
    m = compute_trade_metrics(trades)
    assert m["pnl_ratio"] > 1.0


def test_pnl_ratio_nan_no_losses():
    """PnL ratio is NaN when no losing trades."""
    trades = [make_trade(100, 110), make_trade(100, 120)]
    m = compute_trade_metrics(trades)
    assert np.isnan(m["pnl_ratio"])


def test_pnl_ratio_nan_no_wins():
    """PnL ratio is NaN when no winning trades."""
    trades = [make_trade(100, 90), make_trade(100, 80)]
    m = compute_trade_metrics(trades)
    assert np.isnan(m["pnl_ratio"])


# ─── Expectancy Tests ────────────────────────────────────────────────────────

def test_expectancy_formula():
    """Expectancy = WinRatio * avgGain - (1-WinRatio) * avgLoss."""
    # 2 wins of $100 each, 1 loss of $50
    trades = [
        make_trade(100, 200, shares=1),  # gain = 100
        make_trade(100, 200, shares=1),  # gain = 100
        make_trade(100, 50, shares=1),   # loss = 50
    ]
    m = compute_trade_metrics(trades)
    expected = (2/3) * 100 - (1/3) * 50
    assert abs(m["expectancy"] - expected) < 1e-6


def test_expectancy_positive_for_good_strategy():
    """Expectancy is positive for a strategy with high win rate and good ratio."""
    trades = [make_trade(100, 120)] * 7 + [make_trade(100, 90)] * 3
    m = compute_trade_metrics(trades)
    assert m["expectancy"] > 0


# ─── Sharpe Ratio Tests ──────────────────────────────────────────────────────

def test_sharpe_positive_for_uptrend():
    """Sharpe ratio is positive for consistently positive returns."""
    returns = pd.Series([0.001] * 252)
    sharpe = compute_sharpe(returns)
    assert sharpe > 0


def test_sharpe_negative_for_downtrend():
    """Sharpe ratio is negative for consistently negative returns."""
    returns = pd.Series([-0.001] * 252)
    sharpe = compute_sharpe(returns)
    assert sharpe < 0


def test_sharpe_nan_for_constant_returns():
    """Sharpe ratio is NaN when std is zero."""
    returns = pd.Series([0.0] * 100)
    sharpe = compute_sharpe(returns)
    assert np.isnan(sharpe)


def test_sharpe_annualization():
    """Sharpe ratio uses sqrt(252) annualization."""
    daily_mean = 0.001
    daily_std = 0.01
    returns = pd.Series(np.random.normal(daily_mean, daily_std, 1000))
    sharpe = compute_sharpe(returns)
    expected = returns.mean() / returns.std() * np.sqrt(252)
    assert abs(sharpe - expected) < 0.01


# ─── Maximum Drawdown Tests ───────────────────────────────────────────────────

def test_max_drawdown_negative():
    """Maximum drawdown is non-positive."""
    equity = pd.Series([100, 110, 105, 95, 100, 115])
    dd = compute_max_drawdown(equity)
    assert dd <= 0


def test_max_drawdown_zero_for_monotone_increase():
    """Maximum drawdown is 0 for monotonically increasing equity."""
    equity = pd.Series([100, 105, 110, 115, 120])
    dd = compute_max_drawdown(equity)
    assert dd == 0.0


def test_max_drawdown_correct_value():
    """Maximum drawdown is computed correctly."""
    # Peak at 110, trough at 88 → drawdown = (88-110)/110 = -0.2
    equity = pd.Series([100.0, 110.0, 100.0, 88.0, 95.0])
    dd = compute_max_drawdown(equity)
    expected = (88 - 110) / 110
    assert abs(dd - expected) < 1e-10


def test_max_drawdown_empty():
    """Maximum drawdown is NaN for empty series."""
    dd = compute_max_drawdown(pd.Series([], dtype=float))
    assert np.isnan(dd)


# ─── Full Metrics Tests ───────────────────────────────────────────────────────

def test_compute_all_metrics_keys():
    """compute_all_metrics returns all required keys."""
    result = make_result([100_000] * 50)
    m = compute_all_metrics(result)
    required_keys = [
        "ticker", "strategy", "final_equity", "total_pnl",
        "n_trades", "win_ratio", "pnl_ratio", "expectancy",
        "sharpe", "max_drawdown",
    ]
    for key in required_keys:
        assert key in m, f"Missing key: {key}"


def test_total_pnl_zero_for_flat_equity():
    """Total PnL is zero when equity stays at initial capital."""
    result = make_result([100_000.0] * 50)
    m = compute_all_metrics(result, initial_capital=100_000.0)
    assert abs(m["total_pnl"]) < 1.0


def test_total_pnl_positive_for_profitable():
    """Total PnL is positive for profitable strategy."""
    equity = [100_000 + i * 100 for i in range(50)]
    result = make_result(equity)
    m = compute_all_metrics(result, initial_capital=100_000.0)
    assert m["total_pnl"] > 0


def test_max_drawdown_reported_as_percentage():
    """Max drawdown is reported as percentage (e.g., -15.0 for 15% drawdown)."""
    # 10% drawdown: peak 110, trough 99
    equity = [100_000, 110_000, 99_000, 105_000]
    result = make_result(equity)
    m = compute_all_metrics(result)
    # Should be around -10% (as percentage)
    assert m["max_drawdown"] < 0
    assert m["max_drawdown"] > -100  # not more than 100% loss
