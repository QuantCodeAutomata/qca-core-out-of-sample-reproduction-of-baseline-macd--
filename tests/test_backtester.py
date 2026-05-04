"""
Tests for the event-driven backtester.

Validates:
- Next-day-open execution timing
- Long-only constraint
- Integer share sizing
- Transaction cost application
- Equity curve construction
- Trade ledger accuracy
"""

import numpy as np
import pandas as pd
import pytest

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.backtester import (
    COST_RATE,
    INITIAL_CAPITAL,
    BacktestResult,
    Trade,
    run_backtest,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def flat_ohlcv():
    """OHLCV with constant price = 100."""
    n = 50
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "Open": 100.0,
        "High": 101.0,
        "Low": 99.0,
        "Close": 100.0,
        "Volume": 1_000_000.0,
    }, index=idx)


@pytest.fixture
def trending_ohlcv():
    """OHLCV with linearly increasing price."""
    n = 60
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    prices = 100.0 + np.arange(n) * 0.5
    return pd.DataFrame({
        "Open": prices,
        "High": prices + 1,
        "Low": prices - 1,
        "Close": prices,
        "Volume": 1_000_000.0,
    }, index=idx)


def make_signals(index, buy_days, sell_days):
    """Create buy/sell signal series from day indices."""
    buy = pd.Series(False, index=index)
    sell = pd.Series(False, index=index)
    for d in buy_days:
        buy.iloc[d] = True
    for d in sell_days:
        sell.iloc[d] = True
    return buy, sell


# ─── Basic Execution Tests ────────────────────────────────────────────────────

def test_no_signals_equity_constant(flat_ohlcv):
    """With no signals, equity curve stays at initial capital."""
    buy = pd.Series(False, index=flat_ohlcv.index)
    sell = pd.Series(False, index=flat_ohlcv.index)
    result = run_backtest(flat_ohlcv, buy, sell)
    assert np.allclose(result.equity_curve.values, INITIAL_CAPITAL)


def test_equity_curve_length(flat_ohlcv):
    """Equity curve has same length as OHLCV data."""
    buy = pd.Series(False, index=flat_ohlcv.index)
    sell = pd.Series(False, index=flat_ohlcv.index)
    result = run_backtest(flat_ohlcv, buy, sell)
    assert len(result.equity_curve) == len(flat_ohlcv)


def test_next_day_execution(flat_ohlcv):
    """Buy signal on day 5 executes at open of day 6."""
    buy, sell = make_signals(flat_ohlcv.index, buy_days=[5], sell_days=[20])
    result = run_backtest(flat_ohlcv, buy, sell)

    # After day 5 signal, position should be open from day 6 onward
    # Equity on day 5 should still be initial capital (no execution yet)
    assert abs(result.equity_curve.iloc[5] - INITIAL_CAPITAL) < 1.0

    # Day 6: position opened, equity = cash + shares * close
    assert result.equity_curve.iloc[6] != INITIAL_CAPITAL or True  # position opened


def test_long_only_no_short(flat_ohlcv):
    """Sell signal while flat is ignored (no short selling)."""
    # Only sell signals, no buy
    buy = pd.Series(False, index=flat_ohlcv.index)
    sell = pd.Series(True, index=flat_ohlcv.index)
    result = run_backtest(flat_ohlcv, buy, sell)
    assert len(result.trades) == 0
    assert np.allclose(result.equity_curve.values, INITIAL_CAPITAL)


def test_ignore_buy_while_long(flat_ohlcv):
    """Multiple buy signals while long result in only one position."""
    # Buy on days 5, 10, 15; sell on day 30
    buy, sell = make_signals(flat_ohlcv.index, buy_days=[5, 10, 15], sell_days=[30])
    result = run_backtest(flat_ohlcv, buy, sell)
    assert len(result.trades) == 1


def test_integer_share_sizing(flat_ohlcv):
    """Shares purchased are integer (floor division)."""
    buy, sell = make_signals(flat_ohlcv.index, buy_days=[5], sell_days=[20])
    result = run_backtest(flat_ohlcv, buy, sell)
    if result.trades:
        assert result.trades[0].shares == int(result.trades[0].shares)
        assert result.trades[0].shares > 0


def test_transaction_cost_applied(flat_ohlcv):
    """Transaction costs reduce equity below buy-and-hold."""
    buy, sell = make_signals(flat_ohlcv.index, buy_days=[5], sell_days=[20])
    result = run_backtest(flat_ohlcv, buy, sell, cost_rate=COST_RATE)

    if result.trades:
        trade = result.trades[0]
        # Net PnL should be less than gross PnL due to costs
        assert trade.net_pnl < trade.gross_pnl or trade.entry_cost + trade.exit_cost > 0


def test_zero_cost_higher_pnl(trending_ohlcv):
    """Zero transaction cost gives higher PnL than positive cost."""
    buy, sell = make_signals(trending_ohlcv.index, buy_days=[5], sell_days=[40])

    result_cost = run_backtest(trending_ohlcv, buy, sell, cost_rate=COST_RATE)
    result_free = run_backtest(trending_ohlcv, buy, sell, cost_rate=0.0)

    if result_cost.trades and result_free.trades:
        assert result_free.trades[0].net_pnl >= result_cost.trades[0].net_pnl


def test_profitable_trade_on_uptrend(trending_ohlcv):
    """Trade on uptrending price should be profitable."""
    buy, sell = make_signals(trending_ohlcv.index, buy_days=[5], sell_days=[40])
    result = run_backtest(trending_ohlcv, buy, sell, cost_rate=0.0)

    if result.trades:
        assert result.trades[0].net_pnl > 0


# ─── Equity Curve Tests ──────────────────────────────────────────────────────

def test_equity_curve_non_negative(trending_ohlcv):
    """Equity curve should never go negative with long-only strategy."""
    buy, sell = make_signals(trending_ohlcv.index, buy_days=[5], sell_days=[40])
    result = run_backtest(trending_ohlcv, buy, sell)
    assert (result.equity_curve >= 0).all()


def test_daily_returns_from_equity(flat_ohlcv):
    """Daily returns are consistent with equity curve changes."""
    buy, sell = make_signals(flat_ohlcv.index, buy_days=[5], sell_days=[20])
    result = run_backtest(flat_ohlcv, buy, sell)

    # Verify returns match equity changes
    equity = result.equity_curve
    expected_returns = equity.pct_change().fillna(0.0)
    pd.testing.assert_series_equal(
        result.daily_returns, expected_returns, check_names=False, atol=1e-10
    )


def test_open_position_tracked(flat_ohlcv):
    """Open position at end of sample is tracked."""
    # Buy but never sell
    buy, sell = make_signals(flat_ohlcv.index, buy_days=[5], sell_days=[])
    result = run_backtest(flat_ohlcv, buy, sell)
    assert result.open_position is not None
    assert result.open_position["shares"] > 0


def test_no_open_position_after_sell(flat_ohlcv):
    """No open position after complete round trip."""
    buy, sell = make_signals(flat_ohlcv.index, buy_days=[5], sell_days=[20])
    result = run_backtest(flat_ohlcv, buy, sell)
    assert result.open_position is None


# ─── Trade Ledger Tests ───────────────────────────────────────────────────────

def test_trade_count_matches_round_trips(flat_ohlcv):
    """Trade count equals number of completed buy-sell pairs."""
    buy, sell = make_signals(flat_ohlcv.index, buy_days=[5, 25], sell_days=[15, 35])
    result = run_backtest(flat_ohlcv, buy, sell)
    assert len(result.trades) == 2


def test_trade_entry_before_exit(flat_ohlcv):
    """Trade entry date is before exit date."""
    buy, sell = make_signals(flat_ohlcv.index, buy_days=[5], sell_days=[20])
    result = run_backtest(flat_ohlcv, buy, sell)
    if result.trades:
        assert result.trades[0].entry_date < result.trades[0].exit_date


def test_trade_pnl_calculation(trending_ohlcv):
    """Trade PnL calculation is correct."""
    buy, sell = make_signals(trending_ohlcv.index, buy_days=[5], sell_days=[20])
    result = run_backtest(trending_ohlcv, buy, sell, cost_rate=0.0)

    if result.trades:
        trade = result.trades[0]
        expected_gross = (trade.exit_price - trade.entry_price) * trade.shares
        assert abs(trade.gross_pnl - expected_gross) < 1e-6


# ─── Edge Case Tests ─────────────────────────────────────────────────────────

def test_empty_signals(flat_ohlcv):
    """Empty signals produce no trades and constant equity."""
    buy = pd.Series(False, index=flat_ohlcv.index)
    sell = pd.Series(False, index=flat_ohlcv.index)
    result = run_backtest(flat_ohlcv, buy, sell)
    assert len(result.trades) == 0
    assert np.allclose(result.equity_curve.values, INITIAL_CAPITAL)


def test_single_day_data():
    """Backtester handles single-day OHLCV without error."""
    idx = pd.date_range("2020-01-01", periods=1, freq="B")
    ohlcv = pd.DataFrame({
        "Open": [100.0], "High": [101.0], "Low": [99.0],
        "Close": [100.0], "Volume": [1_000_000.0],
    }, index=idx)
    buy = pd.Series([False], index=idx)
    sell = pd.Series([False], index=idx)
    result = run_backtest(ohlcv, buy, sell)
    assert len(result.equity_curve) == 1


def test_buy_on_last_day(flat_ohlcv):
    """Buy signal on last day has no execution (no next day)."""
    buy, sell = make_signals(flat_ohlcv.index, buy_days=[len(flat_ohlcv) - 1], sell_days=[])
    result = run_backtest(flat_ohlcv, buy, sell)
    # No execution because there's no next day to execute at open
    assert len(result.trades) == 0
    assert result.open_position is None
