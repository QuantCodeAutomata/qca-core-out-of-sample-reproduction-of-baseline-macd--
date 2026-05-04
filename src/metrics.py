"""
Performance metrics for MACD strategy reproduction.

Implements paper-faithful metrics:
- Total trades (completed round trips)
- Win ratio
- Total PnL
- PnL ratio (avg gain / avg loss magnitude)
- Expectancy
- Sharpe ratio (annualized, no risk-free rate)
- Maximum drawdown (as negative percentage)
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.backtester import BacktestResult, Trade

logger = logging.getLogger(__name__)


def compute_trade_metrics(trades: List[Trade]) -> Dict[str, float]:
    """
    Compute trade-level performance metrics from completed round trips.

    Parameters
    ----------
    trades : list of Trade
        Completed round-trip trades.

    Returns
    -------
    dict
        Keys: n_trades, win_ratio, total_pnl, pnl_ratio, expectancy,
              avg_gain, avg_loss, n_wins, n_losses.
    """
    n = len(trades)
    if n == 0:
        return {
            "n_trades": 0,
            "win_ratio": np.nan,
            "total_pnl": np.nan,
            "pnl_ratio": np.nan,
            "expectancy": np.nan,
            "avg_gain": np.nan,
            "avg_loss": np.nan,
            "n_wins": 0,
            "n_losses": 0,
        }

    pnls = [t.net_pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    n_wins = len(wins)
    n_losses = len(losses)
    win_ratio = n_wins / n

    avg_gain = np.mean(wins) if wins else np.nan
    avg_loss = abs(np.mean(losses)) if losses else np.nan  # magnitude

    # PnL ratio = (total gains / n_wins) / (total losses magnitude / n_losses)
    if wins and losses:
        pnl_ratio = avg_gain / avg_loss
    else:
        pnl_ratio = np.nan

    # Expectancy = WinRatio * avgGain - (1 - WinRatio) * avgLoss
    if not np.isnan(avg_gain) and not np.isnan(avg_loss):
        expectancy = win_ratio * avg_gain - (1 - win_ratio) * avg_loss
    elif not np.isnan(avg_gain):
        expectancy = win_ratio * avg_gain
    else:
        expectancy = np.nan

    total_pnl = sum(pnls)

    return {
        "n_trades": n,
        "win_ratio": win_ratio,
        "total_pnl": total_pnl,
        "pnl_ratio": pnl_ratio,
        "expectancy": expectancy,
        "avg_gain": avg_gain,
        "avg_loss": avg_loss,
        "n_wins": n_wins,
        "n_losses": n_losses,
    }


def compute_sharpe(daily_returns: pd.Series, annualization: float = 252.0) -> float:
    """
    Compute annualized Sharpe ratio without risk-free rate subtraction.

    Sharpe = mean(R_t) / std(R_t) * sqrt(252)

    Parameters
    ----------
    daily_returns : pd.Series
        Daily portfolio return series.
    annualization : float
        Annualization factor (default 252 trading days).

    Returns
    -------
    float
        Annualized Sharpe ratio.
    """
    r = daily_returns.dropna()
    if len(r) < 2 or r.std() == 0:
        return np.nan
    return r.mean() / r.std() * np.sqrt(annualization)


def compute_max_drawdown(equity_curve: pd.Series) -> float:
    """
    Compute maximum drawdown from running peak portfolio value.

    Returns drawdown as a negative percentage (e.g., -0.15 for 15% drawdown).

    Parameters
    ----------
    equity_curve : pd.Series
        Daily portfolio value series.

    Returns
    -------
    float
        Maximum drawdown as a negative fraction.
    """
    if len(equity_curve) == 0:
        return np.nan
    running_peak = equity_curve.cummax()
    drawdown = (equity_curve - running_peak) / running_peak
    return float(drawdown.min())


def compute_all_metrics(
    result: BacktestResult,
    initial_capital: float = 100_000.0,
) -> Dict[str, float]:
    """
    Compute all paper-reported performance metrics for a backtest result.

    Parameters
    ----------
    result : BacktestResult
        Output from run_backtest.
    initial_capital : float
        Starting capital for total PnL computation.

    Returns
    -------
    dict
        All performance metrics.
    """
    trade_metrics = compute_trade_metrics(result.trades)
    sharpe = compute_sharpe(result.daily_returns)
    max_dd = compute_max_drawdown(result.equity_curve)

    # Total PnL from equity curve (includes unrealized if open position)
    final_value = float(result.equity_curve.iloc[-1])
    total_pnl_equity = final_value - initial_capital

    metrics = {
        "ticker": result.ticker,
        "strategy": result.strategy,
        "final_equity": round(final_value, 2),
        "total_pnl": round(total_pnl_equity, 2),
        "n_trades": trade_metrics["n_trades"],
        "n_wins": trade_metrics["n_wins"],
        "n_losses": trade_metrics["n_losses"],
        "win_ratio": round(trade_metrics["win_ratio"], 4) if not np.isnan(trade_metrics["win_ratio"]) else np.nan,
        "pnl_ratio": round(trade_metrics["pnl_ratio"], 4) if not np.isnan(trade_metrics["pnl_ratio"]) else np.nan,
        "expectancy": round(trade_metrics["expectancy"], 2) if not np.isnan(trade_metrics["expectancy"]) else np.nan,
        "sharpe": round(sharpe, 4) if not np.isnan(sharpe) else np.nan,
        "max_drawdown": round(max_dd * 100, 2) if not np.isnan(max_dd) else np.nan,  # as %
        "has_open_position": result.open_position is not None,
    }

    return metrics


def build_metrics_table(
    results: Dict[str, Dict[str, BacktestResult]],
    initial_capital: float = 100_000.0,
) -> pd.DataFrame:
    """
    Build a summary metrics table for all tickers and strategies.

    Parameters
    ----------
    results : dict
        Nested dict: {ticker: {strategy: BacktestResult}}.
    initial_capital : float
        Starting capital.

    Returns
    -------
    pd.DataFrame
        Summary table with one row per (ticker, strategy).
    """
    rows = []
    for ticker, strat_results in results.items():
        for strategy, result in strat_results.items():
            m = compute_all_metrics(result, initial_capital)
            rows.append(m)
    return pd.DataFrame(rows)
