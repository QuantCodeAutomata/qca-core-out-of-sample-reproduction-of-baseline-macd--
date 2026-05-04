"""
Lambda calibration for MACD+Lambda and VP-MACD strategies.

Performs grid search over lambda in {0.80, 0.82, ..., 1.00} on training data.
Evaluates six metrics: win ratio, total PnL, PnL ratio, Sharpe, max drawdown, expectancy.

Two modes:
- 'published': returns paper's published lambda values directly
- 'diagnostic': ranks lambdas using standardized rank aggregation
"""

import logging
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from src.backtester import COST_RATE, INITIAL_CAPITAL, run_backtest
from src.indicators import (
    compute_macd,
    compute_vp_macd,
    generate_strategy_b_signals,
    generate_strategy_c_signals,
)
from src.metrics import compute_all_metrics

logger = logging.getLogger(__name__)

# Paper-published lambda values
PUBLISHED_LAMBDAS = {
    "B": {"SPY": 0.90, "QQQ": 0.84, "DIA": 0.92},
    "C": {"SPY": 0.88, "QQQ": 0.98, "DIA": 0.86},
}

LAMBDA_GRID = np.round(np.arange(0.80, 1.02, 0.02), 2).tolist()


def calibrate_lambda_b(
    train_ohlcv: pd.DataFrame,
    ticker: str,
    lambda_grid: List[float] = LAMBDA_GRID,
    initial_capital: float = INITIAL_CAPITAL,
    cost_rate: float = COST_RATE,
) -> pd.DataFrame:
    """
    Grid search over lambda for Strategy B (MACD + lambda buy threshold).

    Parameters
    ----------
    train_ohlcv : pd.DataFrame
        Training period OHLCV data.
    ticker : str
        Ticker symbol for logging.
    lambda_grid : list of float
        Lambda candidates to evaluate.
    initial_capital : float
        Starting capital.
    cost_rate : float
        One-way transaction cost rate.

    Returns
    -------
    pd.DataFrame
        Calibration table with one row per lambda and columns for six metrics.
    """
    macd_line, signal_line = compute_macd(train_ohlcv["Close"])
    rows = []

    for lam in lambda_grid:
        buy, sell = generate_strategy_b_signals(macd_line, signal_line, lam)
        result = run_backtest(
            ohlcv=train_ohlcv,
            buy_signal=buy,
            sell_signal=sell,
            ticker=ticker,
            strategy=f"B_lam{lam:.2f}",
            initial_capital=initial_capital,
            cost_rate=cost_rate,
        )
        m = compute_all_metrics(result, initial_capital)
        m["lambda"] = lam
        rows.append(m)

    df = pd.DataFrame(rows)
    df = df.set_index("lambda")
    logger.info("Strategy B calibration complete for %s: %d lambdas", ticker, len(rows))
    return df


def calibrate_lambda_c(
    train_ohlcv: pd.DataFrame,
    ticker: str,
    lambda_grid: List[float] = LAMBDA_GRID,
    vp_n: int = 20,
    sigma_mode: str = "rolling_range_std",
    initial_capital: float = INITIAL_CAPITAL,
    cost_rate: float = COST_RATE,
) -> pd.DataFrame:
    """
    Grid search over lambda for Strategy C (VP-MACD + lambda buy threshold).

    Parameters
    ----------
    train_ohlcv : pd.DataFrame
        Training period OHLCV data.
    ticker : str
        Ticker symbol for logging.
    lambda_grid : list of float
        Lambda candidates to evaluate.
    vp_n : int
        VP-MACD lookback N.
    sigma_mode : str
        Sigma interpretation mode.
    initial_capital : float
        Starting capital.
    cost_rate : float
        One-way transaction cost rate.

    Returns
    -------
    pd.DataFrame
        Calibration table with one row per lambda and columns for six metrics.
    """
    vp_macd_line, vp_signal_line, _ = compute_vp_macd(
        train_ohlcv, n=vp_n, sigma_mode=sigma_mode
    )
    rows = []

    for lam in lambda_grid:
        buy, sell = generate_strategy_c_signals(vp_macd_line, vp_signal_line, lam)
        result = run_backtest(
            ohlcv=train_ohlcv,
            buy_signal=buy,
            sell_signal=sell,
            ticker=ticker,
            strategy=f"C_lam{lam:.2f}",
            initial_capital=initial_capital,
            cost_rate=cost_rate,
        )
        m = compute_all_metrics(result, initial_capital)
        m["lambda"] = lam
        rows.append(m)

    df = pd.DataFrame(rows)
    df = df.set_index("lambda")
    logger.info("Strategy C calibration complete for %s: %d lambdas", ticker, len(rows))
    return df


def select_lambda_diagnostic(
    calib_df: pd.DataFrame,
    higher_is_better: List[str] = None,
    lower_is_better: List[str] = None,
) -> float:
    """
    Select lambda using standardized rank aggregation (diagnostic mode).

    Ranks lambdas by: Sharpe (higher), expectancy (higher), pnl_ratio (higher),
    total_pnl (higher), and inverse max_drawdown magnitude (lower drawdown = better).

    Parameters
    ----------
    calib_df : pd.DataFrame
        Calibration table indexed by lambda.
    higher_is_better : list of str
        Metric columns where higher is better.
    lower_is_better : list of str
        Metric columns where lower is better (e.g., drawdown magnitude).

    Returns
    -------
    float
        Selected lambda value.
    """
    if higher_is_better is None:
        higher_is_better = ["sharpe", "expectancy", "pnl_ratio", "total_pnl", "win_ratio"]
    if lower_is_better is None:
        lower_is_better = ["max_drawdown"]  # max_drawdown is negative %, lower = worse

    df = calib_df.copy()

    # Drop rows with NaN in key metrics (e.g., no trades)
    key_cols = [c for c in higher_is_better + lower_is_better if c in df.columns]
    df_valid = df.dropna(subset=key_cols)

    if len(df_valid) == 0:
        logger.warning("No valid lambda rows after NaN drop; returning first lambda")
        return float(calib_df.index[0])

    rank_sum = pd.Series(0.0, index=df_valid.index)

    for col in higher_is_better:
        if col in df_valid.columns:
            ranks = df_valid[col].rank(ascending=True, na_option="bottom")
            rank_sum += ranks

    for col in lower_is_better:
        if col in df_valid.columns:
            # max_drawdown is negative; more negative = worse; rank ascending = worst first
            # We want lower magnitude (less negative) to rank higher
            ranks = df_valid[col].rank(ascending=False, na_option="bottom")
            rank_sum += ranks

    best_lambda = float(rank_sum.idxmax())
    logger.info("Diagnostic lambda selection: %.2f (rank_sum=%.1f)", best_lambda, rank_sum.max())
    return best_lambda


def get_published_lambda(strategy: str, ticker: str) -> float:
    """
    Return the paper's published lambda value for a given strategy and ticker.

    Parameters
    ----------
    strategy : str
        'B' or 'C'.
    ticker : str
        'SPY', 'QQQ', or 'DIA'.

    Returns
    -------
    float
        Published lambda value.
    """
    return PUBLISHED_LAMBDAS[strategy][ticker]


def run_full_calibration(
    train_data: Dict[str, pd.DataFrame],
    mode: Literal["published", "diagnostic"] = "published",
    vp_n: int = 20,
    sigma_mode: str = "rolling_range_std",
) -> Dict[str, Dict[str, float]]:
    """
    Run lambda calibration for all tickers and both strategies.

    Parameters
    ----------
    train_data : dict
        Mapping from ticker to training OHLCV DataFrame.
    mode : str
        'published' returns paper values; 'diagnostic' runs grid search.
    vp_n : int
        VP-MACD lookback N.
    sigma_mode : str
        Sigma interpretation mode.

    Returns
    -------
    dict
        Nested dict: {strategy: {ticker: lambda_value}}.
        Also includes calibration tables under key 'tables'.
    """
    lambdas: Dict[str, Dict[str, float]] = {"B": {}, "C": {}}
    tables: Dict[str, Dict[str, pd.DataFrame]] = {"B": {}, "C": {}}

    for ticker, train_ohlcv in train_data.items():
        if mode == "published":
            lambdas["B"][ticker] = PUBLISHED_LAMBDAS["B"][ticker]
            lambdas["C"][ticker] = PUBLISHED_LAMBDAS["C"][ticker]
            logger.info(
                "%s: Using published lambdas B=%.2f, C=%.2f",
                ticker,
                lambdas["B"][ticker],
                lambdas["C"][ticker],
            )
        else:
            # Strategy B calibration
            calib_b = calibrate_lambda_b(train_ohlcv, ticker)
            tables["B"][ticker] = calib_b
            lambdas["B"][ticker] = select_lambda_diagnostic(calib_b)

            # Strategy C calibration
            calib_c = calibrate_lambda_c(train_ohlcv, ticker, vp_n=vp_n, sigma_mode=sigma_mode)
            tables["C"][ticker] = calib_c
            lambdas["C"][ticker] = select_lambda_diagnostic(calib_c)

            logger.info(
                "%s: Diagnostic lambdas B=%.2f (paper=%.2f), C=%.2f (paper=%.2f)",
                ticker,
                lambdas["B"][ticker],
                PUBLISHED_LAMBDAS["B"][ticker],
                lambdas["C"][ticker],
                PUBLISHED_LAMBDAS["C"][ticker],
            )

    return {"lambdas": lambdas, "tables": tables}
