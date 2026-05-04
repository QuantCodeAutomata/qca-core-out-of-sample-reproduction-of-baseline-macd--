"""
Event-driven backtester for MACD strategy reproduction.

Mechanics (paper-faithful):
- Long-only, fully invested when in position
- Signal on day t → execution at next trading day open (t+1)
- Integer share sizing (floor), residual cash uninvested
- 4 bps one-way transaction cost on executed notional
- Initial capital: $100,000
- Daily portfolio value: marked close-to-close using held position + cash
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

INITIAL_CAPITAL = 100_000.0
COST_BPS = 4.0  # one-way transaction cost in basis points
COST_RATE = COST_BPS / 10_000.0


@dataclass
class Trade:
    """Completed round-trip trade record."""

    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    shares: int
    entry_cost: float
    exit_cost: float

    @property
    def gross_pnl(self) -> float:
        return (self.exit_price - self.entry_price) * self.shares

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.entry_cost - self.exit_cost

    @property
    def is_win(self) -> bool:
        return self.net_pnl > 0


@dataclass
class BacktestResult:
    """Container for backtest outputs."""

    ticker: str
    strategy: str
    equity_curve: pd.Series  # daily portfolio value
    daily_returns: pd.Series  # daily portfolio returns
    trades: List[Trade] = field(default_factory=list)
    open_position: Optional[Dict] = None  # unrealized position at end


def run_backtest(
    ohlcv: pd.DataFrame,
    buy_signal: pd.Series,
    sell_signal: pd.Series,
    ticker: str = "",
    strategy: str = "",
    initial_capital: float = INITIAL_CAPITAL,
    cost_rate: float = COST_RATE,
) -> BacktestResult:
    """
    Run a deterministic event-driven backtest.

    Signal observed at end of day t is executed at open of day t+1.
    Portfolio value is marked close-to-close using held position + cash.

    Parameters
    ----------
    ohlcv : pd.DataFrame
        OHLCV DataFrame with columns Open, High, Low, Close, Volume.
        Must cover the period for which signals are provided.
    buy_signal : pd.Series
        Boolean series; True on day t means buy signal generated.
    sell_signal : pd.Series
        Boolean series; True on day t means sell signal generated.
    ticker : str
        Ticker name for logging.
    strategy : str
        Strategy name for logging.
    initial_capital : float
        Starting cash in USD.
    cost_rate : float
        One-way transaction cost as a fraction (e.g., 0.0004 for 4 bps).

    Returns
    -------
    BacktestResult
        Equity curve, daily returns, completed trades, and open position info.
    """
    dates = ohlcv.index
    opens = ohlcv["Open"].values
    closes = ohlcv["Close"].values
    n = len(dates)

    # Align signals to ohlcv index
    buy = buy_signal.reindex(ohlcv.index, fill_value=False).values
    sell = sell_signal.reindex(ohlcv.index, fill_value=False).values

    cash = initial_capital
    shares_held = 0
    entry_price = 0.0
    entry_date = None
    entry_cost = 0.0

    portfolio_values = np.zeros(n)
    trades: List[Trade] = []
    open_position = None

    for i in range(n):
        date = dates[i]
        close = closes[i]
        open_price = opens[i]

        # Execute pending signal from previous day at today's open
        if i > 0:
            prev_buy = buy[i - 1]
            prev_sell = sell[i - 1]

            # Buy execution: only if currently flat
            if prev_buy and shares_held == 0:
                # Integer share sizing: floor(cash / open_price)
                if open_price > 0:
                    shares_to_buy = int(cash / open_price)
                    if shares_to_buy > 0:
                        cost = shares_to_buy * open_price * cost_rate
                        cash -= shares_to_buy * open_price + cost
                        shares_held = shares_to_buy
                        entry_price = open_price
                        entry_date = date
                        entry_cost = cost
                        logger.debug(
                            "%s %s: BUY %d @ %.4f on %s, cost=%.2f",
                            ticker, strategy, shares_to_buy, open_price, date.date(), cost,
                        )

            # Sell execution: only if currently long
            elif prev_sell and shares_held > 0:
                proceeds = shares_held * open_price
                cost = proceeds * cost_rate
                cash += proceeds - cost
                trade = Trade(
                    entry_date=entry_date,
                    exit_date=date,
                    entry_price=entry_price,
                    exit_price=open_price,
                    shares=shares_held,
                    entry_cost=entry_cost,
                    exit_cost=cost,
                )
                trades.append(trade)
                logger.debug(
                    "%s %s: SELL %d @ %.4f on %s, net_pnl=%.2f",
                    ticker, strategy, shares_held, open_price, date.date(), trade.net_pnl,
                )
                shares_held = 0
                entry_price = 0.0
                entry_date = None
                entry_cost = 0.0

        # Mark portfolio value at close
        portfolio_values[i] = cash + shares_held * close

    # Handle open position at end of sample
    if shares_held > 0:
        final_close = closes[-1]
        open_position = {
            "entry_date": entry_date,
            "entry_price": entry_price,
            "shares": shares_held,
            "final_close": final_close,
            "unrealized_pnl": (final_close - entry_price) * shares_held - entry_cost,
        }
        logger.info(
            "%s %s: Open position at end — %d shares, entry=%.4f, final_close=%.4f",
            ticker, strategy, shares_held, entry_price, final_close,
        )

    equity_curve = pd.Series(portfolio_values, index=dates, name="portfolio_value")
    daily_returns = equity_curve.pct_change().fillna(0.0)
    daily_returns.name = "daily_return"

    logger.info(
        "%s %s: %d completed trades, final equity=%.2f",
        ticker, strategy, len(trades), portfolio_values[-1],
    )

    return BacktestResult(
        ticker=ticker,
        strategy=strategy,
        equity_curve=equity_curve,
        daily_returns=daily_returns,
        trades=trades,
        open_position=open_position,
    )


def run_all_strategies(
    ohlcv: pd.DataFrame,
    signals: Dict[str, Tuple[pd.Series, pd.Series]],
    ticker: str = "",
    initial_capital: float = INITIAL_CAPITAL,
    cost_rate: float = COST_RATE,
) -> Dict[str, BacktestResult]:
    """
    Run backtest for multiple strategies on the same OHLCV data.

    Parameters
    ----------
    ohlcv : pd.DataFrame
        OHLCV DataFrame.
    signals : dict
        Mapping from strategy name to (buy_signal, sell_signal) tuple.
    ticker : str
        Ticker name.
    initial_capital : float
        Starting capital.
    cost_rate : float
        One-way transaction cost rate.

    Returns
    -------
    dict
        Mapping from strategy name to BacktestResult.
    """
    results = {}
    for strategy_name, (buy, sell) in signals.items():
        results[strategy_name] = run_backtest(
            ohlcv=ohlcv,
            buy_signal=buy,
            sell_signal=sell,
            ticker=ticker,
            strategy=strategy_name,
            initial_capital=initial_capital,
            cost_rate=cost_rate,
        )
    return results
