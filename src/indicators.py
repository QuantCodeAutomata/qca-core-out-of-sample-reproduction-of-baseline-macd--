"""
Indicator computation for MACD strategy reproduction.

Implements:
- Standard MACD (12, 26, 9) using pandas EWM
- VP-MACD (Volume-Price adjusted MACD) — custom implementation

Note: Standard MACD uses ta library (Context7 confirmed).
VP-MACD is custom — Context7 found no library equivalent (paper Eq. for P_t*).
"""

import logging
from typing import Literal, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# MACD default parameters
FAST = 12
SLOW = 26
SIGNAL = 9

# VP-MACD default parameters
VP_LOOKBACK_N = 20  # Assumption: paper omits N; using 20 trading days


def compute_ema(series: pd.Series, span: int) -> pd.Series:
    """
    Compute EMA using alpha = 2/(span+1), seeded from first observation.

    EMA_t = alpha * x_t + (1 - alpha) * EMA_{t-1}
    Matches paper formula with adjust=False in pandas ewm.

    Parameters
    ----------
    series : pd.Series
        Input price series.
    span : int
        EMA span (n), giving alpha = 2/(n+1).

    Returns
    -------
    pd.Series
        EMA values.
    """
    return series.ewm(span=span, adjust=False).mean()


def compute_macd(
    close: pd.Series,
    fast: int = FAST,
    slow: int = SLOW,
    signal: int = SIGNAL,
) -> Tuple[pd.Series, pd.Series]:
    """
    Compute standard MACD line and signal line.

    MACD_t = EMA_fast(Close_t) - EMA_slow(Close_t)
    Signal_t = EMA_signal(MACD_t)

    Using pandas ewm with adjust=False (paper-faithful EMA formula).
    # Using pandas ewm — Context7 confirmed ta library uses same EWM convention

    Parameters
    ----------
    close : pd.Series
        Daily close price series.
    fast : int
        Fast EMA span (default 12).
    slow : int
        Slow EMA span (default 26).
    signal : int
        Signal EMA span (default 9).

    Returns
    -------
    tuple
        (macd_line, signal_line) as pd.Series with same index as close.
    """
    ema_fast = compute_ema(close, fast)
    ema_slow = compute_ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = compute_ema(macd_line, signal)
    return macd_line, signal_line


def compute_vp_macd(
    ohlcv: pd.DataFrame,
    fast: int = FAST,
    slow: int = SLOW,
    signal: int = SIGNAL,
    n: int = VP_LOOKBACK_N,
    sigma_mode: Literal["rolling_range_std", "normalized_range", "rolling_return_std"] = "rolling_range_std",
    include_current_day: bool = False,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Compute VP-MACD (Volume-Price adjusted MACD) and its signal line.

    Custom implementation — Context7 found no library equivalent (paper Eq. for P_t*).

    Adjusted price formula (paper):
        P_t* = [sum_{i=t-N}^{t-1} Close_i * Volume_i * sigma_i * r_i]
               / [sum_{i=t-N}^{t-1} Volume_i]

    where:
        r_i = |Close_i - Open_i| / (High_i - Low_i)   [body-to-range ratio]
        sigma_i = volatility measure (see sigma_mode)

    Implementation assumptions (paper omits N and sigma definition):
    - N = VP_LOOKBACK_N (default 20) — paper does not disclose this value
    - sigma_mode controls interpretation of sigma_i:
        'rolling_range_std': rolling std of (High-Low) over N days / Close
        'normalized_range': (High-Low) / Close  [same-day, text-consistent]
        'rolling_return_std': rolling std of daily returns / Close

    Parameters
    ----------
    ohlcv : pd.DataFrame
        DataFrame with columns Open, High, Low, Close, Volume.
    fast : int
        Fast EMA span for VP-MACD (default 12).
    slow : int
        Slow EMA span for VP-MACD (default 26).
    signal : int
        Signal EMA span (default 9).
    n : int
        Lookback window for adjusted price P_t* (default 20).
    sigma_mode : str
        Interpretation of sigma_i. One of:
        'rolling_range_std', 'normalized_range', 'rolling_return_std'.
    include_current_day : bool
        If True, include day t in the P_t* sum (uses t-N+1 to t).
        If False (default), use t-N to t-1 (strict look-ahead prevention).

    Returns
    -------
    tuple
        (vp_macd_line, vp_signal_line, p_star) as pd.Series.
    """
    open_ = ohlcv["Open"]
    high = ohlcv["High"]
    low = ohlcv["Low"]
    close = ohlcv["Close"]
    volume = ohlcv["Volume"]

    # r_i = |Close_i - Open_i| / (High_i - Low_i), guard against zero range
    daily_range = high - low
    daily_range_safe = daily_range.replace(0, np.nan)
    r = (close - open_).abs() / daily_range_safe
    r = r.fillna(0.0)  # zero range → zero body ratio

    # sigma_i: volatility measure
    if sigma_mode == "rolling_range_std":
        # Rolling std of (High - Low) over N days divided by Close
        # Assumption: rolling window = N (same as lookback)
        sigma = daily_range.rolling(window=n, min_periods=1).std() / close
    elif sigma_mode == "normalized_range":
        # Same-day normalized range: (High - Low) / Close
        sigma = daily_range / close
    elif sigma_mode == "rolling_return_std":
        # Rolling std of daily log returns divided by Close
        log_ret = np.log(close / close.shift(1))
        sigma = log_ret.rolling(window=n, min_periods=1).std() / close
    else:
        raise ValueError(f"Unknown sigma_mode: {sigma_mode}")

    # Weighted components: Close * Volume * sigma * r
    weight_component = close * volume * sigma * r

    # Compute P_t* using rolling sum
    # Default: use t-N to t-1 (exclude current day) — no look-ahead
    if include_current_day:
        # Use t-N+1 to t (include current day)
        p_star_num = weight_component.rolling(window=n, min_periods=1).sum()
        p_star_den = volume.rolling(window=n, min_periods=1).sum()
    else:
        # Use t-N to t-1 (shift by 1 to exclude current day)
        p_star_num = weight_component.rolling(window=n, min_periods=1).sum().shift(1)
        p_star_den = volume.rolling(window=n, min_periods=1).sum().shift(1)

    p_star_den_safe = p_star_den.replace(0, np.nan)
    p_star = p_star_num / p_star_den_safe
    p_star = p_star.ffill()

    # VP-MACD = EMA_fast(P*) - EMA_slow(P*)
    vp_macd_line = compute_ema(p_star, fast) - compute_ema(p_star, slow)
    vp_signal_line = compute_ema(vp_macd_line, signal)

    logger.debug(
        "VP-MACD computed: N=%d, sigma_mode=%s, include_current=%s",
        n,
        sigma_mode,
        include_current_day,
    )

    return vp_macd_line, vp_signal_line, p_star


def generate_strategy_a_signals(
    macd: pd.Series,
    signal: pd.Series,
) -> Tuple[pd.Series, pd.Series]:
    """
    Generate Strategy A (standard MACD crossover) signals.

    Buy on day t if MACD_{t-1} <= Signal_{t-1} and MACD_t > Signal_t
    Sell on day t if MACD_{t-1} >= Signal_{t-1} and MACD_t < Signal_t

    Parameters
    ----------
    macd : pd.Series
        MACD line values.
    signal : pd.Series
        Signal line values.

    Returns
    -------
    tuple
        (buy_signal, sell_signal) as boolean pd.Series.
    """
    macd_prev = macd.shift(1)
    signal_prev = signal.shift(1)

    buy = (macd_prev <= signal_prev) & (macd > signal)
    sell = (macd_prev >= signal_prev) & (macd < signal)

    return buy.fillna(False), sell.fillna(False)


def generate_strategy_b_signals(
    macd: pd.Series,
    signal: pd.Series,
    lam: float,
) -> Tuple[pd.Series, pd.Series]:
    """
    Generate Strategy B (MACD + lambda-adjusted buy threshold) signals.

    Buy on day t if MACD_{t-1} <= lambda*Signal_{t-1} and MACD_t > lambda*Signal_t
    Sell on day t if MACD_{t-1} >= Signal_{t-1} and MACD_t < Signal_t (standard)

    Parameters
    ----------
    macd : pd.Series
        MACD line values.
    signal : pd.Series
        Signal line values.
    lam : float
        Lambda multiplier for asymmetric buy threshold.

    Returns
    -------
    tuple
        (buy_signal, sell_signal) as boolean pd.Series.
    """
    macd_prev = macd.shift(1)
    signal_prev = signal.shift(1)

    buy = (macd_prev <= lam * signal_prev) & (macd > lam * signal)
    sell = (macd_prev >= signal_prev) & (macd < signal)

    return buy.fillna(False), sell.fillna(False)


def generate_strategy_c_signals(
    vp_macd: pd.Series,
    vp_signal: pd.Series,
    lam: float,
) -> Tuple[pd.Series, pd.Series]:
    """
    Generate Strategy C (VP-MACD + lambda-adjusted buy threshold) signals.

    Buy on day t if VP-MACD_{t-1} <= lambda*Signal_{t-1} and VP-MACD_t > lambda*Signal_t
    Sell on day t if VP-MACD_{t-1} >= Signal_{t-1} and VP-MACD_t < Signal_t

    Parameters
    ----------
    vp_macd : pd.Series
        VP-MACD line values.
    vp_signal : pd.Series
        VP-MACD signal line values.
    lam : float
        Lambda multiplier for asymmetric buy threshold.

    Returns
    -------
    tuple
        (buy_signal, sell_signal) as boolean pd.Series.
    """
    vp_prev = vp_macd.shift(1)
    sig_prev = vp_signal.shift(1)

    buy = (vp_prev <= lam * sig_prev) & (vp_macd > lam * vp_signal)
    sell = (vp_prev >= sig_prev) & (vp_macd < vp_signal)

    return buy.fillna(False), sell.fillna(False)
