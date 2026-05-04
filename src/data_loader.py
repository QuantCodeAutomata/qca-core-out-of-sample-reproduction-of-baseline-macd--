"""
Data loading module for MACD strategy reproduction.

Downloads daily OHLCV data from Yahoo Finance for SPY, QQQ, and DIA.
Splits into training (2018-2022) and testing (2023-2026) periods.
"""

import logging
import os
from typing import Dict, Optional, Tuple

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

TICKERS = ["SPY", "QQQ", "DIA"]
FULL_START = "2018-01-01"
FULL_END = "2026-03-01"  # inclusive through 2026-02-28
TRAIN_END = "2022-12-31"
TEST_START = "2023-01-01"
TEST_END = "2026-02-28"

# Paper validation targets
EXPECTED_TRAIN_OBS = 1259
EXPECTED_TEST_OBS = 791


def download_ohlcv(
    tickers: list[str] = TICKERS,
    start: str = FULL_START,
    end: str = FULL_END,
    cache_dir: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Download daily OHLCV data from Yahoo Finance.

    Parameters
    ----------
    tickers : list of str
        Ticker symbols to download.
    start : str
        Start date in YYYY-MM-DD format.
    end : str
        End date in YYYY-MM-DD format (exclusive in yfinance).
    cache_dir : str, optional
        Directory to cache downloaded data as CSV files.

    Returns
    -------
    dict
        Mapping from ticker to DataFrame with columns Open, High, Low, Close, Volume.
    """
    result: Dict[str, pd.DataFrame] = {}

    for ticker in tickers:
        cache_path = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            cache_path = os.path.join(cache_dir, f"{ticker}_ohlcv.csv")

        if cache_path and os.path.exists(cache_path):
            logger.info("Loading %s from cache: %s", ticker, cache_path)
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        else:
            logger.info("Downloading %s from Yahoo Finance (%s to %s)", ticker, start, end)
            raw = yf.download(
                ticker,
                start=start,
                end=end,
                auto_adjust=False,
                progress=False,
            )
            # Flatten multi-level columns if present
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.index = pd.to_datetime(df.index)
            df.sort_index(inplace=True)
            df.dropna(how="all", inplace=True)

            if cache_path:
                df.to_csv(cache_path)
                logger.info("Cached %s to %s", ticker, cache_path)

        # Validate unique dates
        assert df.index.is_unique, f"{ticker}: duplicate dates found"
        assert df.index.is_monotonic_increasing, f"{ticker}: dates not sorted"

        result[ticker] = df
        logger.info(
            "%s: %d total observations (%s to %s)",
            ticker,
            len(df),
            df.index[0].date(),
            df.index[-1].date(),
        )

    return result


def split_train_test(
    df: pd.DataFrame,
    train_end: str = TRAIN_END,
    test_start: str = TEST_START,
    test_end: str = TEST_END,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split OHLCV DataFrame into training and testing periods.

    Parameters
    ----------
    df : pd.DataFrame
        Full OHLCV DataFrame with DatetimeIndex.
    train_end : str
        Last date (inclusive) of training period.
    test_start : str
        First date (inclusive) of testing period.
    test_end : str
        Last date (inclusive) of testing period.

    Returns
    -------
    tuple
        (train_df, test_df)
    """
    train = df.loc[:train_end].copy()
    test = df.loc[test_start:test_end].copy()

    logger.info(
        "Train: %d obs (%s to %s), Test: %d obs (%s to %s)",
        len(train),
        train.index[0].date() if len(train) > 0 else "N/A",
        train.index[-1].date() if len(train) > 0 else "N/A",
        len(test),
        test.index[0].date() if len(test) > 0 else "N/A",
        test.index[-1].date() if len(test) > 0 else "N/A",
    )

    # Validate against paper targets
    if abs(len(train) - EXPECTED_TRAIN_OBS) > 20:
        logger.warning(
            "Training obs %d differs from paper target %d by >20",
            len(train),
            EXPECTED_TRAIN_OBS,
        )
    if abs(len(test) - EXPECTED_TEST_OBS) > 20:
        logger.warning(
            "Testing obs %d differs from paper target %d by >20",
            len(test),
            EXPECTED_TEST_OBS,
        )

    return train, test


def load_all_data(
    cache_dir: Optional[str] = None,
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Download and split data for all tickers.

    Parameters
    ----------
    cache_dir : str, optional
        Directory to cache raw OHLCV data.

    Returns
    -------
    dict
        Nested dict: {ticker: {'full': df, 'train': df, 'test': df}}
    """
    raw_data = download_ohlcv(tickers=TICKERS, cache_dir=cache_dir)
    all_data: Dict[str, Dict[str, pd.DataFrame]] = {}

    for ticker, df in raw_data.items():
        train, test = split_train_test(df)
        all_data[ticker] = {"full": df, "train": train, "test": test}

    return all_data
