"""
VP-MACD parameter sensitivity analysis.

Systematically varies unresolved implementation assumptions:
- Factor 1: Adjusted-price lookback N in {5, 9, 12, 20, 26}
- Factor 2: Sigma interpretation mode
- Factor 3: Timing of P_t* (include/exclude current day)
- Factor 4: EMA initialization (handled by pandas ewm adjust=False)
- Factor 5: Daily portfolio valuation convention (close-to-close, default)
- Factor 6: End-of-sample handling (mark at final close, default)

Custom implementation — Context7 found no library equivalent.
"""

import itertools
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.backtester import COST_RATE, INITIAL_CAPITAL, run_backtest
from src.calibration import PUBLISHED_LAMBDAS
from src.indicators import compute_vp_macd, generate_strategy_c_signals
from src.metrics import compute_all_metrics

logger = logging.getLogger(__name__)

# Paper-published VP-MACD trade count targets for test period
PAPER_TRADE_COUNTS = {"SPY": 6, "QQQ": 21, "DIA": 13}

# Paper-published VP-MACD test metrics (approximate)
PAPER_METRICS = {
    "SPY": {"n_trades": 6},
    "QQQ": {"n_trades": 21},
    "DIA": {"n_trades": 13},
}


@dataclass
class SensitivityConfig:
    """Configuration for a single VP-MACD sensitivity run."""

    n: int
    sigma_mode: str
    include_current_day: bool
    label: str = ""

    def __post_init__(self):
        if not self.label:
            self.label = (
                f"N{self.n}_sigma{self.sigma_mode[:6]}_"
                f"{'incl' if self.include_current_day else 'excl'}"
            )


def build_config_grid(
    n_values: List[int] = None,
    sigma_modes: List[str] = None,
    include_current_day_options: List[bool] = None,
) -> List[SensitivityConfig]:
    """
    Build the full configuration grid for sensitivity analysis.

    Parameters
    ----------
    n_values : list of int
        Lookback N values to test.
    sigma_modes : list of str
        Sigma interpretation modes.
    include_current_day_options : list of bool
        Whether to include current day in P_t* sum.

    Returns
    -------
    list of SensitivityConfig
        All configurations to test.
    """
    if n_values is None:
        n_values = [5, 9, 12, 20, 26]
    if sigma_modes is None:
        sigma_modes = ["rolling_range_std", "normalized_range"]
    if include_current_day_options is None:
        include_current_day_options = [False, True]

    configs = []
    for n, sigma_mode, include_current in itertools.product(
        n_values, sigma_modes, include_current_day_options
    ):
        configs.append(SensitivityConfig(
            n=n,
            sigma_mode=sigma_mode,
            include_current_day=include_current,
        ))

    logger.info("Built sensitivity grid: %d configurations", len(configs))
    return configs


def run_sensitivity_config(
    ohlcv: pd.DataFrame,
    config: SensitivityConfig,
    ticker: str,
    lam: float,
    period: str = "test",
    initial_capital: float = INITIAL_CAPITAL,
    cost_rate: float = COST_RATE,
) -> Dict:
    """
    Run a single VP-MACD configuration and return metrics.

    Parameters
    ----------
    ohlcv : pd.DataFrame
        OHLCV data for the evaluation period.
    config : SensitivityConfig
        VP-MACD construction parameters.
    ticker : str
        Ticker symbol.
    lam : float
        Lambda value for buy threshold.
    period : str
        'train' or 'test' for logging.
    initial_capital : float
        Starting capital.
    cost_rate : float
        One-way transaction cost rate.

    Returns
    -------
    dict
        Metrics plus configuration details.
    """
    try:
        vp_macd_line, vp_signal_line, p_star = compute_vp_macd(
            ohlcv,
            n=config.n,
            sigma_mode=config.sigma_mode,
            include_current_day=config.include_current_day,
        )
        buy, sell = generate_strategy_c_signals(vp_macd_line, vp_signal_line, lam)
        result = run_backtest(
            ohlcv=ohlcv,
            buy_signal=buy,
            sell_signal=sell,
            ticker=ticker,
            strategy=f"C_{config.label}",
            initial_capital=initial_capital,
            cost_rate=cost_rate,
        )
        m = compute_all_metrics(result, initial_capital)
        m.update({
            "config_label": config.label,
            "n": config.n,
            "sigma_mode": config.sigma_mode,
            "include_current_day": config.include_current_day,
            "lambda": lam,
            "ticker": ticker,
            "period": period,
        })
        return m
    except Exception as e:
        logger.error("Config %s failed for %s: %s", config.label, ticker, e)
        return {
            "config_label": config.label,
            "n": config.n,
            "sigma_mode": config.sigma_mode,
            "include_current_day": config.include_current_day,
            "lambda": lam,
            "ticker": ticker,
            "period": period,
            "error": str(e),
        }


def compute_distance_to_paper(
    row: pd.Series,
    ticker: str,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    """
    Compute weighted distance from a configuration's results to paper targets.

    Parameters
    ----------
    row : pd.Series
        Metrics row from sensitivity results.
    ticker : str
        Ticker symbol.
    weights : dict, optional
        Weights for each metric in distance computation.

    Returns
    -------
    float
        Distance score (lower = closer to paper).
    """
    if weights is None:
        weights = {"n_trades": 2.0}  # Trade count is strongest indicator

    paper = PAPER_METRICS.get(ticker, {})
    distance = 0.0

    if "n_trades" in weights and "n_trades" in paper:
        paper_n = paper["n_trades"]
        actual_n = row.get("n_trades", np.nan)
        if not np.isnan(actual_n):
            distance += weights["n_trades"] * abs(actual_n - paper_n)
        else:
            distance += weights["n_trades"] * paper_n  # penalize NaN

    return distance


def run_full_sensitivity(
    test_data: Dict[str, pd.DataFrame],
    train_data: Optional[Dict[str, pd.DataFrame]] = None,
    configs: Optional[List[SensitivityConfig]] = None,
    use_published_lambdas: bool = True,
) -> pd.DataFrame:
    """
    Run full sensitivity analysis across all tickers and configurations.

    Parameters
    ----------
    test_data : dict
        Mapping from ticker to test period OHLCV.
    train_data : dict, optional
        Mapping from ticker to training period OHLCV (for calibration if needed).
    configs : list of SensitivityConfig, optional
        Configurations to test. If None, uses default grid.
    use_published_lambdas : bool
        If True, use paper's published lambda values.

    Returns
    -------
    pd.DataFrame
        Full sensitivity results with distance-to-paper scores.
    """
    if configs is None:
        configs = build_config_grid()

    all_rows = []
    for ticker, ohlcv in test_data.items():
        lam = PUBLISHED_LAMBDAS["C"][ticker] if use_published_lambdas else 0.90

        for config in configs:
            row = run_sensitivity_config(
                ohlcv=ohlcv,
                config=config,
                ticker=ticker,
                lam=lam,
                period="test",
            )
            row["distance_to_paper"] = compute_distance_to_paper(
                pd.Series(row), ticker
            )
            all_rows.append(row)
            logger.debug(
                "%s config=%s: trades=%s, dist=%.2f",
                ticker,
                config.label,
                row.get("n_trades", "N/A"),
                row.get("distance_to_paper", np.nan),
            )

    df = pd.DataFrame(all_rows)
    return df


def find_best_configs(
    sensitivity_df: pd.DataFrame,
    top_n: int = 3,
) -> pd.DataFrame:
    """
    Find the best configurations per ticker by distance to paper.

    Parameters
    ----------
    sensitivity_df : pd.DataFrame
        Full sensitivity results.
    top_n : int
        Number of top configurations to return per ticker.

    Returns
    -------
    pd.DataFrame
        Top configurations per ticker.
    """
    rows = []
    for ticker in sensitivity_df["ticker"].unique():
        sub = sensitivity_df[sensitivity_df["ticker"] == ticker].copy()
        sub = sub.sort_values("distance_to_paper")
        rows.append(sub.head(top_n))

    return pd.concat(rows, ignore_index=True)
