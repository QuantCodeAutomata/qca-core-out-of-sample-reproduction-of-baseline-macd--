# MACD Strategy Reproduction: Core Out-of-Sample Analysis

Reproduction of a quantitative finance paper comparing three long-only daily trading strategies
on SPY, QQQ, and DIA ETFs:

- **Strategy A**: Traditional MACD signal-line crossover
- **Strategy B**: MACD with asymmetric lambda-adjusted buy threshold
- **Strategy C**: Volume-Price-adjusted MACD (VP-MACD) with lambda-adjusted buy threshold

## Repository Structure

```
repo/
├── data/               # Data loading scripts and cached OHLCV data
├── src/                # Core implementation
│   ├── data_loader.py  # Yahoo Finance OHLCV download
│   ├── indicators.py   # MACD and VP-MACD indicator computation
│   ├── backtester.py   # Event-driven backtester
│   ├── metrics.py      # Performance metrics (Sharpe, drawdown, expectancy, etc.)
│   ├── calibration.py  # Lambda grid-search calibration
│   ├── stats_tests.py  # t-tests and Newey-West HAC tests
│   ├── bootstrap.py    # Circular block bootstrap
│   └── sensitivity.py  # VP-MACD parameter sensitivity analysis
├── exp/                # Experiment scripts
│   ├── exp_1_core_reproduction.py
│   ├── exp_2_lambda_calibration.py
│   ├── exp_3_statistical_tests.py
│   ├── exp_4_bootstrap.py
│   └── exp_5_sensitivity.py
├── tests/              # pytest test suite
│   ├── test_indicators.py
│   ├── test_backtester.py
│   ├── test_metrics.py
│   ├── test_calibration.py
│   ├── test_stats_tests.py
│   └── test_bootstrap.py
├── results/            # Output tables, plots, and RESULTS.md
│   └── RESULTS.md
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Running Experiments

```bash
# Run all experiments sequentially
python exp/exp_1_core_reproduction.py
python exp/exp_2_lambda_calibration.py
python exp/exp_3_statistical_tests.py
python exp/exp_4_bootstrap.py
python exp/exp_5_sensitivity.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Key Parameters

| Parameter | Value |
|-----------|-------|
| MACD fast EMA | 12 |
| MACD slow EMA | 26 |
| Signal EMA | 9 |
| Initial capital | $100,000 |
| Transaction cost | 4 bps one-way |
| Training period | 2018-01-01 to 2022-12-31 |
| Testing period | 2023-01-01 to 2026-02-28 |

## Published Lambda Values

| Ticker | MACD+Lambda | VP-MACD+Lambda |
|--------|-------------|----------------|
| SPY | 0.90 | 0.88 |
| QQQ | 0.84 | 0.98 |
| DIA | 0.92 | 0.86 |

## Implementation Assumptions

1. **VP-MACD lookback N**: Default 20 trading days (configurable)
2. **Sigma definition**: Rolling std of (High-Low) over N days divided by Close
3. **EMA initialization**: Seeded from first observation (adjust=False in pandas ewm)
4. **Portfolio valuation**: Close-to-close marking with next-open execution
5. **End-of-sample**: Open positions marked at final close for statistics
