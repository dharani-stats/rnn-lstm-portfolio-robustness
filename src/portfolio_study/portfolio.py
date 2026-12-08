"""Portfolio construction and performance metrics.

Conventions used throughout (and tested in tests/test_portfolio.py):

* Models forecast next-day **log** returns.
* Portfolio profit and loss uses **simple** returns, because a portfolio's simple
  return is the weighted sum of its assets' simple returns
  (r_p = sum_i w_i * R_i). Log returns do not add across assets.
* Cumulative wealth is the product of (1 + simple portfolio return).
* Sharpe ratios are annualised with sqrt(252) and a zero risk-free rate
  (stated, not estimated).
* Transaction costs are charged on **traded notional**, as a fraction of portfolio value:
  traded_t = sum_i |w_t,i - w_{t-1,i}^drift|  (buys + sells; the L1 change in weights),
  where w^drift are yesterday's weights after they have drifted with yesterday's returns.
  cost_t = c * traded_t. Conventional one-way **turnover** is half of this (0.5 * L1)
  once the portfolio is built; both are reported.
* Timing: weights for day t+1 are set using information up to the close of day t and are
  assumed to be traded at that same close. In practice the order would execute slightly
  later, so results ignore this execution lag and any slippage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def log_to_simple(log_returns: np.ndarray) -> np.ndarray:
    """Convert log returns to simple returns: R = exp(r) - 1."""
    return np.expm1(log_returns)


def softmax_weights(scores: np.ndarray, beta: float = 10.0) -> np.ndarray:
    """Long-only weights that sum to one: w_i ∝ exp(beta * score_i).

    Scores are shifted by their row maximum first for numerical stability
    (this does not change the weights).
    """
    z = beta * (scores - scores.max(axis=1, keepdims=True))
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def drifted_weights(weights: np.ndarray, simple_returns: np.ndarray) -> np.ndarray:
    """Weights at the end of each day, after prices have moved."""
    grown = weights * (1.0 + simple_returns)
    return grown / grown.sum(axis=1, keepdims=True)


def traded_notional(weights: np.ndarray, simple_returns: np.ndarray) -> np.ndarray:
    """Traded notional per day as a fraction of portfolio value (L1 change in weights).

    This counts buys and sells, so a full switch between two assets is 2.0.
    The first day is charged for building the portfolio from cash (value 1.0).
    """
    prev = np.vstack([np.zeros((1, weights.shape[1])),
                      drifted_weights(weights[:-1], simple_returns[:-1])])
    return np.abs(weights - prev).sum(axis=1)


def portfolio_returns(weights: np.ndarray, simple_returns: np.ndarray,
                      cost_bps: float = 0.0) -> np.ndarray:
    """Daily simple portfolio returns, net of proportional transaction costs."""
    gross = (weights * simple_returns).sum(axis=1)
    cost = (cost_bps / 1e4) * traded_notional(weights, simple_returns)
    return gross - cost


def performance(port_ret: np.ndarray, weights: np.ndarray | None = None,
                simple_returns: np.ndarray | None = None) -> dict:
    """Annualised performance summary of a daily simple-return series."""
    port_ret = np.asarray(port_ret, dtype=float)
    wealth = np.cumprod(1.0 + port_ret)
    years = len(port_ret) / TRADING_DAYS
    ann_ret = wealth[-1] ** (1.0 / years) - 1.0
    ann_vol = port_ret.std(ddof=1) * np.sqrt(TRADING_DAYS)
    sd = port_ret.std(ddof=1)
    sharpe = port_ret.mean() / sd * np.sqrt(TRADING_DAYS) if sd > 0 else float("nan")
    # Include the initial wealth of 1, so that a loss on day one counts as a drawdown.
    path = np.concatenate([[1.0], wealth])
    peak = np.maximum.accumulate(path)
    max_dd = (path / peak - 1.0).min()
    out = {
        "cumulative_return": wealth[-1] - 1.0,
        "annualised_return": ann_ret,
        "annualised_volatility": ann_vol,
        "sharpe_annualised": sharpe,
        "max_drawdown": max_dd,
    }
    if weights is not None and simple_returns is not None:
        traded = traded_notional(weights, simple_returns)[1:]   # exclude the initial build
        out["mean_daily_traded_notional"] = traded.mean()
        out["mean_daily_turnover_one_way"] = 0.5 * traded.mean()
    return out


def forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray, train_mean: np.ndarray) -> dict:
    """Out-of-sample forecast skill, pooled over assets.

    R2_oos compares squared error with two naive forecasts: zero and the training mean.
    Directional accuracy is the share of (day, asset) pairs with the correct sign.
    """
    sse = ((y_true - y_pred) ** 2).sum()
    sse_zero = (y_true ** 2).sum()
    sse_mean = ((y_true - train_mean) ** 2).sum()
    return {
        "r2_oos_vs_zero": 1.0 - sse / sse_zero,
        "r2_oos_vs_train_mean": 1.0 - sse / sse_mean,
        "directional_accuracy": (np.sign(y_true) == np.sign(y_pred)).mean(),
    }


def period_mask(dates: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    return (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
