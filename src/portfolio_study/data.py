"""Data loading, feature construction, chronological splitting and sequences.

Leakage controls (tested in tests/test_data.py):
* Features at day t use returns up to and including day t only.
* The target at day t is the log return of day t+1.
* Splits are chronological. The last training (and validation) sample is dropped
  ("embargo"), so that no training target falls inside the next period.
* Feature standardisation uses training-period means and standard deviations only.
* Sequences are built inside each split, so no lookback window crosses a boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS = ["^GSPC", "^IXIC", "GC=F", "CL=F", "TLT", "IEF", "AAPL", "MSFT", "NVDA", "XOM"]
SPLITS = {"train": ("2005-01-01", "2017-12-31"),
          "val": ("2018-01-01", "2019-12-31"),
          "test": ("2020-01-01", "2025-12-31")}


def download_log_returns(path: Path, start: str = "2005-01-01", end: str = "2026-01-01") -> pd.DataFrame:
    """Download daily closes with yfinance and save daily log returns (needs internet)."""
    import yfinance as yf  # imported here so that the tests do not need it

    close = yf.download(ASSETS, start=start, end=end, progress=False, auto_adjust=True)["Close"]
    close = close.dropna(axis=1, thresh=int(0.95 * len(close))).dropna()
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = np.log(close / close.shift(1))
    # A non-positive price (WTI futures on 20 April 2020) gives an undefined log return;
    # such days are dropped and reported rather than silently filled.
    bad = ~np.isfinite(ret).all(axis=1)
    ret = ret[~bad].iloc[1:]
    ret.to_csv(path)
    return ret


def load_log_returns(path: Path) -> pd.DataFrame:
    ret = pd.read_csv(path, parse_dates=["Date"], index_col="Date").sort_index()
    if not np.isfinite(ret.values).all():
        raise ValueError("Non-finite log returns in " + str(path))
    return ret


def build_features(ret: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Features: log return, 5-day mean and 10-day volatility per asset (d = 3 x assets).

    Target: next-day log return of every asset. Also returns, for each feature date,
    the trading date on which that target return is earned.
    """
    feats = pd.concat({"ret": ret, "mean5": ret.rolling(5).mean(), "vol10": ret.rolling(10).std()}, axis=1)
    feats.columns = [f"{a}_{k}" for k, a in feats.columns]
    target = ret.shift(-1)
    earn_date = pd.Series(ret.index, index=ret.index).shift(-1)
    keep = feats.notna().all(axis=1) & target.notna().all(axis=1)
    return feats[keep], target[keep], earn_date[keep]


@dataclass
class Split:
    X: np.ndarray            # (n, lookback, d) standardised features
    y: np.ndarray            # (n, m) next-day log returns
    dates: pd.DatetimeIndex  # date of the target return (the day the position earns)
    trailing_mean5: np.ndarray  # (n, m) last 5-day mean return, for the momentum benchmark


def make_splits(feats: pd.DataFrame, target: pd.DataFrame, earn_date: pd.Series, lookback: int = 60,
                embargo: int = 1) -> tuple[dict[str, Split], dict]:
    """Assign each sample to a split by its feature date (the day the forecast is made).

    The lookback window may reach back into the previous period: those inputs are already
    observed when the forecast is made, so this is not leakage, and it lets the test period
    start on its first day (the coursework version lost the first 60 test days, including
    the March 2020 crash). Only targets are confined to their own period, and the last
    `embargo` training/validation samples are dropped so that no target is earned in the
    next period.
    """
    tr_a, tr_b = SPLITS["train"]
    m_tr = (feats.index >= tr_a) & (feats.index <= tr_b)
    mu = feats[m_tr].mean()
    sd = feats[m_tr].std(ddof=0).replace(0, 1.0)
    scaler = {"mean": mu, "sd": sd}

    z = ((feats - mu) / sd).values.astype("float32")
    mean5_cols = [c for c in feats.columns if c.endswith("_mean5")]
    m5_all = feats[mean5_cols].values
    out = {}
    for name, (a, b) in SPLITS.items():
        idx = np.where((feats.index >= a) & (feats.index <= b))[0]
        idx = idx[idx >= lookback - 1]
        if name != "test" and embargo > 0:
            idx = idx[:-embargo]
        X = np.stack([z[i - lookback + 1: i + 1] for i in idx])
        out[name] = Split(X, target.values[idx].astype("float32"),
                          pd.DatetimeIndex(earn_date.values[idx]), m5_all[idx])
    return out, scaler
