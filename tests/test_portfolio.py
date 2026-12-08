import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from portfolio_study import data as D  # noqa: E402
from portfolio_study import portfolio as P  # noqa: E402


def test_log_to_simple_round_trip():
    r = np.array([-0.5, -0.01, 0.0, 0.02, 0.3])
    assert np.allclose(np.log1p(P.log_to_simple(r)), r)


def test_portfolio_return_uses_simple_returns():
    # Two assets, equal weights: +10% log return and -10% log return.
    log_r = np.array([[0.1, -0.1]])
    R = P.log_to_simple(log_r)
    w = np.array([[0.5, 0.5]])
    expected = 0.5 * (np.exp(0.1) - 1) + 0.5 * (np.exp(-0.1) - 1)  # > 0, unlike the mean log return (0)
    assert np.isclose(P.portfolio_returns(w, R)[0], expected)
    assert expected > 0


def test_softmax_weights_sum_to_one_and_are_shift_invariant():
    s = np.random.default_rng(0).normal(size=(5, 4))
    w = P.softmax_weights(s, beta=3)
    assert np.allclose(w.sum(axis=1), 1)
    assert np.allclose(w, P.softmax_weights(s + 100, beta=3))


def test_tiny_forecasts_give_near_equal_weights_under_beta_10():
    s = np.full((1, 10), 0.001); s[0, 0] = 0.003   # forecasts of order 1e-3
    w = P.softmax_weights(s, beta=10)
    assert np.abs(w - 0.1).max() < 0.003


def test_turnover_and_costs():
    R = np.zeros((3, 2))                     # no price moves, so no drift
    w = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    to = P.traded_notional(w, R)
    assert np.allclose(to, [1.0, 0.0, 2.0])  # build, hold, full switch
    pr = P.portfolio_returns(w, R, cost_bps=10)
    assert np.allclose(pr, -0.001 * to)


def test_drift_means_buy_and_hold_has_no_turnover():
    R = np.array([[0.1, -0.1], [0.05, 0.0]])
    w0 = np.array([[0.5, 0.5]])
    w1 = P.drifted_weights(w0, R[:1])
    w = np.vstack([w0, w1])
    assert np.isclose(P.traded_notional(w, R)[1], 0.0)


def test_sharpe_is_annualised():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0005, 0.01, 2520)
    daily = r.mean() / r.std(ddof=1)
    assert np.isclose(P.performance(r)["sharpe_annualised"], daily * np.sqrt(252))


def test_max_drawdown_includes_initial_wealth():
    # A loss on the very first day is a drawdown from the starting wealth of 1.
    r = np.array([-0.2, 0.1, 0.05])
    assert np.isclose(P.performance(r)["max_drawdown"], -0.2)


def test_turnover_is_half_of_traded_notional():
    R = np.zeros((2, 2))
    w = np.array([[1.0, 0.0], [0.0, 1.0]])
    perf = P.performance(np.zeros(2), w, R)
    assert np.isclose(perf["mean_daily_traded_notional"], 2.0)
    assert np.isclose(perf["mean_daily_turnover_one_way"], 1.0)


def test_max_drawdown():
    r = np.array([0.1, -0.5, 0.2])
    # wealth 1.1, 0.55, 0.66 -> drawdown from 1.1 to 0.55 = -50%
    assert np.isclose(P.performance(r)["max_drawdown"], -0.5)


@pytest.fixture
def toy_returns():
    dates = pd.bdate_range("2016-01-01", "2021-12-31")
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(0, 0.01, (len(dates), 3)), index=dates, columns=["A", "B", "C"])


def test_features_use_only_past_and_target_is_next_day(toy_returns):
    feats, target, earn = D.build_features(toy_returns)
    t = feats.index[20]
    pos = toy_returns.index.get_loc(t)
    assert np.isclose(target.loc[t, "A"], toy_returns["A"].iloc[pos + 1])
    assert earn.loc[t] == toy_returns.index[pos + 1]
    assert np.isclose(feats.loc[t, "A_mean5"], toy_returns["A"].iloc[pos - 4: pos + 1].mean())


def test_splits_are_chronological_with_embargo(toy_returns, monkeypatch):
    monkeypatch.setattr(D, "SPLITS", {"train": ("2016-01-01", "2018-12-31"),
                                      "val": ("2019-01-01", "2019-12-31"),
                                      "test": ("2020-01-01", "2021-12-31")})
    feats, target, earn = D.build_features(toy_returns)
    S, scaler = D.make_splits(feats, target, earn, lookback=20)
    assert S["train"].dates.max() < pd.Timestamp("2019-01-01")   # no training target earned in validation
    assert S["val"].dates.max() < pd.Timestamp("2020-01-01")
    assert S["test"].dates.min() >= pd.Timestamp("2020-01-01")
    # scaler fitted on training dates only
    tr = feats[feats.index <= "2018-12-31"]
    assert np.allclose(scaler["mean"].values, tr.mean().values)
