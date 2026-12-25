import numpy as np
import pandas as pd
import pytest

from etfopt.backtest import summarize, walk_forward
from etfopt.data import TICKERS, load_prices, quality_report, weekly_returns
from etfopt.optimize import max_sharpe, min_variance
from etfopt.sample import sample_prices


@pytest.fixture
def prices():
    return sample_prices()


def test_two_asset_min_variance_matches_formula():
    a, b, c = 0.04, 0.09, 0.006
    w = min_variance([[a, c], [c, b]], cap=1)
    assert w[0] == pytest.approx((b - c) / (a + b - 2 * c), abs=1e-4)


def test_max_sharpe_matches_tangency_formula():
    mean, cov = np.array([0.08, 0.06]), np.array([[0.04, 0.006], [0.006, 0.02]])
    raw = np.linalg.solve(cov, mean - 0.02)
    assert max_sharpe(mean, cov, 0.02, cap=1) == pytest.approx(raw / raw.sum(), abs=1e-3)


def test_weights_respect_cap(prices):
    r = weekly_returns(prices)
    for w in (max_sharpe(r.mean(), r.cov()), min_variance(r.cov())):
        assert w.sum() == pytest.approx(1) and w.min() >= 0 and w.max() <= 0.25 + 1e-6


def test_impossible_cap_is_rejected():
    with pytest.raises(ValueError):
        min_variance(np.eye(3), cap=0.2)


def test_check_catches_misaligned_series(prices):
    assert quality_report(prices) == []
    broken = prices.copy()
    broken["VYM"] = np.roll(broken["VYM"].to_numpy(), 40)
    assert any("VYM" in w for w in quality_report(broken))


@pytest.mark.parametrize("rule", ["min_variance", "max_sharpe"])
def test_future_prices_do_not_change_past_weights(prices, rule):
    r = weekly_returns(prices)
    rf = pd.Series(0.0005, index=r.index)
    net, weights = walk_forward(r, rf, rule)
    changed = r.copy()
    changed.iloc[130:] *= -2
    net2, weights2 = walk_forward(changed, rf, rule)
    assert np.allclose(net.iloc[:26], net2.iloc[:26])
    assert np.allclose(weights.iloc[:3], weights2.iloc[:3])


def test_buy_and_hold_matches_the_fund(prices):
    r = weekly_returns(prices)
    net, _ = walk_forward(r, pd.Series(0.0, index=r.index), "sp500", cost=0)
    assert np.allclose(net, r["VOO"].iloc[104:])


def test_drawdown_counts_a_loss_in_the_first_week():
    dates = pd.date_range("2024-01-05", periods=3, freq="W-FRI")
    net = pd.Series([-0.10, 0.02, 0.01], index=dates)
    assert summarize(net, pd.Series(0.0, index=dates))["max_drawdown"] == pytest.approx(-0.10)


def test_prices_are_joined_by_date_not_by_row(tmp_path):
    dates = pd.date_range("2024-01-05", periods=5, freq="W-FRI")
    for k, ticker in enumerate(TICKERS):
        own = dates[1:] if k == 0 else dates
        pd.DataFrame({"date": own, "price": own.day}).to_csv(tmp_path / f"{ticker}.csv", index=False)
    loaded = load_prices(tmp_path)
    assert len(loaded) == 4
    assert (loaded.nunique(axis=1) == 1).all()
