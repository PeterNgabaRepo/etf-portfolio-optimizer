"""Walk-forward test: choose weights on past data only, then hold them."""
import numpy as np
import pandas as pd

from .optimize import max_sharpe, min_variance


def choose_weights(rule, history, risk_free, cap):
    n = history.shape[1]
    if rule == "equal":
        return np.full(n, 1 / n)
    if rule == "sp500":
        return (history.columns == "VOO").astype(float)
    if rule == "min_variance":
        return min_variance(history.cov(), cap)
    if rule == "max_sharpe":
        return max_sharpe(history.mean(), history.cov(), risk_free.mean(), cap)
    raise ValueError(f"Unknown rule: {rule}")


def walk_forward(returns, risk_free, rule, window=104, hold=13, cap=0.25, cost=0.001):
    """Rebalance every `hold` weeks using only the previous `window` weeks.

    `cost` is charged on each dollar traded. Weights drift between rebalances.
    """
    weights, net, history_of_weights = None, [], {}
    for i in range(window, len(returns)):
        fee = 0.0
        if (i - window) % hold == 0:
            past = slice(i - window, i)
            target = choose_weights(rule, returns.iloc[past], risk_free.iloc[past], cap)
            fee = cost * np.abs(target - (0 if weights is None else weights)).sum()
            weights = target
            history_of_weights[returns.index[i]] = target
        week = returns.iloc[i].to_numpy()
        gross = weights @ week
        net.append((1 - fee) * (1 + gross) - 1)
        weights = weights * (1 + week) / (1 + gross)
    series = pd.Series(net, index=returns.index[window:], name=rule)
    return series, pd.DataFrame(history_of_weights, index=returns.columns).T


def summarize(net, risk_free):
    excess = net - risk_free.reindex(net.index)
    wealth = (1 + net).cumprod()
    peak = np.maximum(wealth.cummax(), 1.0)
    return {
        "annual_return": float(wealth.iloc[-1] ** (52 / len(net)) - 1),
        "annual_volatility": float(net.std() * np.sqrt(52)),
        "sharpe": float(excess.mean() / net.std() * np.sqrt(52)),
        "max_drawdown": float((wealth / peak - 1).min()),
    }


def sharpe_gap_interval(a, b, risk_free, draws=5000, block=8, seed=0):
    """95% block-bootstrap interval for Sharpe(a) - Sharpe(b)."""
    rng = np.random.default_rng(seed)
    rf = risk_free.reindex(a.index)
    x, y = (a - rf).to_numpy(), (b - rf).to_numpy()
    n = len(x)
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block))))
    rows = ((starts[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    sharpe = lambda v: v[rows].mean(1) / v[rows].std(1, ddof=1) * np.sqrt(52)
    return [float(q) for q in np.quantile(sharpe(x) - sharpe(y), [0.025, 0.975])]
