"""Long-only portfolio weights with a cap on each fund."""
import numpy as np
from scipy.optimize import minimize


def _solve(objective, n, cap):
    if cap * n < 1 - 1e-12:
        raise ValueError("The cap is too low for the weights to add up to 1")
    result = minimize(
        objective, np.full(n, 1 / n), method="SLSQP",
        bounds=[(0, cap)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(result.message)
    weights = np.clip(result.x, 0, cap)
    return weights / weights.sum()


def max_sharpe(mean, cov, risk_free=0.0, cap=0.25):
    """Weights with the highest (return - risk-free) / volatility."""
    mean, cov = np.asarray(mean), np.asarray(cov)
    return _solve(lambda w: -(w @ mean - risk_free) / np.sqrt(w @ cov @ w), len(mean), cap)


def min_variance(cov, cap=0.25):
    """Weights with the lowest volatility. Uses no return forecast."""
    cov = np.asarray(cov)
    scale = np.trace(cov) / len(cov)
    return _solve(lambda w: w @ cov @ w / scale, len(cov), cap)
