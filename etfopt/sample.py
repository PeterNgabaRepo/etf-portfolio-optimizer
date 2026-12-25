"""Made-up weekly prices, so the project runs without any licensed data."""
import numpy as np
import pandas as pd

from .data import TICKERS


def sample_prices(weeks=200, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-03", periods=weeks, freq="W-FRI")
    market = rng.normal(0.002, 0.02, weeks)
    returns = {t: (0.7 + 0.06 * i) * market + rng.normal(0, 0.008, weeks)
               for i, t in enumerate(TICKERS)}
    return 100 * (1 + pd.DataFrame(returns, index=dates)).cumprod()
