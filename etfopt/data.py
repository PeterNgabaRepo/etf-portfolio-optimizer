"""Load weekly prices by date and check them before any modelling."""
from pathlib import Path

import numpy as np
import pandas as pd

TICKERS = ["VCR", "VDC", "VHT", "VOO", "VOX", "VNQ", "VPU", "VTI", "VTWG", "VYM"]


def load_prices(folder):
    """Read <TICKER>.csv files (columns: date, price) and join them on date.

    Joining on date matters. The original spreadsheet pasted columns side by
    side, so series that started on different dates were silently misaligned.
    """
    series = {}
    for ticker in TICKERS:
        frame = pd.read_csv(Path(folder) / f"{ticker}.csv", parse_dates=["date"])
        if frame["date"].duplicated().any():
            raise ValueError(f"{ticker}: duplicate dates")
        series[ticker] = frame.set_index("date")["price"].astype(float)
    prices = pd.DataFrame(series).sort_index().dropna()
    if prices.empty:
        raise ValueError("The price files share no dates")
    return prices


def load_tbill(path, dates):
    """Weekly risk-free return from the 3-month T-bill rate (percent a year)."""
    frame = pd.read_csv(path, parse_dates=["date"]).dropna()
    rate = frame.set_index("date")["rate"].sort_index()
    return rate.reindex(dates, method="ffill") / 100 / 52


def weekly_returns(prices):
    return prices.pct_change().dropna()


def quality_report(prices, max_move=0.15, min_corr=0.40, market="VTI", max_gap_days=10):
    """Return a list of warnings. An empty list means no problem was found."""
    returns = weekly_returns(prices)
    warnings = []
    for ticker in returns:
        move = returns[ticker].abs().max()
        if move > max_move:
            when = returns[ticker].abs().idxmax().date()
            warnings.append(f"{ticker}: {move:.1%} move in the week ending {when}")
        corr = returns[ticker].corr(returns[market])
        if corr < min_corr:
            warnings.append(f"{ticker}: correlation with {market} is only {corr:.2f}")
    gap = int(np.max(np.diff(prices.index.values)) / np.timedelta64(1, "D"))
    if gap > max_gap_days:
        warnings.append(f"Largest gap between dates is {gap} days")
    return warnings
