"""python run.py uses made-up prices. Add --data data/private for real ones."""
import argparse
import json
from pathlib import Path

import pandas as pd

from etfopt.backtest import sharpe_gap_interval, summarize, walk_forward
from etfopt.data import load_prices, load_tbill, quality_report, weekly_returns
from etfopt.sample import sample_prices

RULES = ["sp500", "equal", "min_variance", "max_sharpe"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data")
    parser.add_argument("--out")
    args = parser.parse_args()

    prices = load_prices(args.data) if args.data else sample_prices()
    returns = weekly_returns(prices)
    if args.data:
        risk_free = load_tbill(Path(args.data) / "TBILL.csv", returns.index)
    else:
        risk_free = pd.Series(0.02 / 52, index=returns.index)
    warnings = quality_report(prices)

    nets, report = {}, {}
    for rule in RULES:
        nets[rule], _ = walk_forward(returns, risk_free, rule)
        report[rule] = summarize(nets[rule], risk_free)
    gaps = {f"{r}_minus_sp500": sharpe_gap_interval(nets[r], nets["sp500"], risk_free)
            for r in RULES if r != "sp500"}
    result = {
        "first_price": str(prices.index[0].date()), "last_price": str(prices.index[-1].date()),
        "test_start": str(nets["equal"].index[0].date()), "test_weeks": len(nets["equal"]),
        "data_warnings": warnings, "results": report, "sharpe_gap_95pct": gaps,
    }
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
