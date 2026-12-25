# Walkthrough

**The question.** Given ten funds, what mix gives the most return for its risk, and does that mix keep working afterwards?

**Sharpe ratio.** (Return minus the T-bill rate) divided by volatility. Higher means more return per unit of risk.

**Maximum Sharpe.** Uses average past returns and the covariance matrix. Past averages are noisy, so the "best" mix often chases recent winners.

**Minimum variance.** Ignores returns and uses only the covariance matrix, which is easier to estimate.

**Walk-forward test.** On each rebalance date the code sees only the 104 weeks before it. `tests/test_etfopt.py` changes future prices and confirms the earlier weights do not move.

**Why the S&P 500 won.** Large technology stocks led this period. A 25% cap and a spread across sectors held less of them.

**Why bootstrap in blocks.** Nearby weeks are related, so the code resamples 8-week blocks instead of single weeks.

**What I would do next.** Use total returns with dividends, a longer history, and shrink the covariance matrix.
