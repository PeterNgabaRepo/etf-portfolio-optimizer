# ETF portfolio optimizer

Picks weights for ten Vanguard ETFs with mean-variance optimization, then tests them on weeks the model has not seen. By Peter Ngaba.

## Result

The optimizer did not beat simply holding the S&P 500 fund.

| Portfolio | Return / year | Volatility | Sharpe | Worst drop |
|---|---|---|---|---|
| S&P 500 fund (VOO) | 21.0% | 15.8% | 0.99 | -17.0% |
| Equal split | 14.4% | 11.8% | 0.80 | -12.9% |
| Maximum Sharpe, 25% cap | 14.2% | 13.8% | 0.69 | -17.8% |
| Minimum variance, 25% cap | 10.5% | 9.7% | 0.60 | -9.0% |

80 weeks, January 2024 to July 2025. Minimum variance had the smallest swings, which is what it is built to do. With only 80 weeks, none of the Sharpe differences from the S&P 500 are statistically clear (95% block-bootstrap intervals all include zero).

## How the test works

1. Learn from the previous 104 weeks only.
2. Choose weights: no short positions, at most 25% in one fund.
3. Hold for 13 weeks, charge 0.10% on every dollar traded, repeat.

## A data error in the first version

This began as my Excel class project. Rebuilding it in Python with AI assistance showed that 4 of the 10 price columns (VOX, VNQ, VTWG, VYM) were pasted against the wrong dates. In the shared weeks, only 26% of VYM prices matched the source file. Its correlation with the total stock market looked like 0.25; it is 0.65.

Correcting the dates barely changed the best weights in that period, but the risk numbers were wrong. The code now joins prices by date and warns about large jumps and odd correlations.

## Run it

    pip install -r requirements.txt
    pytest
    python run.py

This uses made-up sample prices. To use real ones, put `VCR.csv` and the other nine (columns `date,price`) plus `TBILL.csv` (`date,rate`) in `data/private`, then run `python run.py --data data/private`. My price files are not included because I do not have the right to share them.

## Limits

- One short period, in which large US stocks did very well.
- Prices leave out dividends, for every portfolio.
- VOO and VTI are almost the same investment, so the 25% cap is looser than it looks.

The Excel version was my Fox School coursework. The Python version was written and tested with AI assistance. See the [walkthrough](docs/walkthrough.md).
