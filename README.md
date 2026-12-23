![pod-shop](docs/header.png)

[![tests](https://github.com/manesh1x/pod-shop/actions/workflows/test.yml/badge.svg)](https://github.com/manesh1x/pod-shop/actions/workflows/test.yml)

A multi-strategy hedge fund in miniature. Four strategy teams, called pods, trade against each other. A central desk nets their orders, hedges out the market, enforces risk limits and shuts down losers. Investor accounts are kept to the cent.

**[Read the fund's report](https://manesh1x.github.io/pod-shop/)**

## Results

Real daily prices for 20 large US stocks, 1991 to 2022:

| | A year | Volatility | Sharpe | Worst drop |
|---|---|---|---|---|
| **Fund, before fees** | **1.1%** | 5.0% | 0.24 | 25% |
| Momentum | 1.1% | 3.8% | 0.29 | 12% |
| Reversal | 0.5% | 2.4% | 0.22 | 8% |
| Low beta | −1.0% | 3.4% | −0.29 | 30% |
| Pairs | −0.2% | 2.8% | −0.06 | 19% |

**It did its job, and it would still be a bad investment.** Correlation with the S&P 500 is −0.01. In the 2007 to 2009 crash the market lost 57% and the fund lost 5%. But textbook strategies on 20 famous stocks earn very little, and a standard fee of 2% a year plus 20% of gains turns that into a 26% loss over the whole period.

## How it works

```mermaid
flowchart LR
    P[Prices] --> M[Momentum] & R[Reversal] & L[Low beta] & Q[Pairs]
    M & R & L & Q --> S{Losing?<br/>cut at 5%, shut at 10%}
    S --> N[Net the orders]
    N --> K[Limits and<br/>market hedge]
    K --> T[Trade]
    T --> B[Investor books<br/>and fees]
```

- **Netting.** When one pod buys what another sells, nothing has to reach the market. That cuts trading from 38 to 30 times capital a year.
- **Limits.** Every day the book has to fit caps on size, single stocks, market exposure and volatility. A test checks all 8,060 days.
- **Books.** Each investor has their own high-water mark, so nobody pays twice for the same gain. Profits are split in whole cents with none lost. A test runs 3,000 days of random deposits and withdrawals and checks the books balance after each one.

## Two things I would point to

**Trading less made more.** The first version chased its ideal positions every day, and costs ate everything. Moving a quarter of the way each day fixed it. I picked that speed using only 1991 to 2005, then checked it on later years it had not seen. Run `python -m podshop speed` for the table.

**The risk estimate was wrong, and a test proved it.** Losses should exceed the daily risk estimate 1 day in 100, or 78 times here. They did 109 times. The estimate was slow to notice when markets turned wild. After rescaling past days to current conditions it was 88 times, which is within normal luck (p = 0.27).

## Run it

```bash
pip install -e ".[dev]"
python -m podshop run --html docs/index.html
python -m podshop speed
pytest
```

The most important test cuts the price history short, reruns the fund, and checks that every earlier position is identical to the last digit. If anything peeked ahead, it would fail.

## Limits

- **These 20 stocks were picked by hindsight.** All of them survived, which flatters the results.
- Costs are a flat 0.05% of each trade. Trading was far more expensive in the 1990s.
- 20 stocks is very few. Real funds spread these ideas over thousands.

Prices come from the example dataset in [skfolio](https://github.com/skfolio/skfolio), whose license is in `data/`. For learning, not investment advice. Built with Claude as a coding assistant.
