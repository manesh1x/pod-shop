"""Build the one-page fund report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .books import net_of_fees
from .fund import Result, stats
from .market import YEAR, Market
from .risk import Limits, betas, covariances, var_backtest, volatility

CRASHES = [
    ("Dot-com bust, 2000 to 2002", "2000-03-24", "2002-10-09"),
    ("Financial crisis, 2007 to 2009", "2007-10-09", "2009-03-09"),
    ("Covid, February to March 2020", "2020-02-19", "2020-03-23"),
    ("Rate rises, 2022", "2022-01-03", "2022-12-28"),
]


def monthly(dates, returns) -> list[dict]:
    table: dict[int, list] = {}
    for year in sorted(set(dates.year)):
        cells = []
        for month in range(1, 13):
            chosen = returns[(dates.year == year) & (dates.month == month)]
            cells.append(float(np.prod(1 + chosen) - 1) if len(chosen) else None)
        table[year] = cells
    return [{"year": str(y), "cells": c, "total": float(np.prod([1 + v for v in c if v is not None]) - 1)} for y, c in table.items()]


def summarize(market: Market, result: Result, limits: Limits) -> dict:
    s = result.start
    dates, returns = market.dates[s:], result.returns[s:]
    net, books = net_of_fees(dates, returns)
    index = np.r_[0.0, market.index[1:] / market.index[:-1] - 1]
    gross = np.cumprod(1 + returns)
    weekly = np.r_[np.arange(0, len(returns) - 1, 5), len(returns) - 1]
    total = stats(returns)
    kept = net[-1] - 1

    covariance = covariances(market.returns)[-1]
    book = result.weights[-1]
    risk = book * (covariance @ book) / max(book @ covariance @ book, 1e-18)
    order = np.argsort(-np.abs(book))
    curves = {**result.pod_returns, "Hedge": result.hedge}
    fired = {p.name: p.fired for p in result.pods}

    tests = [
        (label, var_backtest(result.weights, market.returns, s, rescale=r)) for label, r in (("Plain replay", False), ("Rescaled", True))
    ]
    crashes = []
    for name, first, last in CRASHES:
        i, j = np.searchsorted(market.dates, [np.datetime64(first), np.datetime64(last)])
        moves = result.returns[i + 1 : j + 1]
        crashes.append({"name": name, "index": float(market.index[j] / market.index[i] - 1), "fund": float(np.prod(1 + moves) - 1)})

    def usage(name, now, cap, fmt):
        return {"name": name, "now": fmt.format(now), "cap": fmt.format(cap), "used": float(now / cap)}

    return {
        "dates": [str(d.date()) for d in dates[weekly]],
        "gross": np.round(gross[weekly], 4).tolist(),
        "net": np.round(net[weekly], 4).tolist(),
        "under": np.round((gross / np.maximum.accumulate(gross) - 1)[weekly], 4).tolist(),
        "lede": (
            f"A small hedge fund, run on real prices for 20 stocks from {dates[0].year} to {dates[-1].year}. "
            f"It earned {total['yearly']:.1%} a year with almost no exposure to the market. "
            f"After standard hedge fund fees, an investor would have {'gained' if kept > 0 else 'lost'} {abs(kept):.0%} in total."
        ),
        "stats": [
            (f"{total['yearly']:.1%}", "a year, before fees"),
            (f"{total['volatility']:.1%}", "yearly volatility"),
            (f"{total['sharpe']:.2f}", "Sharpe ratio"),
            (f"{total['drawdown']:.0%}", "worst drop"),
            (f"{np.corrcoef(index[s:], returns)[0, 1]:.2f}".replace("-0.00", "0.00"), "correlation with S&P 500"),
        ],
        "pods": [
            {
                "name": name,
                "line": f"Shut {fired[name]} times" if name in fired else "Central desk",
                "curve": np.round(np.cumsum(r[s:])[weekly], 4).tolist(),
            }
            for name, r in curves.items()
        ],
        "asof": f"Largest positions at the close on {dates[-1]:%B %-d, %Y}, as a share of capital.",
        "book": [
            {"name": market.names[i], "sector": str(market.sectors[i]), "weight": float(book[i]), "risk": float(risk[i])}
            for i in order[:10]
        ],
        "limits": [
            usage("Longs plus shorts", np.abs(book).sum(), limits.gross, "{:.2f}x"),
            usage("Largest stock", np.abs(book).max(), limits.name, "{:.0%}"),
            usage("Market exposure", abs(book @ betas(covariance)), limits.beta, "{:.1%}"),
            usage("Expected volatility", volatility(book, covariance), limits.volatility, "{:.1%}"),
        ],
        "vartext": (
            "Each day the fund estimates a loss it should exceed only 1 day in 100. "
            "The first version replayed past days as they were, and got surprised too often. "
            "Rescaling them to current conditions fixed it."
        ),
        "var": [[label, str(t["breaches"]), f"{t['expected']:.0f}", f"{t['p_value']:.3f}"] for label, t in tests],
        "crashes": crashes,
        "months": monthly(dates, returns),
        "check": books.difference(),
        "turnover": float(result.traded[s:].mean() * YEAR),
    }


def write(summary: dict, path: Path) -> None:
    template = (Path(__file__).parent / "report.html").read_text(encoding="utf-8")
    data = json.dumps(summary, separators=(",", ":")).replace("<", "\\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("/*DATA*/null", data), encoding="utf-8")
