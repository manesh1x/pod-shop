"""Four independent strategies. Each turns past prices into a dollar-neutral book.

Every pod returns weights for all days at once (days x stocks). Row t uses closes up to
and including day t, and the fund trades on it one day later.
"""

from __future__ import annotations

import numpy as np

from .market import YEAR, Market
from .risk import volatility

PAIRS = [("KO", "PEP"), ("CVX", "XOM"), ("MRK", "PFE"), ("JPM", "BAC"), ("HD", "BBY")]


def neutral_ranks(score: np.ndarray) -> np.ndarray:
    """Turn scores into weights: best names long, worst short, adding up to zero.

    Ranks are used in place of raw scores so one wild number cannot take over the book.
    Days with missing scores get no position.
    """
    rank = score.argsort(axis=1).argsort(axis=1).astype(float)
    weights = rank - rank.mean(axis=1, keepdims=True)
    weights /= np.abs(weights).sum(axis=1, keepdims=True)
    weights[~np.isfinite(score).all(axis=1)] = 0.0
    return weights


def lagged(prices: np.ndarray, days: int) -> np.ndarray:
    out = np.full_like(prices, np.nan)
    out[days:] = prices[:-days]
    return out


def momentum(market: Market) -> np.ndarray:
    """Winners of the past year keep winning. The latest month is skipped, since it tends to reverse."""
    return neutral_ranks(lagged(market.prices, 21) / lagged(market.prices, YEAR) - 1)


def reversal(market: Market) -> np.ndarray:
    """A stock that moved much more than its own sector this week tends to give some back."""
    week = market.prices / lagged(market.prices, 5) - 1
    residual = week.copy()
    for sector in set(market.sectors):
        members = market.sectors == sector
        base = week[:, members] if members.sum() > 1 else week
        residual[:, members] = week[:, members] - base.mean(axis=1, keepdims=True)
    return neutral_ranks(-residual)


def low_beta(market: Market, covariance: np.ndarray) -> np.ndarray:
    """Calm stocks have paid more per unit of risk than exciting ones."""
    n = len(market.names)
    beta = covariance.mean(axis=2) * n  # covariance with the sum of all stocks, up to a constant
    beta = beta / beta.mean(axis=1, keepdims=True)
    weights = neutral_ranks(-beta)
    weights[:YEAR] = 0.0  # let the estimate settle
    return weights


def pairs(market: Market, window: int = 60, enter: float = 2.0, leave: float = 0.5) -> np.ndarray:
    """Similar companies drift apart and come back. Bet on the gap closing.

    A trade opens when the gap is two standard deviations wide, closes when it is mostly
    gone, and gives up after three months or at four deviations.
    """
    weights = np.zeros_like(market.prices)
    logs = np.log(market.prices)
    for a, b in PAIRS:
        i, j = market.names.index(a), market.names.index(b)
        gap = logs[:, i] - logs[:, j]
        side, age = 0, 0
        for t in range(window, len(gap)):
            recent = gap[t - window + 1 : t + 1]
            z = (gap[t] - recent.mean()) / max(recent.std(), 1e-9)
            if side and (side * z > -leave or abs(z) > 4 or age > 63):
                side = 0
            elif not side and enter < abs(z) < 4:
                side, age = -int(np.sign(z)), 0
            age += 1
            weights[t, i] += side
            weights[t, j] -= side
    return weights / (2 * len(PAIRS))


def to_target(weights: np.ndarray, covariance: np.ndarray, target: float = 0.10) -> np.ndarray:
    """Scale each day's book to the same expected risk, so pods can be compared fairly."""
    out = np.zeros_like(weights)
    for t, w in enumerate(weights):
        vol = volatility(w, covariance[t])
        if vol > 0:
            out[t] = w * min(target / vol, 4 / np.abs(w).sum())
    return out


def build(market: Market, covariance: np.ndarray) -> dict[str, np.ndarray]:
    books = {
        "Momentum": momentum(market),
        "Reversal": reversal(market),
        "Low beta": low_beta(market, covariance),
        "Pairs": pairs(market),
    }
    return {name: to_target(w, covariance) for name, w in books.items()}
