"""Covariance, exposures and the limits that every book has to fit inside."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .market import YEAR


def covariances(returns: np.ndarray, halflife: int = 60, shrink: float = 0.3) -> np.ndarray:
    """Daily covariance matrix for every date, using only returns up to that date.

    Recent days count more. Correlations are then pulled 30% of the way to zero, because
    the raw estimate finds relationships that are only noise and an optimizer will bet on them.
    """
    days, n = returns.shape
    decay = 0.5 ** (1 / halflife)
    out = np.empty((days, n, n))
    running = np.eye(n) * 0.02**2
    keep = (1 - shrink) + shrink * np.eye(n)
    for t in range(days):
        running = decay * running + (1 - decay) * np.outer(returns[t], returns[t])
        out[t] = running * keep
    return out


def volatility(weights: np.ndarray, covariance: np.ndarray) -> float:
    """Expected yearly volatility of a set of weights."""
    return float(np.sqrt(max(weights @ covariance @ weights, 0.0) * YEAR))


def betas(covariance: np.ndarray) -> np.ndarray:
    """Each stock's sensitivity to an equal-weight basket of all of them."""
    basket = np.full(len(covariance), 1 / len(covariance))
    return covariance @ basket / (basket @ covariance @ basket)


@dataclass(frozen=True)
class Limits:
    gross: float = 3.0  # longs plus shorts, as a multiple of capital
    net: float = 0.10  # longs minus shorts
    name: float = 0.35  # any one stock
    beta: float = 0.10  # sensitivity to the whole market
    volatility: float = 0.12  # expected, yearly


def fit(weights: np.ndarray, covariance: np.ndarray, limits: Limits) -> tuple[np.ndarray, list[str]]:
    """Bring a book inside its limits. Returns the new weights and the limits that had to act.

    Order matters. Single-name caps come first, then market exposure is hedged out, and
    everything is scaled down last, because scaling can never break a limit already met.
    """
    hit = []
    w = np.clip(weights, -limits.name, limits.name)
    if not np.array_equal(w, weights):
        hit.append("name")

    beta = betas(covariance)
    if abs(w @ beta) > limits.beta or abs(w.sum()) > limits.net:
        hit.append("market")
        # Smallest change that zeroes both the dollar and the beta imbalance.
        A = np.column_stack([np.ones_like(beta), beta])
        w = w - A @ np.linalg.lstsq(A, w, rcond=None)[0]

    scale = 1.0
    for label, size, cap in (
        ("name", np.abs(w).max(initial=0.0), limits.name),
        ("gross", np.abs(w).sum(), limits.gross),
        ("volatility", volatility(w, covariance), limits.volatility),
    ):
        if size > cap:
            scale = min(scale, cap / size)
            if label not in hit:
                hit.append(label)
    return w * scale, hit


def value_at_risk(weights: np.ndarray, history: np.ndarray, level: float = 0.99, rescale: bool = True) -> float:
    """One-day loss that today's book should stay within on 99 days out of 100.

    Replays past days with today's book. With `rescale`, calm days are stretched and wild days
    shrunk to match how jumpy the book is right now (Hull and White, 1998). Without it the
    estimate reacts to a crisis months late.
    """
    profit = history @ weights
    if rescale:
        decay = 0.97
        weight = decay ** -np.arange(len(profit), dtype=float)
        variance = np.cumsum(profit**2 * weight) / np.cumsum(weight)
        now = variance[-1]
        before = np.r_[variance[0], variance[:-1]]  # what was known going into each day
        profit = profit[20:] * np.sqrt(now / np.maximum(before[20:], 1e-16))
    return float(max(0.0, -np.quantile(profit, 1 - level)))


def var_backtest(
    weights: np.ndarray, returns: np.ndarray, start: int, window: int = 500, level: float = 0.99, rescale: bool = True
) -> dict:
    """Did losses beat the daily risk estimate about as often as they should have?

    Each day's estimate uses the book held overnight and only earlier returns. The p-value is
    Kupiec's test: a small one means the estimate is wrong more or less often than promised.
    """
    from math import erfc, log, sqrt

    breaches, days = 0, 0
    for t in range(max(start, window) + 1, len(returns)):
        limit = value_at_risk(weights[t - 1], returns[t - window : t], level, rescale)
        breaches += weights[t - 1] @ returns[t] < -limit
        days += 1
    p, rate = 1 - level, breaches / days

    def likelihood(q: float) -> float:
        hits = breaches * log(q) if breaches else 0.0
        return hits + ((days - breaches) * log(1 - q) if breaches < days else 0.0)

    ratio = max(0.0, 2 * (likelihood(rate) - likelihood(p)))
    return {"days": days, "breaches": int(breaches), "expected": days * p, "p_value": erfc(sqrt(ratio / 2))}
