"""Run the fund day by day: size the pods, net their orders, trade, pay costs, keep score."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .market import YEAR, Market
from .pods import build
from .risk import Limits, covariances, fit


@dataclass(frozen=True)
class Costs:
    trade: float = 0.0005  # 5 basis points of everything traded
    borrow: float = 0.005  # half a percent a year on shorts
    speed: float = 0.25  # share of the gap to the ideal book closed each day (see choose_speed)


@dataclass(frozen=True)
class Stops:
    """What happens to a pod that loses money, measured from its best level."""

    cut: float = 0.05  # half the capital goes
    fire: float = 0.10  # all of it goes
    bench: int = 126  # days out before a fresh start


@dataclass
class Pod:
    name: str
    level: float = 1.0
    peak: float = 1.0
    benched_until: int = -1
    fired: int = 0

    def capital(self, day: int, stops: Stops) -> float:
        """Share of its normal size this pod may run today."""
        if day < self.benched_until:
            return 0.0
        if self.level <= self.peak * (1 - stops.fire):
            self.fired += 1
            self.benched_until = day + stops.bench
            self.level = self.peak = 1.0
            return 0.0
        return 0.5 if self.level <= self.peak * (1 - stops.cut) else 1.0


@dataclass
class Result:
    start: int
    returns: np.ndarray  # after trading costs, before fees
    weights: np.ndarray  # the fund's book at each close
    pod_returns: dict[str, np.ndarray]  # each pod's share of the fund's return
    hedge: np.ndarray  # what the central hedge and borrowing added or cost, so the parts add up
    pod_capital: dict[str, np.ndarray]
    traded: np.ndarray  # after netting, as a share of capital
    traded_alone: np.ndarray  # what the pods would have traded separately
    limits_hit: dict[str, int]
    pods: list[Pod] = field(default_factory=list)


def run(market: Market, limits: Limits | None = None, costs: Costs | None = None, stops: Stops | None = None) -> Result:
    limits, costs, stops = limits or Limits(), costs or Costs(), stops or Stops()
    covariance = covariances(market.returns)
    books = build(market, covariance)
    pods = [Pod(name) for name in books]
    days, n = market.returns.shape

    held = np.zeros(n)  # the fund's book, drifting with prices between trades
    slices = {p.name: np.zeros(n) for p in pods}  # how that book splits between pods
    out = Result(
        start=YEAR + 1,
        returns=np.zeros(days),
        weights=np.zeros((days, n)),
        hedge=np.zeros(days),
        pod_returns={p.name: np.zeros(days) for p in pods},
        pod_capital={p.name: np.zeros(days) for p in pods},
        traded=np.zeros(days),
        traded_alone=np.zeros(days),
        limits_hit={},
        pods=pods,
    )

    for t in range(out.start, days):
        # 1. Yesterday's book earns today's returns.
        move = market.returns[t]
        financing = costs.borrow / YEAR
        gain = held @ move - financing * -held[held < 0].sum()
        for p in pods:
            s = slices[p.name]
            out.pod_returns[p.name][t] = s @ move
            slices[p.name] = s * (1 + move) / (1 + gain)
        drifted = held * (1 + move) / (1 + gain)

        # 2. Size each pod, using what was known at yesterday's close.
        wanted = {}
        for p in pods:
            share = p.capital(t, stops)
            out.pod_capital[p.name][t] = share
            wanted[p.name] = books[p.name][t - 1] * share / np.sqrt(len(pods))
        # Move part of the way each day. Chasing every small change costs more than it earns.
        steps = {k: costs.speed * (wanted[k] - slices[k]) for k in wanted}
        total = sum(slices[k] + steps[k] for k in wanted)

        # 3. Fit the combined book inside the limits, then trade only the net difference.
        target, hit = fit(total, covariance[t - 1], limits)
        for h in hit:
            out.limits_hit[h] = out.limits_hit.get(h, 0) + 1
        out.traded[t] = np.abs(target - drifted).sum()
        asked = {k: np.abs(step).sum() for k, step in steps.items()}
        out.traded_alone[t] = sum(asked.values())
        cost = out.traded[t] * costs.trade
        out.returns[t] = gain - cost

        # 4. Pods split the trading bill by how much each wanted to trade.
        for p in pods:
            part = asked[p.name] / out.traded_alone[t] if out.traded_alone[t] else 0.0
            out.pod_returns[p.name][t] -= part * cost
            if out.pod_capital[p.name][t]:
                p.level *= 1 + out.pod_returns[p.name][t] * np.sqrt(len(pods))
                p.peak = max(p.peak, p.level)
            slices[p.name] = slices[p.name] + steps[p.name]
        out.hedge[t] = out.returns[t] - sum(out.pod_returns[p.name][t] for p in pods)
        held = target
        out.weights[t] = held
    return out


def stats(returns: np.ndarray) -> dict[str, float]:
    growth = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(np.r_[1.0, growth])[1:]
    vol = returns.std() * np.sqrt(YEAR)
    return {
        "yearly": growth[-1] ** (YEAR / len(returns)) - 1,
        "volatility": vol,
        "sharpe": returns.mean() * YEAR / vol if vol else 0.0,
        "drawdown": float(np.max(1 - growth / peak)),
    }


def choose_speed(market: Market, split: str = "2006-01-01", speeds=(1.0, 0.5, 0.25, 0.1, 0.05)) -> dict[float, tuple[float, float]]:
    """Sharpe ratio for each trading speed, before and after `split`.

    The speed in Costs was picked from the first column only. The second column shows how
    that choice held up on years it had never seen.
    """
    cut = int(np.searchsorted(market.dates, np.datetime64(split)))
    table = {}
    for speed in speeds:
        r = run(market, costs=Costs(speed=speed))
        table[speed] = (stats(r.returns[r.start : cut])["sharpe"], stats(r.returns[cut:])["sharpe"])
    return table
