"""Investor accounting: who owns what, and what they owe in fees.

Money is counted in whole cents. Every investor has their own high-water mark, so someone who
joined during a slump pays on their own recovery, and nobody pays twice for the same gains.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Investor:
    name: str
    balance: int  # cents
    mark: int  # high-water mark, cents
    paid_in: int
    taken_out: int = 0
    management: int = 0
    performance: int = 0


@dataclass
class Books:
    management_rate: float = 0.02  # a year, charged monthly
    performance_rate: float = 0.20  # of gains above the high-water mark, charged each December
    investors: dict[str, Investor] = field(default_factory=dict)
    profit: int = 0

    def subscribe(self, name: str, cents: int) -> None:
        if cents <= 0:
            raise ValueError("A subscription has to be a positive amount")
        investor = self.investors.get(name)
        if investor is None:
            self.investors[name] = Investor(name, cents, cents, cents)
        else:
            investor.balance += cents
            investor.mark += cents
            investor.paid_in += cents

    def redeem(self, name: str, cents: int) -> None:
        """Pay an investor out. Fees due on the gains they are taking are settled first."""
        investor = self.investors[name]
        if not 0 < cents <= investor.balance:
            raise ValueError(f"{name} has {investor.balance / 100:,.2f} to withdraw")
        everything = cents == investor.balance
        self._performance(investor)
        cents = investor.balance if everything else min(cents, investor.balance)
        left = investor.balance - cents
        investor.mark = round(investor.mark * left / investor.balance) if investor.balance else 0
        investor.balance = left
        investor.taken_out += cents

    def earn(self, rate: float) -> None:
        """Share one day's profit or loss by balance, with no cent created or lost."""
        people = list(self.investors.values())
        total = sum(p.balance for p in people)
        profit = round(total * rate)
        self.profit += profit
        for person, share in zip(people, split(profit, [p.balance for p in people]), strict=True):
            person.balance += share

    def charge_management(self) -> None:
        for person in self.investors.values():
            fee = round(person.balance * self.management_rate / 12)
            person.balance -= fee
            person.management += fee

    def charge_performance(self) -> None:
        for person in self.investors.values():
            self._performance(person)

    def _performance(self, person: Investor) -> None:
        fee = round(max(0, person.balance - person.mark) * self.performance_rate)
        person.balance -= fee
        person.performance += fee
        person.mark = max(person.mark, person.balance)

    @property
    def total(self) -> int:
        return sum(p.balance for p in self.investors.values())

    def difference(self) -> int:
        """Zero if the books balance: money in, plus profit, minus fees and withdrawals, equals what is held."""
        people = self.investors.values()
        fees = sum(p.management + p.performance for p in people)
        return sum(p.paid_in - p.taken_out for p in people) + self.profit - fees - self.total


def split(amount: int, weights: list[int]) -> list[int]:
    """Divide whole cents in proportion to weights. Leftover cents go to the largest remainders."""
    total = sum(weights)
    if total == 0:
        return [0] * len(weights)
    sign, amount = (-1, -amount) if amount < 0 else (1, amount)
    shares = [amount * w // total for w in weights]
    order = sorted(range(len(weights)), key=lambda i: (-(amount * weights[i] % total), i))
    for i in order[: amount - sum(shares)]:
        shares[i] += 1
    return [sign * s for s in shares]


def net_of_fees(dates: pd.DatetimeIndex, returns: np.ndarray, start: int = 100_000_000_00) -> tuple[np.ndarray, Books]:
    """Follow one investor who puts in $100 million on day one and never leaves."""
    books = Books()
    books.subscribe("Founding investor", start)
    value = np.empty(len(returns))
    for t, rate in enumerate(returns):
        books.earn(float(rate))
        last = t + 1 == len(returns)
        if not last and dates[t + 1].month != dates[t].month:
            books.charge_management()
            if dates[t].month == 12:
                books.charge_performance()
        value[t] = books.total / start
    return value, books
