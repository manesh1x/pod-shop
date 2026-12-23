"""Real daily prices for 20 large US stocks, 1990 to 2022."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
YEAR = 252

SECTORS = {
    "AAPL": "Tech", "AMD": "Tech", "MSFT": "Tech",
    "BAC": "Finance", "JPM": "Finance",
    "CVX": "Energy", "RRC": "Energy", "XOM": "Energy",
    "BBY": "Retail", "HD": "Retail", "WMT": "Retail",
    "JNJ": "Health", "LLY": "Health", "MRK": "Health", "PFE": "Health", "UNH": "Health",
    "KO": "Staples", "PEP": "Staples", "PG": "Staples",
    "GE": "Industrial",
}  # fmt: skip


@dataclass(frozen=True)
class Market:
    dates: pd.DatetimeIndex
    names: list[str]
    prices: np.ndarray  # days x stocks
    returns: np.ndarray  # returns[t] is the move from close t-1 to close t
    index: np.ndarray  # S&P 500 level

    @property
    def sectors(self) -> np.ndarray:
        return np.array([SECTORS[n] for n in self.names])

    def until(self, day: int) -> Market:
        """The market as it looked at the close of `day`. Used to prove nothing peeks ahead."""
        end = day + 1
        return Market(self.dates[:end], self.names, self.prices[:end], self.returns[:end], self.index[:end])


def load(folder: Path = DATA) -> Market:
    prices = pd.read_csv(folder / "prices.csv.gz", index_col=0, parse_dates=True)
    index = pd.read_csv(folder / "index.csv.gz", index_col=0, parse_dates=True).iloc[:, 0]
    index = index.reindex(prices.index).ffill()
    returns = prices.pct_change().fillna(0.0)
    return Market(prices.index, list(prices.columns), prices.to_numpy(), returns.to_numpy(), index.to_numpy())
