"""Command line: python -m podshop {run,speed}"""

import argparse
from pathlib import Path

import numpy as np

from .fund import choose_speed, run, stats
from .market import YEAR, load
from .report import summarize, write
from .risk import Limits


def main(argv=None):
    parser = argparse.ArgumentParser(prog="podshop", description=__doc__)
    parser.add_argument("command", choices=["run", "speed"], help="run the fund, or show how the trading speed was chosen")
    parser.add_argument("--html", type=Path, help="with run: write the report page here")
    args = parser.parse_args(argv)
    market = load()

    if args.command == "speed":
        print("Sharpe ratio by trading speed. The choice used only the first column.\n")
        print(f"{'speed':>6}{'1991-2005':>12}{'2006-2022':>12}")
        for speed, (early, late) in choose_speed(market).items():
            print(f"{speed:>6}{early:>12.2f}{late:>12.2f}")
        return

    result = run(market)
    s = result.start
    print(f"{market.dates[s].date()} to {market.dates[-1].date()}, {len(market.names)} stocks\n")
    print(f"{'':<12}{'a year':>9}{'vol':>8}{'Sharpe':>8}{'worst':>8}")
    for name, r in {"Fund": result.returns, **result.pod_returns, "Hedge": result.hedge}.items():
        x = stats(r[s:])
        print(f"{name:<12}{x['yearly']:>9.1%}{x['volatility']:>8.1%}{x['sharpe']:>8.2f}{x['drawdown']:>8.0%}")
    net, alone = (np.mean(a[s:]) * YEAR for a in (result.traded, result.traded_alone))
    print(f"\nNetting pods against each other cut trading from {alone:.0f}x to {net:.0f}x capital a year")
    summary = summarize(market, result, Limits())
    print(f"Investor books are off by {summary['check']} cents")
    if args.html:
        write(summary, args.html)
        print(f"Report saved to {args.html}")


if __name__ == "__main__":
    main()
