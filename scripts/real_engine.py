"""Certify honest backtests run on Backtesting.py, an engine this project did not write.

    uv run --with backtesting==0.6.6 python scripts/real_engine.py [--out reports/real-engine.md]

The library is not a dependency of this project; ``--with`` installs it for one run. Two
honest strategies are run and their results adapted to a ``RunRecord``:

- a 5/20 moving-average cross with orders filled at the next open, in three order sizes on
  one market and in one size on six more;
- a buy at every fifth close with a stop 2% under it (``trade_on_close=True``), on eight
  markets.

Any FAIL on a correct release of the library is a false alarm. Older releases have real
bugs, so a FAIL there names what the certifier saw. What the adapter cannot show: the
library exposes neither cash nor a fee per fill, so both are derived from its equity and
the commission setting. L-equity and L2-fees therefore test the adapter, not the library.
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import backtesting
import backtesting.backtesting
import pandas as pd
from backtesting import Strategy

from btforensics.costs import FeeLine
from btforensics.data import CLOSE_MIN, OPEN_MIN, Market
from btforensics.data.synthetic import gbm
from btforensics.engine import Backtest, Decision, Fill, LedgerRow, Metrics, RunRecord
from btforensics.integrity import certify
from btforensics.integrity.probes import FILL_RULES

CASH = 1_000_000.0
BARS = 200
Commission = float | tuple[float, float]


@dataclass(frozen=True)
class Schedule:
    """The commission given to the library: a fixed amount per order plus a rate."""

    commission: Commission

    def charge(self, notional: float) -> float:
        c = self.commission
        fixed, rate = c if isinstance(c, tuple) else (0.0, c)
        return fixed + notional * rate

    def fees(self, day: object, side: str, notional: float) -> tuple[FeeLine, ...]:
        return (FeeLine("commission", Decimal(str(self.charge(notional)))),)


def _mean(x: Any, n: int) -> Any:
    return pd.Series(x).rolling(n).mean()


def cross(size: float) -> type:
    """Long while the 5-bar mean is above the 20-bar mean. ``size`` as the library reads it."""

    class Cross(Strategy):  # type: ignore[misc, unused-ignore]
        def init(self) -> None:
            self.log: list[tuple[int, float]] = []
            self.fast = self.I(_mean, self.data.Close, 5)
            self.slow = self.I(_mean, self.data.Close, 20)

        def next(self) -> None:
            t, up = len(self.data) - 1, self.fast[-1] > self.slow[-1]
            if up and not self.position:
                share = size if size < 1 else size * self.data.Close[-1] / self.equity
                self.log.append((t, share))
                self.buy(size=size)
            elif not up and self.position:
                self.log.append((t, 0.0))
                self.position.close()

    return Cross


class StoppedOut(Strategy):  # type: ignore[misc, unused-ignore]
    """Half of equity at every fifth close when flat, with a stop 2% under that close."""

    def init(self) -> None:
        self.log: list[tuple[int, float]] = []

    def next(self) -> None:
        close = self.data.Close[-1]
        if not self.position and len(self.data) % 5 == 0:
            self.log.append((len(self.data) - 1, 0.5))
            self.buy(size=0.5, sl=close * 0.98)


def adapt(strategy: type, commission: Commission = 0.0, *, on_close: bool = False) -> Backtest:
    """The library as a ``Backtest``. With ``on_close`` every exit is the entry's stop."""
    schedule = Schedule(commission)

    def fill(m: Market, bar: int, side: int, qty: int, price: float) -> Fill:
        b = m.bars[0]
        rule = "open" if not on_close else "close" if side == 1 else "stop"
        ref = {"open": b.open[bar], "close": b.close[bar], "stop": price}[rule]
        minute, reads = FILL_RULES[rule]
        fee = schedule.charge(qty * price)
        when, inputs = (bar, minute), tuple(sorted(reads))
        return Fill(bar, m.symbols[0], side, qty, ref, price, (), fee, rule, when, inputs)

    def backtest(m: Market) -> RunRecord:
        b = m.bars[0]
        frame = pd.DataFrame(
            {"Open": b.open, "High": b.high, "Low": b.low, "Close": b.close, "Volume": b.volume},
            index=pd.DatetimeIndex([datetime(d.year, d.month, d.day) for d in m.dates]),
        )
        stats = backtesting.Backtest(
            frame, strategy, cash=CASH, commission=commission, trade_on_close=on_close
        ).run()
        run = stats._strategy
        legs: list[tuple[int, int, int, float]] = []  # (bar, side, quantity, price)
        for t in stats._trades.itertuples():
            legs.append((int(t.EntryBar), 1, int(t.Size), float(t.EntryPrice)))
            legs.append((int(t.ExitBar), -1, int(t.Size), float(t.ExitPrice)))
        for t in run.trades:  # still open at the end, so not in _trades
            legs.append((int(t.entry_bar), 1, int(t.size), float(t.entry_price)))
        fills = tuple(fill(m, *leg) for leg in sorted(legs))  # an exit before a re-entry
        ledger, held = [], 0
        for i, equity in enumerate(map(float, stats._equity_curve["Equity"])):
            held += sum(f.side * f.qty for f in fills if f.bar == i)
            marked = held * b.close[i] if held else 0.0
            positions = ((m.symbols[0], held),) if held else ()
            ledger.append(LedgerRow(i, equity - marked, positions, equity))
        metrics = Metrics(
            total_return=float(stats["Return [%]"]) / 100,
            cagr=float(stats.get("CAGR [%]", math.nan)) / 100,
            sharpe=float(stats["Sharpe Ratio"]),
            max_drawdown=-float(stats["Max. Drawdown [%]"]) / 100,
            ann_factor=252.0,  # not reported; what the library uses for a weekday index
        )
        decisions = tuple(
            Decision(t, m.symbols[0], w, (t, CLOSE_MIN) if on_close else (t + 1, OPEN_MIN))
            for t, w in run.log
        )
        return RunRecord(
            decisions,
            fills,
            tuple(ledger),
            metrics,
            CASH,
            False,
            0.0,
            (),
            (),
            conventions=("sharpe:compounded", "cagr:calendar"),
        )

    return backtest


def cases() -> list[tuple[str, int, Backtest, Schedule | None]]:
    """(label, market seed, backtest, fee schedule) for every run."""
    units = int(300_000 / gbm(BARS, ("AAA",), seed=7).bars[0].close[0])
    out: list[tuple[str, int, Backtest, Schedule | None]] = []
    sizes: list[tuple[str, float, Commission]] = [
        ("fixed quantity, 0.1% commission", units, 0.001),
        ("95% of equity, 20 + 0.1% commission", 0.95, (20.0, 0.001)),
        ("95% of equity, 0.1% commission", 0.95, 0.001),
    ]
    for label, size, c in sizes:
        out.append((f"cross, {label}", 7, adapt(cross(size), c), Schedule(c)))
    for seed in range(6):
        out.append((f"cross, market {seed}", seed, adapt(cross(0.95), 0.001), Schedule(0.001)))
    for seed in range(8):
        out.append((f"stops, market {seed}", seed, adapt(StoppedOut, on_close=True), None))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Certify honest runs of Backtesting.py.")
    parser.add_argument("--r", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    backtesting.backtesting._tqdm = lambda x, *a, **k: x  # no progress bar per run
    rows, failed, details = [], 0, []
    for label, market_seed, backtest, schedule in cases():
        market = gbm(BARS, ("AAA",), seed=market_seed)
        try:
            cert = certify(backtest, market, r=args.r, seed=args.seed, costs=schedule)
        except TypeError as e:  # 0.4.0 takes no fixed commission
            rows.append(f"| {label} | not run | {e} |")
            continue
        failed += cert.verdict == "FAIL"
        rows.append(f"| {label} | {cert.verdict} | {', '.join(sorted(cert.failing())) or '-'} |")
        details += [
            f"- {label}: {p.probe}, {p.detail}." for p in cert.results if p.verdict == "FAIL"
        ]
    version = backtesting.__version__
    lines = [
        f"# Honest backtests on Backtesting.py {version}",
        "",
        f"Written by `scripts/real_engine.py --r {args.r} --seed {args.seed}`.",
        "",
        f"Failed: {failed} of {len(rows)}",
        "",
        "| Run | Verdict | Failing checks |",
        "|---|---|---|",
        *rows,
    ]
    if details:
        lines += ["", *details]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
