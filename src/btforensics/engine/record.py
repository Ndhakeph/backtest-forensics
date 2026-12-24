"""What a backtest leaves behind: decisions, fills, a ledger and metrics, all immutable.

The certifier sees a backtest only through ``Backtest = Callable[[Market], RunRecord]``.
Every item is time-stamped: a decision and a fill carry the instant they execute at, and
a ledger row is the mark at the close of its bar. Records are frozen and hashable, so two
runs compare with ``==`` and bit-identity is a plain equality.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Literal

from btforensics.costs import FeeLine
from btforensics.data import Instant, Market

FillRule = Literal["open", "close", "stop", "target"]
METRIC_CONVENTIONS = {
    "sharpe:compounded": "annualised compounded return over annualised compounded volatility",
    "cagr:calendar": "years counted as calendar days from first to last bar over 365.25",
}
METRIC_KEYS = ("total_return", "cagr", "sharpe", "max_drawdown", "ann_factor")


@dataclass(frozen=True, slots=True)
class Decision:
    """A target weight for one symbol, decided at bar ``bar``, executing at ``exec_time``."""

    bar: int
    symbol: str
    weight: float
    exec_time: Instant


@dataclass(frozen=True, slots=True)
class Fill:
    """One execution. ``ref_price`` is the reference before slippage; ``price`` is paid.

    ``inputs`` names the bar fields the fill rule is allowed to read at ``exec_time``.
    """

    bar: int
    symbol: str
    side: Literal[1, -1]
    qty: int
    ref_price: float
    price: float
    fees: tuple[FeeLine, ...]
    fee_total: float
    rule: FillRule
    exec_time: Instant
    inputs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LedgerRow:
    """The book at the close of ``bar``: cash, non-zero positions sorted by symbol, equity."""

    bar: int
    cash: float
    positions: tuple[tuple[str, int], ...]
    equity: float


@dataclass(frozen=True, slots=True)
class Metrics(Mapping[str, float]):
    """Reported metrics: a frozen record that also reads as a mapping, so it stays hashable."""

    total_return: float
    cagr: float
    sharpe: float
    max_drawdown: float
    ann_factor: float

    def __getitem__(self, key: str) -> float:
        if key not in METRIC_KEYS:
            raise KeyError(key)
        value: float = getattr(self, key)
        return value

    def __iter__(self) -> Iterator[str]:
        return iter(METRIC_KEYS)

    def __len__(self) -> int:
        return len(METRIC_KEYS)


@dataclass(frozen=True, slots=True)
class RunRecord:
    """Everything one run produced, in execution order.

    ``dividends`` holds ``(bar, symbol, cash credited)`` and ``interest`` holds
    ``(bar, cash credited)`` by the cash yield; both list non-zero credits only. With them
    the cash identity is checkable from the record alone.

    ``conventions`` names the metric definitions the backtest uses where it differs from the
    default, from ``METRIC_CONVENTIONS``. A declared definition replaces the default one, so
    the reported number must match it.
    """

    decisions: tuple[Decision, ...]
    fills: tuple[Fill, ...]
    ledger: tuple[LedgerRow, ...]
    metrics: Metrics
    initial_cash: float
    leverage_allowed: bool
    slippage_bps: float
    dividends: tuple[tuple[int, str, float], ...]
    interest: tuple[tuple[int, float], ...]
    conventions: tuple[str, ...] = ()


Backtest = Callable[[Market], RunRecord]
