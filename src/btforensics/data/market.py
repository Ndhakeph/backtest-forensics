"""An immutable market snapshot in which every datum carries a print time.

Time is an ``Instant``: ``(bar_index, minute_of_day)`` in IST, compared as a tuple. A bar's
open prints at 09:15; its high, low, close and volume print at 15:30. Auxiliary series
carry their own knowledge times, and a corporate action prints at the close of the bar on
which it is announced. The certifier perturbs data by print time, so this module is the
single source of truth for "when could anyone have known this number".
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from typing import Literal

Instant = tuple[int, int]
OPEN_MIN, CLOSE_MIN = 555, 930
PRINT_MIN: dict[str, int] = {
    "open": OPEN_MIN,
    "high": CLOSE_MIN,
    "low": CLOSE_MIN,
    "close": CLOSE_MIN,
    "volume": CLOSE_MIN,
}
FIELDS = ("open", "high", "low", "close", "volume")
ACTION_FIELDS = ("value", "announce_index")

Cell = tuple[str, str, str, int]
"""``(kind, key, field, index)``. Kinds and their keys:

- ``("bar", symbol, one of FIELDS, bar_index)``;
- ``("aux", series_name, "value", bar_index)``;
- ``("action", str(index into Market.actions), "value" | "announce_index", 0)``.
"""


@dataclass(frozen=True, slots=True)
class Bars:
    """Daily bars for one symbol, raw (unadjusted) prices."""

    open: tuple[float, ...]
    high: tuple[float, ...]
    low: tuple[float, ...]
    close: tuple[float, ...]
    volume: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class CorporateAction:
    """A split or dividend, known from the close of ``announce_index``."""

    symbol: str
    kind: Literal["split", "dividend"]
    ex_index: int  # first bar trading ex
    announce_index: int  # bar whose close is the first moment it is known
    value: float  # split: new shares per old share (2.0 for 1:2); dividend: Rs per share


@dataclass(frozen=True, slots=True)
class AuxSeries:
    """A per-bar auxiliary series, such as a risk-free rate, with knowledge times."""

    name: str
    values: tuple[float, ...]
    known_at: tuple[Instant, ...]  # when values[i] becomes known


@dataclass(frozen=True, slots=True)
class Market:
    """Aligned bars for several symbols, plus corporate actions and auxiliary series.

    Construction checks only shape (lengths, unique names, known symbols), never price
    validity, so the certifier can build corrupted markets. Call ``validate`` for that.
    """

    dates: tuple[date, ...]
    symbols: tuple[str, ...]
    bars: tuple[Bars, ...]
    actions: tuple[CorporateAction, ...] = ()
    aux: tuple[AuxSeries, ...] = ()

    def __post_init__(self) -> None:
        n = len(self.dates)
        if len(self.bars) != len(self.symbols):
            raise ValueError(f"{len(self.symbols)} symbols but {len(self.bars)} bar sets")
        if len(set(self.symbols)) != len(self.symbols):
            raise ValueError(f"duplicate symbols in {self.symbols}")
        for sym, bars in zip(self.symbols, self.bars, strict=True):
            for field in FIELDS:
                if len(getattr(bars, field)) != n:
                    raise ValueError(f"{sym}.{field} has length != {n} dates")
        names = [a.name for a in self.aux]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate aux series in {names}")
        for series in self.aux:
            if len(series.values) != n or len(series.known_at) != n:
                raise ValueError(f"aux {series.name!r} has length != {n} dates")
        for action in self.actions:
            if action.symbol not in self.symbols:
                raise ValueError(f"action on unknown symbol {action.symbol!r}")

    def __len__(self) -> int:
        return len(self.dates)

    def bars_of(self, symbol: str) -> Bars:
        try:
            return self.bars[self.symbols.index(symbol)]
        except ValueError:
            raise KeyError(symbol) from None

    def truncate(self, n: int) -> Market:
        """Bars ``[0, n)``, actions announced before ``n``, aux values ``[0, n)``."""
        if not 0 <= n <= len(self):
            raise ValueError(f"truncate({n}) outside [0, {len(self)}]")
        bars = tuple(Bars(*(getattr(b, field)[:n] for field in FIELDS)) for b in self.bars)
        aux = tuple(AuxSeries(a.name, a.values[:n], a.known_at[:n]) for a in self.aux)
        actions = tuple(a for a in self.actions if a.announce_index < n)
        return Market(self.dates[:n], self.symbols, bars, actions, aux)

    def print_time(self, cell: Cell) -> Instant:
        kind, pos, field, i = self._locate(cell)
        if kind == "bar":
            return (i, PRINT_MIN[field])
        if kind == "aux":
            return self.aux[pos].known_at[i]
        return (self.actions[pos].announce_index, CLOSE_MIN)

    def with_values(self, changes: Mapping[Cell, float]) -> Market:
        """A new market with the given cells replaced; any value, NaN included, is accepted.

        Setting an action's ``announce_index`` moves its announcement (the value must be a
        non-negative integer); it may move past the ex-date.
        """
        if not changes:
            return self
        bar_cols: dict[tuple[int, str], list[float]] = {}
        aux_vals: dict[int, list[float]] = {}
        actions = list(self.actions)
        for cell, value in changes.items():
            kind, pos, field, i = self._locate(cell)
            if kind == "bar":
                key = (pos, field)
                if key not in bar_cols:
                    bar_cols[key] = list(getattr(self.bars[pos], field))
                bar_cols[key][i] = value
            elif kind == "aux":
                if pos not in aux_vals:
                    aux_vals[pos] = list(self.aux[pos].values)
                aux_vals[pos][i] = value
            elif field == "value":
                actions[pos] = replace(actions[pos], value=value)
            else:
                if not (math.isfinite(value) and float(value).is_integer() and value >= 0):
                    raise ValueError(f"announce_index must be a non-negative integer: {value}")
                actions[pos] = replace(actions[pos], announce_index=int(value))
        bars = tuple(
            replace(b, **{f: tuple(col) for (p, f), col in bar_cols.items() if p == s})
            for s, b in enumerate(self.bars)
        )
        aux = tuple(
            replace(a, values=tuple(aux_vals[k])) if k in aux_vals else a
            for k, a in enumerate(self.aux)
        )
        return Market(self.dates, self.symbols, bars, tuple(actions), aux)

    def validate(self) -> None:
        """Raise ValueError unless every bar is a valid raw OHLCV bar.

        Prices must be finite and positive with low <= min(open, close) and
        high >= max(open, close). Volume must be finite and non-negative; zero is valid.
        """
        for sym, b in zip(self.symbols, self.bars, strict=True):
            for i, (o, h, lo, c, v) in enumerate(
                zip(b.open, b.high, b.low, b.close, b.volume, strict=True)
            ):
                where = f"{sym} bar {i}"
                if not all(math.isfinite(p) and p > 0 for p in (o, h, lo, c)):
                    raise ValueError(f"{where}: non-finite or non-positive price")
                if lo > min(o, c):
                    raise ValueError(f"{where}: low {lo} above min(open, close)")
                if h < max(o, c):
                    raise ValueError(f"{where}: high {h} below max(open, close)")
                if not (math.isfinite(v) and v >= 0):
                    raise ValueError(f"{where}: volume {v} is negative or non-finite")

    def _locate(self, cell: Cell) -> tuple[str, int, str, int]:
        """Resolve a cell to ``(kind, position, field, index)`` or raise ValueError."""
        kind, key, field, i = cell
        if kind == "bar":
            if key not in self.symbols or field not in FIELDS or not 0 <= i < len(self):
                raise ValueError(f"unknown bar cell {cell}")
            return kind, self.symbols.index(key), field, i
        if kind == "aux":
            names = [a.name for a in self.aux]
            if key not in names or field != "value" or not 0 <= i < len(self):
                raise ValueError(f"unknown aux cell {cell}")
            return kind, names.index(key), field, i
        if kind == "action":
            if (
                not key.isdigit()
                or int(key) >= len(self.actions)
                or field not in ACTION_FIELDS
                or i != 0
            ):
                raise ValueError(f"unknown action cell {cell}")
            return kind, int(key), field, i
        raise ValueError(f"unknown cell kind in {cell}")
