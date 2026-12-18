"""Load fetched NSE data into a Market, and refuse data that is not raw.

The fetch script (scripts/fetch_data.py) is the only place yfinance is imported. It
writes one CSV per symbol to data/raw/, an actions CSV, and data/manifest.json with a
SHA-256 per file. This module is stdlib only and does three things:

1. `reconstruct_raw`: yfinance with auto_adjust=False still returns OHLC already
   split-adjusted by Yahoo (its own price-adjustment documentation says so). Raw prices
   are recovered by multiplying each bar by the product of the split ratios that take
   effect after it, and volume by dividing by the same factor. Dividends from Yahoo are
   split-adjusted the same way and are scaled back alike.
2. `load`: verify every file's SHA-256 against the manifest, then build a Market on the
   dates every traded symbol shares. The index is not traded: it is kept as an auxiliary
   series so it cannot be bought, and its gaps never remove a trading day.
3. `check_raw`: a raw series must jump at every split (close before the ex-date over open
   on it close to the split ratio). A vendor-adjusted series does not jump. This is the
   loader check that catches catalogue row K1, which no black-box probe can see.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from btforensics.data.market import CLOSE_MIN, AuxSeries, Bars, CorporateAction, Market

SPLIT_JUMP_TOLERANCE = 0.5  # max |log(observed) - log(ratio)| as a fraction of |log(ratio)|


class DataError(ValueError):
    """The data on disk is not what the manifest says, or is not raw."""


@dataclass(frozen=True, slots=True)
class Row:
    """One daily bar as the vendor reports it."""

    day: date
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True, slots=True)
class Action:
    """One corporate action as the vendor reports it (dividends split-adjusted)."""

    symbol: str
    kind: str  # "split" or "dividend"
    day: date  # ex-date
    value: float  # split: new shares per old; dividend: Rs per share


def split_factor_after(day: date, splits: Sequence[Action]) -> float:
    """Product of the ratios of every split whose ex-date is after `day`."""
    factor = 1.0
    for s in splits:
        if s.kind != "split":
            continue
        if not (math.isfinite(s.value) and s.value > 0):
            raise DataError(f"split on {s.day} for {s.symbol} has ratio {s.value}")
        if s.day > day:
            factor *= s.value
    return factor


def reconstruct_raw(rows: Sequence[Row], splits: Sequence[Action]) -> tuple[Row, ...]:
    """Undo the vendor's split adjustment: prices times, volume divided by, the factor."""
    out = []
    for r in rows:
        f = split_factor_after(r.day, splits)
        out.append(Row(r.day, r.open * f, r.high * f, r.low * f, r.close * f, r.volume / f))
    return tuple(out)


def raw_dividend(dividend: Action, splits: Sequence[Action]) -> Action:
    """Scale a split-adjusted dividend back to Rs per share held on its ex-date."""
    f = split_factor_after(dividend.day, splits)
    return Action(dividend.symbol, "dividend", dividend.day, dividend.value * f)


def check_raw(market: Market) -> None:
    """Raise DataError unless every split shows its jump in the price series."""
    for a in market.actions:
        if a.kind != "split" or a.ex_index < 1:
            continue
        b = market.bars_of(a.symbol)
        observed = b.close[a.ex_index - 1] / b.open[a.ex_index]
        if not (
            math.isfinite(observed)
            and observed > 0.0
            and math.isfinite(a.value)
            and a.value > 0.0
            and abs(math.log(observed) - math.log(a.value))
            <= SPLIT_JUMP_TOLERANCE * abs(math.log(a.value))
        ):
            raise DataError(
                f"{a.symbol} split {a.value:g} at bar {a.ex_index} ({market.dates[a.ex_index]}):"
                f" close/open across it is {observed:.3f}, so the series looks"
                " vendor-adjusted, not raw"
            )


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> tuple[Row, ...]:
    """Read a CSV with header date,open,high,low,close,volume."""
    with path.open(newline="") as fh:
        return tuple(
            Row(
                date.fromisoformat(rec["date"]),
                float(rec["open"]),
                float(rec["high"]),
                float(rec["low"]),
                float(rec["close"]),
                float(rec["volume"]),
            )
            for rec in csv.DictReader(fh)
        )


def read_actions(path: Path) -> tuple[Action, ...]:
    """Read a CSV with header symbol,kind,date,value (values already raw)."""
    with path.open(newline="") as fh:
        return tuple(
            Action(rec["symbol"], rec["kind"], date.fromisoformat(rec["date"]), float(rec["value"]))
            for rec in csv.DictReader(fh)
        )


def load(manifest_path: Path) -> Market:
    """Verify hashes, align dates, build the Market, and run the raw-data check."""
    manifest = json.loads(manifest_path.read_text())
    root = manifest_path.parent
    files: Mapping[str, Mapping[str, object]] = manifest["files"]
    for name, meta in files.items():
        got = sha256(root / name)
        if got != meta["sha256"]:
            raise DataError(f"{name}: SHA-256 {got} does not match the manifest")
    traded: list[str] = list(manifest["symbols"])
    index: str | None = manifest.get("index")
    series = {
        s: read_rows(root / files_for(manifest, s)) for s in [*traded, *([index] if index else [])]
    }
    common = sorted(set.intersection(*(set(r.day for r in series[s]) for s in traded)))
    if len(common) < 2:
        raise DataError("fewer than 2 dates shared by every traded symbol")
    dates = tuple(common)
    pos = {d: i for i, d in enumerate(dates)}
    bars = []
    for s in traded:
        by_day = {r.day: r for r in series[s]}
        rs = [by_day[d] for d in dates]
        bars.append(
            Bars(
                tuple(r.open for r in rs),
                tuple(r.high for r in rs),
                tuple(r.low for r in rs),
                tuple(r.close for r in rs),
                tuple(r.volume for r in rs),
            )
        )
    actions = []
    for a in read_actions(root / manifest["actions"]):
        if a.symbol not in traded or a.day < dates[0] or a.day > dates[-1]:
            continue
        ex = _first_on_or_after(dates, a.day)
        if ex is None or ex < 1:
            continue
        if a.kind == "split":
            actions.append(CorporateAction(a.symbol, "split", ex, ex - 1, a.value))
        elif a.kind == "dividend":
            actions.append(CorporateAction(a.symbol, "dividend", ex, ex - 1, a.value))
        else:
            raise DataError(f"unknown action kind {a.kind!r} for {a.symbol}")
    aux: tuple[AuxSeries, ...] = ()
    if index:
        # The index is never traded, so its gaps (Yahoo's ^NSEI misses days the stocks
        # traded) must not drop a trading day: carry the last print forward with the time
        # it really printed, so no bar sees an index value before it existed.
        by_day = {r.day: r for r in series[index]}
        if dates[0] not in by_day:
            raise DataError(f"index {index} has no print on the first trading day {dates[0]}")
        values: list[float] = []
        stamps: list[tuple[int, int]] = []
        for d in dates:
            if d in by_day:
                values.append(by_day[d].close)
                stamps.append((pos[d], CLOSE_MIN))
            else:
                values.append(values[-1])
                stamps.append(stamps[-1])
        aux = (AuxSeries("index_close", tuple(values), tuple(stamps)),)
    market = Market(
        dates=dates, symbols=tuple(traded), bars=tuple(bars), actions=tuple(actions), aux=aux
    )
    market.validate()
    check_raw(market)
    return market


def files_for(manifest: Mapping[str, object], symbol: str) -> str:
    """The manifest's file name for a symbol."""
    by_symbol = manifest["by_symbol"]
    assert isinstance(by_symbol, dict)
    name = by_symbol[symbol]
    assert isinstance(name, str)
    return name


def _first_on_or_after(dates: Sequence[date], day: date) -> int | None:
    for i, d in enumerate(dates):
        if d >= day:
            return i
    return None
