"""Intrabar interval: collapses without ambiguity, opens exactly on ambiguous bars."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from datetime import date

from btforensics.data.market import Bars, Market
from btforensics.engine.config import ExecutionConfig
from btforensics.engine.fixtures import STOPS_CONFIG, fixture_gbm, fixture_stops
from btforensics.engine.record import Backtest
from btforensics.engine.run import make_backtest
from btforensics.engine.strategy import ZMeanReversion
from btforensics.intrabar import interval


def _for(cfg: ExecutionConfig) -> Backtest:
    return make_backtest(ZMeanReversion(), cfg)


def test_no_stops_collapses_interval() -> None:
    res = interval(_for, ExecutionConfig(), fixture_gbm())
    assert res.ambiguous_bars == ()
    assert all(lo == hi for lo, hi in res.bounds.values())


def test_stops_interval_is_ordered_and_names_ambiguous_bars() -> None:
    res = interval(_for, STOPS_CONFIG, fixture_stops())
    for lo, hi in res.bounds.values():
        assert lo <= hi
    lo, hi = res.bounds["total_return"]
    assert (lo < hi) == bool(res.ambiguous_bars)


class _BuyFirst:
    """Buys AAA with full weight from bar 0; a hand-built bar 2 is ambiguous."""

    @property
    def name(self) -> str:
        return "buy-first"

    def prepare(self, adj_close: Mapping[str, tuple[float, ...]], cfg: ExecutionConfig) -> object:
        return None

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> Mapping[str, float]:
        return dict.fromkeys(symbols, 1.0)


def _market(open2: float, high2: float, low2: float, close2: float) -> Market:
    n = 25
    o = [100.0] * n
    h = [100.5] * n
    lo = [99.5] * n
    c = [100.0] * n
    o[2], h[2], lo[2], c[2] = open2, high2, low2, close2
    v = [1e9] * n
    dates = tuple(date(2024, 1, 1 + i) for i in range(n))
    bars = Bars(tuple(o), tuple(h), tuple(lo), tuple(c), tuple(v))
    return Market(dates=dates, symbols=("AAA",), bars=(bars,))


def _cfg() -> ExecutionConfig:
    return dataclasses.replace(ExecutionConfig(slippage_bps=0.0), stop_pct=0.03, target_pct=0.03)


def test_ambiguous_bar_target_first_is_better() -> None:
    m = _market(
        100.0, 104.0, 96.0, 100.0
    )  # entry at bar 1 open 100; stop 97, target 103 both inside
    res = interval(lambda cfg: make_backtest(_BuyFirst(), cfg), _cfg(), m)
    assert 2 in res.ambiguous_bars
    lo, hi = res.bounds["total_return"]
    assert lo < hi


def test_gap_through_stop_identical_under_both() -> None:
    m = _market(95.0, 95.5, 90.0, 92.0)  # opens below the stop at 97: fills at the open either way
    res = interval(lambda cfg: make_backtest(_BuyFirst(), cfg), _cfg(), m)
    assert res.ambiguous_bars == ()
    assert all(lo == hi for lo, hi in res.bounds.values())
