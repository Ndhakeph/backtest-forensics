"""Seeded markets shared by the engine tests and the mutant catalogue.

Each fixture is built once per process and cached; markets are immutable, so sharing is
safe. The numbers are fixed, and chosen so the rows that need one have a live channel: a
split and a dividend for the action probes, a stepped rate for the auxiliary probe, and
one gap through a held position's stop.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cache

from btforensics.data import Bars, Market
from btforensics.data.synthetic import gbm, regime_switch, with_split_and_dividend, with_step_rate
from btforensics.engine.config import ExecutionConfig
from btforensics.engine.run import make_backtest
from btforensics.engine.strategy import ZMeanReversion

SYMBOLS = ("AAA", "BBB", "CCC", "DDD", "EEE")
N_BARS = 300
SPLIT_START = 120.0  # AAA's first close, so a 1:5 back adjustment lands below the Rs 50 filter
RATE_LEVELS = ((0, 0.065), (60, 0.070), (140, 0.060), (220, 0.055))
STOPS_CONFIG = ExecutionConfig(stop_pct=0.03, target_pct=0.06)
GAP_AFTER = 30
GAP_OPEN, GAP_LOW, GAP_CLOSE = 0.90, 0.85, 0.88  # fractions of the previous close


@cache
def fixture_gbm() -> Market:
    return gbm(N_BARS, SYMBOLS, seed=7)


@cache
def fixture_regime() -> Market:
    return regime_switch(N_BARS, SYMBOLS, seed=11)


@cache
def fixture_split() -> Market:
    """GBM with AAA rescaled to start at Rs 120, then a 1:5 split at 150 and Rs 2 at 220."""
    market = fixture_gbm()
    old = market.bars_of("AAA")
    k = SPLIT_START / old.close[0]
    scaled = Bars(
        open=tuple(x * k for x in old.open),
        high=tuple(x * k for x in old.high),
        low=tuple(x * k for x in old.low),
        close=tuple(x * k for x in old.close),
        volume=old.volume,
    )
    bars = tuple(
        scaled if s == "AAA" else b for s, b in zip(market.symbols, market.bars, strict=True)
    )
    return with_split_and_dividend(
        replace(market, bars=bars), "AAA", split_at=150, ratio=5.0, div_at=220, amount=2.0
    )


@cache
def fixture_rate() -> Market:
    return with_step_rate(fixture_gbm(), levels=RATE_LEVELS)


@cache
def stops_gap() -> tuple[int, str]:
    """The bar and symbol that ``fixture_stops`` rewrites into a gap through the stop.

    From one clean run with stops armed on ``fixture_gbm``: the first bar b > 30 and the
    first symbol held at the close of b - 1, still wanted by the decision at b - 1 (so the
    open rebalance at b keeps it), whose stop lies above 0.90 x close[b - 1].
    """
    market = fixture_gbm()
    rec = make_backtest(ZMeanReversion(), STOPS_CONFIG)(market)
    stop_pct = STOPS_CONFIG.stop_pct
    assert stop_pct is not None
    weights = {(d.bar, d.symbol): d.weight for d in rec.decisions}
    held: dict[str, int] = {}
    entry: dict[str, float] = {}
    fills = iter(rec.fills)
    pending = next(fills, None)
    for b in range(1, len(market)):
        while pending is not None and pending.bar <= b - 1:
            before = held.get(pending.symbol, 0)
            held[pending.symbol] = before + pending.side * pending.qty
            if before == 0:
                entry[pending.symbol] = pending.price
            pending = next(fills, None)
        if b <= GAP_AFTER:
            continue
        for s in market.symbols:
            prev_close = market.bars_of(s).close[b - 1]
            if (
                held.get(s, 0) > 0
                and weights[(b - 1, s)] > 0
                and GAP_OPEN * prev_close < entry[s] * (1 - stop_pct)
            ):
                return b, s
    raise ValueError("no held position to gap through on fixture_gbm")


@cache
def fixture_stops() -> Market:
    """``fixture_gbm`` with one engineered gap down through a held position's stop."""
    b, s = stops_gap()
    market = fixture_gbm()
    prev = market.bars_of(s).close[b - 1]
    return market.with_values(
        {
            ("bar", s, "open", b): GAP_OPEN * prev,
            ("bar", s, "high", b): GAP_OPEN * prev,
            ("bar", s, "low", b): GAP_LOW * prev,
            ("bar", s, "close", b): GAP_CLOSE * prev,
        }
    )
