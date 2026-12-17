"""Deterministic synthetic fixtures: GBM, regime switching, a split, a step rate.

Every generator draws from its own ``random.Random(seed)``; nothing touches global random
state. Dates are Monday to Friday business days with no holiday calendar.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import replace
from datetime import date, timedelta
from itertools import pairwise

from btforensics.data.market import CLOSE_MIN, AuxSeries, Bars, CorporateAction, Market

TRADING_DAYS = 252
OVERNIGHT_VAR_SHARE = 0.2  # share of daily variance realised between close and next open
ANNOUNCE_LEAD = 5  # bars between a corporate action's announcement and its ex-date

# regime_switch: a calm and a stressed regime, as (annual drift, annual volatility), and
# the daily probability of leaving each one. Expected stays: 50 and 20 bars.
CALM, STRESSED = (0.12, 0.15), (-0.25, 0.40)
P_LEAVE_CALM, P_LEAVE_STRESSED = 0.02, 0.05


def gbm(
    n: int,
    symbols: Sequence[str],
    seed: int,
    start: date = date(2015, 1, 1),
    mu: float = 0.08,
    sigma: float = 0.25,
) -> Market:
    """Independent geometric Brownian motions, one per symbol, with valid daily OHLCV."""
    _check_shape(n, symbols)
    rng = random.Random(seed)
    params = [(mu, sigma)] * n
    return _build(n, symbols, rng, start, params)


def regime_switch(
    n: int, symbols: Sequence[str], seed: int, start: date = date(2015, 1, 1)
) -> Market:
    """GBM whose drift and volatility follow one market-wide two-state Markov chain."""
    _check_shape(n, symbols)
    rng = random.Random(seed)
    params: list[tuple[float, float]] = []
    state = CALM
    for _ in range(n):
        params.append(state)
        leave = P_LEAVE_CALM if state == CALM else P_LEAVE_STRESSED
        if rng.random() < leave:
            state = STRESSED if state == CALM else CALM
    return _build(n, symbols, rng, start, params)


def with_split_and_dividend(
    market: Market, symbol: str, split_at: int, ratio: float, div_at: int, amount: float
) -> Market:
    """Add a split and a dividend to ``symbol``, each announced 5 bars before its ex-date.

    Raw prices from ``split_at`` on are divided by ``ratio`` and raw volume is multiplied
    by it, as in unadjusted exchange data. Prices are not moved for the dividend. The
    announcement bar is clamped at 0.
    """
    old = market.bars_of(symbol)
    n = len(market)
    if not (0 <= split_at < n and 0 <= div_at < n):
        raise ValueError(f"split_at={split_at} and div_at={div_at} must lie in [0, {n})")
    if not (math.isfinite(ratio) and ratio > 0 and math.isfinite(amount) and amount > 0):
        raise ValueError(f"ratio={ratio} and amount={amount} must be finite and positive")

    def price(col: tuple[float, ...]) -> tuple[float, ...]:
        return col[:split_at] + tuple(x / ratio for x in col[split_at:])

    new = Bars(
        open=price(old.open),
        high=price(old.high),
        low=price(old.low),
        close=price(old.close),
        volume=old.volume[:split_at] + tuple(v * ratio for v in old.volume[split_at:]),
    )
    bars = tuple(
        new if s == symbol else b for s, b in zip(market.symbols, market.bars, strict=True)
    )
    actions = (
        CorporateAction(symbol, "split", split_at, max(split_at - ANNOUNCE_LEAD, 0), ratio),
        CorporateAction(symbol, "dividend", div_at, max(div_at - ANNOUNCE_LEAD, 0), amount),
    )
    return replace(market, bars=bars, actions=market.actions + actions)


def with_step_rate(
    market: Market,
    name: str = "rf",
    levels: Sequence[tuple[int, float]] = ((0, 0.065),),
    publish_lag_minutes: int = 60,
) -> Market:
    """Add a step series, such as a T-bill yield, set at auctions.

    ``levels`` holds ``(auction_bar, level)`` pairs, the first at bar 0, in strictly
    increasing bar order. Every bar from an auction bar ``a`` up to the next auction
    carries that level, and every one of those values has ``known_at`` equal to the
    publication instant ``(a, CLOSE_MIN + publish_lag_minutes)``: 16:30 by default, after
    the close of bar ``a``.

    The value stamped on bar ``a`` is therefore not usable on bar ``a``: the realistic
    availability of a rate first published after the close of bar ``a`` is the open of
    bar ``a + 1``. A backtest that applies it from bar ``a`` reads the future.
    """
    n = len(market)
    if any(a.name == name for a in market.aux):
        raise ValueError(f"aux series {name!r} already present")
    if not 0 < publish_lag_minutes < 24 * 60 - CLOSE_MIN:
        raise ValueError(f"publish_lag_minutes={publish_lag_minutes} must fall after the close")
    bars_at = [a for a, _ in levels]
    if not bars_at or bars_at[0] != 0:
        raise ValueError("levels must start at bar 0")
    if any(a >= b for a, b in pairwise(bars_at)) or bars_at[-1] >= n:
        raise ValueError(f"auction bars must increase strictly within [0, {n})")
    minute = CLOSE_MIN + publish_lag_minutes
    values: list[float] = []
    known_at: list[tuple[int, int]] = []
    ends = [*bars_at[1:], n]
    for (auction, level), end in zip(levels, ends, strict=True):
        values.extend([level] * (end - auction))
        known_at.extend([(auction, minute)] * (end - auction))
    series = AuxSeries(name, tuple(values), tuple(known_at))
    return replace(market, aux=(*market.aux, series))


def _check_shape(n: int, symbols: Sequence[str]) -> None:
    if n < 1:
        raise ValueError(f"n={n} must be at least 1")
    if not symbols:
        raise ValueError("at least one symbol is required")


def _business_days(start: date, n: int) -> tuple[date, ...]:
    days: list[date] = []
    day = start
    while len(days) < n:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return tuple(days)


def _build(
    n: int,
    symbols: Sequence[str],
    rng: random.Random,
    start: date,
    params: Sequence[tuple[float, float]],
) -> Market:
    """Walk each symbol in order with per-bar ``(mu, sigma)``.

    The daily log return splits into an overnight gap (close to open) and an intraday move
    (open to close). High and low extend beyond the body by half-normal excursions, so
    low < min(open, close) <= max(open, close) < high and every price is positive.
    """
    dt = 1 / TRADING_DAYS
    bars: list[Bars] = []
    for _ in symbols:
        prev = rng.uniform(100.0, 1000.0)
        o_, h_, l_, c_, v_ = [], [], [], [], []
        for mu, sigma in params:
            s = sigma * math.sqrt(dt)
            drift = (mu - 0.5 * sigma * sigma) * dt
            op = prev * math.exp(rng.gauss(0.0, s * math.sqrt(OVERNIGHT_VAR_SHARE)))
            cl = op * math.exp(rng.gauss(drift, s * math.sqrt(1 - OVERNIGHT_VAR_SHARE)))
            hi = max(op, cl) * math.exp(abs(rng.gauss(0.0, 0.5 * s)))
            lo = min(op, cl) * math.exp(-abs(rng.gauss(0.0, 0.5 * s)))
            vol = float(round(rng.lognormvariate(math.log(1e6), 0.5)))
            o_.append(op)
            h_.append(hi)
            l_.append(lo)
            c_.append(cl)
            v_.append(vol)
            prev = cl
        bars.append(Bars(tuple(o_), tuple(h_), tuple(l_), tuple(c_), tuple(v_)))
    return Market(_business_days(start, n), tuple(symbols), tuple(bars))
