"""Three case-study strategy families implementing the Strategy protocol.

Like ``ZMeanReversion``, each strategy precomputes per-symbol feature series over the full
adjusted close series in ``prepare(adj_close, cfg)`` and selects weights per bar in
``decide(state, t, symbols)``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from btforensics.engine.config import ExecutionConfig
from btforensics.engine.strategy import Series

MOM_SKIP = 21
MOM_LOOKBACK = 252

__all__ = [
    "MACrossover",
    "MAState",
    "Momentum12_1",
    "MomentumState",
    "RSIReversion",
    "RSIState",
]


def _shift_series(values: Series, signal_shift: int) -> Series:
    if signal_shift == 0:
        return values
    n = len(values)
    s = -signal_shift
    return tuple(values[t + s] if 0 <= t + s < n else math.nan for t in range(n))


def _shift_flags(values: tuple[bool, ...], signal_shift: int) -> tuple[bool, ...]:
    if signal_shift == 0:
        return values
    n = len(values)
    s = -signal_shift
    return tuple(values[t + s] if 0 <= t + s < n else False for t in range(n))


def _sma(series: Series, width: int, window: str) -> Series:
    if window == "trailing":
        left, right = width - 1, 0
    else:
        left = right = width // 2
    n = len(series)
    out: list[float] = []
    for t in range(n):
        if t - left < 0 or t + right >= n:
            out.append(math.nan)
            continue
        sl = series[t - left : t + right + 1]
        if all(math.isfinite(x) for x in sl):
            avg = sum(sl) / len(sl)
            out.append(avg if math.isfinite(avg) else math.nan)
        else:
            out.append(math.nan)
    return tuple(out)


def _momentum_scores(a: Series) -> Series:
    n = len(a)
    out: list[float] = []
    for t in range(n):
        if t < MOM_LOOKBACK:
            out.append(math.nan)
            continue
        hi, lo = a[t - MOM_SKIP], a[t - MOM_LOOKBACK]
        if not (math.isfinite(hi) and math.isfinite(lo)) or lo == 0.0:
            out.append(math.nan)
            continue
        r = hi / lo - 1.0
        out.append(r if math.isfinite(r) else math.nan)
    return tuple(out)


def _rsi_value(avg_gain: float, avg_loss: float) -> float:
    if not (math.isfinite(avg_gain) and math.isfinite(avg_loss)):
        return math.nan
    if avg_loss == 0.0:
        return 50.0 if avg_gain == 0.0 else 100.0
    return 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)


def _wilder_rsi(prices: Series, period: int) -> tuple[Series, Series, Series]:
    n = len(prices)
    if n <= period:
        nan_series = (math.nan,) * n
        return nan_series, nan_series, nan_series

    avg_gains: list[float] = [math.nan] * period
    avg_losses: list[float] = [math.nan] * period
    rsis: list[float] = [math.nan] * period

    seed_gains: list[float] = []
    seed_losses: list[float] = []
    seed_ok = True
    for t in range(1, period + 1):
        delta = prices[t] - prices[t - 1]
        if not math.isfinite(delta):
            seed_ok = False
            break
        seed_gains.append(delta if delta > 0.0 else 0.0)
        seed_losses.append(-delta if delta < 0.0 else 0.0)

    if seed_ok:
        ag = sum(seed_gains) / period
        al = sum(seed_losses) / period
    else:
        ag = al = math.nan
    avg_gains.append(ag)
    avg_losses.append(al)
    rsis.append(_rsi_value(ag, al))

    for t in range(period + 1, n):
        delta = prices[t] - prices[t - 1]
        if not (math.isfinite(delta) and math.isfinite(ag) and math.isfinite(al)):
            ag = al = math.nan
        else:
            gain = delta if delta > 0.0 else 0.0
            loss = -delta if delta < 0.0 else 0.0
            ag = (ag * (period - 1) + gain) / period
            al = (al * (period - 1) + loss) / period
        avg_gains.append(ag)
        avg_losses.append(al)
        rsis.append(_rsi_value(ag, al))

    return tuple(avg_gains), tuple(avg_losses), tuple(rsis)


def _rsi_held(rsi: Series, entry: float, exit_: float) -> tuple[bool, ...]:
    in_pos = False
    out: list[bool] = []
    for r in rsi:
        if math.isfinite(r):
            if not in_pos and r < entry:
                in_pos = True
            elif in_pos and r > exit_:
                in_pos = False
        out.append(in_pos)
    return tuple(out)


@dataclass(frozen=True, slots=True)
class MAState:
    """Precomputed fast and slow moving averages and active-signal flags, per symbol."""

    fast: Mapping[str, Series]
    slow: Mapping[str, Series]
    signal: Mapping[str, tuple[bool, ...]]


@dataclass(frozen=True, slots=True)
class MACrossover:
    """Long symbols whose fast simple moving average exceeds their slow moving average.

    Equal weight ``1 / m`` across the ``m`` symbols with an active signal, or 0 if none.
    Requires at least ``slow`` observations under a trailing window.

    Live catalogue toggles: signal_shift, window (cfg.zscore does not apply).
    """

    fast: int
    slow: int

    def __post_init__(self) -> None:
        if self.fast < 1 or self.fast >= self.slow:
            raise ValueError(f"require 1 <= fast < slow, got fast={self.fast}, slow={self.slow}")

    @property
    def name(self) -> str:
        return f"ma({self.fast},{self.slow})"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> MAState:
        fast_map = {
            sym: _shift_series(_sma(a, self.fast, cfg.window), cfg.signal_shift)
            for sym, a in adj_close.items()
        }
        slow_map = {
            sym: _shift_series(_sma(a, self.slow, cfg.window), cfg.signal_shift)
            for sym, a in adj_close.items()
        }
        signal_map = {
            sym: tuple(
                math.isfinite(f) and math.isfinite(s) and f > s
                for f, s in zip(fast_map[sym], slow_map[sym], strict=True)
            )
            for sym in adj_close
        }
        return MAState(fast=fast_map, slow=slow_map, signal=signal_map)

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        st = self._state(state)
        active = {s for s in symbols if st.signal[s][t]}
        w = 1.0 / len(active) if active else 0.0
        return {s: (w if s in active else 0.0) for s in symbols}

    @staticmethod
    def _state(state: object) -> MAState:
        if not isinstance(state, MAState):
            raise TypeError(f"expected MAState from prepare, got {type(state).__name__}")
        return state


@dataclass(frozen=True, slots=True)
class MomentumState:
    """Precomputed 12-1 momentum scores per symbol, plus series length and signal shift."""

    scores: Mapping[str, Series]
    n_bars: int
    signal_shift: int


@dataclass(frozen=True, slots=True)
class Momentum12_1:
    """Cross-sectional 12-1 momentum: ``adj_close[t - 21] / adj_close[t - 252] - 1``.

    On bars with ``t >= 252`` and ``t % rebalance_every == 0``, selects the ``top_k``
    highest finite scores (ties broken alphabetically by symbol) at equal weight
    ``1 / top_k``; holds the previous selection between rebalances.

    Live catalogue toggles: signal_shift (cfg.window and cfg.zscore do not apply).
    """

    top_k: int
    rebalance_every: int = 21

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError(f"top_k={self.top_k} must be at least 1")
        if self.rebalance_every < 1:
            raise ValueError(f"rebalance_every={self.rebalance_every} must be at least 1")

    @property
    def name(self) -> str:
        return f"mom12-1(top{self.top_k})"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> MomentumState:
        scores = {sym: _momentum_scores(a) for sym, a in adj_close.items()}
        n_bars = len(next(iter(adj_close.values()), ()))
        return MomentumState(scores=scores, n_bars=n_bars, signal_shift=cfg.signal_shift)

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        st = self._state(state)
        k = t - st.signal_shift
        if k < 0 or k >= st.n_bars:
            return {s: 0.0 for s in symbols}
        reb = k - (k % self.rebalance_every)
        if reb < MOM_LOOKBACK:
            return {s: 0.0 for s in symbols}
        ranked: list[tuple[float, str]] = []
        for s in symbols:
            score = st.scores[s][reb]
            if math.isfinite(score):
                ranked.append((-score, s))
        chosen = {s for _, s in sorted(ranked)[: self.top_k]}
        w = 1.0 / self.top_k
        return {s: (w if s in chosen else 0.0) for s in symbols}

    @staticmethod
    def _state(state: object) -> MomentumState:
        if not isinstance(state, MomentumState):
            raise TypeError(f"expected MomentumState from prepare, got {type(state).__name__}")
        return state


@dataclass(frozen=True, slots=True)
class RSIState:
    """Precomputed Wilder averages, RSI, and held-position flags, per symbol."""

    avg_gain: Mapping[str, Series]
    avg_loss: Mapping[str, Series]
    rsi: Mapping[str, Series]
    held: Mapping[str, tuple[bool, ...]]


@dataclass(frozen=True, slots=True)
class RSIReversion:
    """Wilder-smoothed RSI mean reversion with per-symbol hysteresis state machine.

    Enters when ``RSI < entry`` and exits when ``RSI > exit``. Equal weight ``1 / m``
    across the ``m`` held symbols, or 0 if none.

    Live catalogue toggles: signal_shift (cfg.window and cfg.zscore do not apply).
    """

    entry: float
    exit: float
    period: int = 14

    def __post_init__(self) -> None:
        if self.period < 2:
            raise ValueError(f"period={self.period} must be at least 2")
        if not (math.isfinite(self.entry) and math.isfinite(self.exit)):
            raise ValueError(f"entry={self.entry} and exit={self.exit} must be finite")
        if self.entry >= self.exit:
            raise ValueError(f"require entry < exit, got entry={self.entry}, exit={self.exit}")

    @property
    def name(self) -> str:
        return f"rsi{self.period}({self.entry:g},{self.exit:g})"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> RSIState:
        avg_gain: dict[str, Series] = {}
        avg_loss: dict[str, Series] = {}
        rsi_map: dict[str, Series] = {}
        held_map: dict[str, tuple[bool, ...]] = {}
        for sym, a in adj_close.items():
            ag, al, rsi = _wilder_rsi(a, self.period)
            held = _rsi_held(rsi, self.entry, self.exit)
            avg_gain[sym] = _shift_series(ag, cfg.signal_shift)
            avg_loss[sym] = _shift_series(al, cfg.signal_shift)
            rsi_map[sym] = _shift_series(rsi, cfg.signal_shift)
            held_map[sym] = _shift_flags(held, cfg.signal_shift)
        return RSIState(avg_gain=avg_gain, avg_loss=avg_loss, rsi=rsi_map, held=held_map)

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        st = self._state(state)
        active = {s for s in symbols if st.held[s][t]}
        w = 1.0 / len(active) if active else 0.0
        return {s: (w if s in active else 0.0) for s in symbols}

    @staticmethod
    def _state(state: object) -> RSIState:
        if not isinstance(state, RSIState):
            raise TypeError(f"expected RSIState from prepare, got {type(state).__name__}")
        return state
