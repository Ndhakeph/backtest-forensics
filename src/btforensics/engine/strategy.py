"""The strategy interface and the reference test strategy, a z-score mean reversion.

The engine is NOT causal by construction. ``Strategy.prepare`` receives the full adjusted
close series, the way vectorised engines precompute features, so a strategy can read the
future if it wants to. Checking that it does not is the certifier's job. The signal
switches in ``ExecutionConfig`` (shift, centred window, full-sample z) are exactly such
reads, planted on purpose.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from btforensics.engine.config import ExecutionConfig

Series = tuple[float, ...]


class Strategy(Protocol):
    """Target weights per bar. ``prepare`` runs once on the whole series; ``decide`` per bar."""

    @property
    def name(self) -> str: ...

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> object: ...

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> Mapping[str, float]: ...


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _pstdev(xs: Sequence[float]) -> float:
    m = _mean(xs)
    return math.sqrt(sum((x - m) * (x - m) for x in xs) / len(xs))


def _zscore(x: float, window: Sequence[float]) -> float:
    """``(x - mean) / pstdev`` over a window with every element finite, else NaN."""
    if not window or not math.isfinite(x) or not all(math.isfinite(w) for w in window):
        return math.nan
    sd = _pstdev(window)
    if sd == 0 or not math.isfinite(sd):
        return math.nan
    return (x - _mean(window)) / sd


@dataclass(frozen=True, slots=True)
class ZState:
    """Precomputed z-scores and adjusted prices, per symbol."""

    z: Mapping[str, Series]
    price: Mapping[str, Series]


@dataclass(frozen=True, slots=True)
class ZMeanReversion:
    """Long the most oversold names by the z-score of their ``ret_days`` return.

    ret[t] = a[t + s] / a[t - ret_days + s] - 1 with s = -signal_shift, and z[t] compares
    ret[t] with a window of returns chosen by the config. A name qualifies when z[t] <=
    entry_z and its adjusted close is at least ``min_price``; up to ``max_names`` of the
    lowest z (ties by symbol) get 1 / max_names each.
    """

    lookback: int = 20
    ret_days: int = 5
    entry_z: float = -1.0
    max_names: int = 3
    min_price: float = 50.0
    name: str = "z_mean_reversion"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> ZState:
        z = {s: self._z(self._returns(a, -cfg.signal_shift), cfg) for s, a in adj_close.items()}
        return ZState(z=z, price=dict(adj_close))

    def from_signals(self, z: Mapping[str, Series], price: Mapping[str, Series]) -> ZState:
        """Build a state from given signals; used to test the selection rule alone."""
        return ZState(z=dict(z), price=dict(price))

    def zscores(self, state: object) -> Mapping[str, Series]:
        return self._state(state).z

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        st = self._state(state)
        ranked: list[tuple[float, str]] = []
        for s in symbols:
            z, a = st.z[s][t], st.price[s][t]
            if math.isfinite(z) and z <= self.entry_z and math.isfinite(a) and a >= self.min_price:
                ranked.append((z, s))
        chosen = {s for _, s in sorted(ranked)[: self.max_names]}
        return {s: (1.0 / self.max_names if s in chosen else 0.0) for s in symbols}

    def _returns(self, a: Series, s: int) -> Series:
        n = len(a)
        out: list[float] = []
        for t in range(n):
            hi, lo = t + s, t - self.ret_days + s
            if lo < 0 or hi >= n or not math.isfinite(a[lo]) or a[lo] == 0:
                out.append(math.nan)
                continue
            r = a[hi] / a[lo] - 1.0
            out.append(r if math.isfinite(r) else math.nan)
        return tuple(out)

    def _z(self, ret: Series, cfg: ExecutionConfig) -> Series:
        n = len(ret)
        if cfg.zscore == "full_sample":
            finite = [r for r in ret if math.isfinite(r)]
            return tuple(_zscore(r, finite) for r in ret)
        if cfg.window == "trailing":
            left, right = self.lookback - 1, 0
        else:
            left = right = self.lookback // 2
        out: list[float] = []
        for t in range(n):
            if t - left < 0 or t + right >= n:
                out.append(math.nan)
            else:
                out.append(_zscore(ret[t], ret[t - left : t + right + 1]))
        return tuple(out)

    @staticmethod
    def _state(state: object) -> ZState:
        if not isinstance(state, ZState):
            raise TypeError(f"expected ZState from prepare, got {type(state).__name__}")
        return state
