"""F-sweep: the fill-time rule at every bar, which random draws cannot promise."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pytest

from btforensics.engine import Backtest, ExecutionConfig, make_backtest
from btforensics.engine.fixtures import fixture_gbm
from btforensics.engine.strategy import Series
from btforensics.integrity import certify
from btforensics.integrity.probes import ProbeResult, _sweep_bars, canonical, run_probes


@dataclass(frozen=True)
class PeekOnce:
    """Holds what rose today, except on one bar, where it holds what will rise tomorrow."""

    bar: int
    name: str = "peek once"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> object:
        return adj_close

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        assert isinstance(state, dict)
        n = len(state[symbols[0]])
        a, b = (t, t + 1) if t == self.bar and t + 1 < n else (t - 1, t)
        up = [s for s in symbols if a >= 0 and state[s][b] > state[s][a]]
        return {s: (1 / len(up) if s in up else 0.0) for s in symbols}


def _probes(backtest: Backtest, r: int, sweep: int | None) -> dict[str, ProbeResult]:
    market = fixture_gbm()
    got = run_probes(backtest, market, backtest(market), r=r, seed=0, sweep=sweep)
    return {p.probe: p for p in got}


@pytest.mark.slow
@pytest.mark.parametrize("bar", [7, 150, 290])
def test_a_leak_on_one_bar_is_caught_and_located(bar: int) -> None:
    got = _probes(make_backtest(PeekOnce(bar)), 32, None)
    sweep = got["F-sweep"]
    assert sweep.verdict == "FAIL" and sweep.detected == 1 and sweep.first_bar == bar
    assert sweep.samples == 300 and sweep.ci is None
    assert got["F-samebar"].verdict == "PASS"  # what 32 random draws make of it


def test_a_limit_spends_half_its_bars_where_the_strategy_acts() -> None:
    market = fixture_gbm()
    base = canonical(make_backtest(PeekOnce(150))(market))
    assert _sweep_bars(base, 300, None) == _sweep_bars(base, 300, 300) == list(range(300))
    bars = _sweep_bars(base, 300, 40)
    assert len(bars) == len(set(bars)) == 40 and bars == sorted(bars)
    fills = {i.bar for i in base.fills}
    assert sum(t in fills for t in bars) >= 20


def test_the_sweep_can_be_turned_off_but_not_made_negative() -> None:
    backtest = make_backtest(PeekOnce(150))
    assert _probes(backtest, 1, 0)["F-sweep"].verdict == "N/A"
    with pytest.raises(ValueError, match="sweep"):
        certify(backtest, fixture_gbm(), r=1, sweep=-1)
