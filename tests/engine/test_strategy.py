"""ZMeanReversion: signal construction per config, selection rule, and edge handling."""

from __future__ import annotations

import math

import pytest

from btforensics.engine import ExecutionConfig, ZMeanReversion
from btforensics.engine.fixtures import SYMBOLS, fixture_gbm


def _adj() -> dict[str, tuple[float, ...]]:
    market = fixture_gbm()
    return {s: market.bars_of(s).close for s in market.symbols}


def _z(cfg: ExecutionConfig, adj: dict[str, tuple[float, ...]]) -> dict[str, tuple[float, ...]]:
    strat = ZMeanReversion()
    state = strat.prepare(adj, cfg)
    return strat.zscores(state)


def _same(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all((math.isnan(x) and math.isnan(y)) or x == y for x, y in zip(a, b, strict=True))


def test_reference_signal_uses_only_the_past() -> None:
    adj = _adj()
    full = _z(ExecutionConfig(), adj)
    for k in (30, 120):
        cut = _z(ExecutionConfig(), {s: v[:k] for s, v in adj.items()})
        for s in SYMBOLS:
            assert _same(cut[s], full[s][:k])


@pytest.mark.parametrize(
    "cfg",
    [
        ExecutionConfig(signal_shift=-1),
        ExecutionConfig(window="centred"),
        ExecutionConfig(zscore="full_sample"),
    ],
)
def test_leaky_signals_change_when_the_future_is_cut(cfg: ExecutionConfig) -> None:
    adj = _adj()
    full = _z(cfg, adj)
    cut = _z(cfg, {s: v[:120] for s, v in adj.items()})
    assert not all(_same(cut[s], full[s][:120]) for s in SYMBOLS)


def test_edges_are_nan_not_wrapped() -> None:
    z = _z(ExecutionConfig(), _adj())["AAA"]
    # ret needs t >= 5; the trailing window of 20 returns needs t >= 24.
    assert all(math.isnan(x) for x in z[:24])
    assert math.isfinite(z[24])
    zs = _z(ExecutionConfig(signal_shift=-1), _adj())["AAA"]
    assert math.isnan(zs[-1])
    zc = _z(ExecutionConfig(window="centred"), _adj())["AAA"]
    assert all(math.isnan(x) for x in zc[-10:])


def test_full_sample_zscore_has_zero_mean() -> None:
    z = _z(ExecutionConfig(zscore="full_sample"), _adj())["BBB"]
    finite = [x for x in z if math.isfinite(x)]
    assert len(finite) == 295
    assert abs(sum(finite) / len(finite)) < 1e-12


def test_constant_prices_and_zero_prices_give_nan_not_errors() -> None:
    flat = {"AAA": tuple(100.0 for _ in range(40)), "BBB": (0.0,) * 40}
    z = _z(ExecutionConfig(), flat)
    assert all(math.isnan(x) for x in z["AAA"])
    assert all(math.isnan(x) for x in z["BBB"])
    zf = _z(ExecutionConfig(zscore="full_sample"), flat)
    assert all(math.isnan(x) for x in zf["AAA"])


def test_decide_picks_most_oversold_up_to_max_names_ties_by_name() -> None:
    strat = ZMeanReversion(max_names=2)
    state = strat.from_signals(
        z={"A": (-1.5,), "B": (-2.0,), "C": (-1.5,), "D": (-0.5,), "E": (math.nan,)},
        price={"A": (100.0,), "B": (100.0,), "C": (100.0,), "D": (100.0,), "E": (100.0,)},
    )
    w = strat.decide(state, 0, ("A", "B", "C", "D", "E"))
    assert w == {"A": 0.5, "B": 0.5, "C": 0.0, "D": 0.0, "E": 0.0}


def test_min_price_filter_uses_adjusted_close() -> None:
    strat = ZMeanReversion()
    state = strat.from_signals(z={"A": (-3.0,), "B": (-2.0,)}, price={"A": (49.99,), "B": (50.0,)})
    assert strat.decide(state, 0, ("A", "B")) == {"A": 0.0, "B": 1 / 3}


def test_decide_rejects_foreign_state() -> None:
    with pytest.raises(TypeError):
        ZMeanReversion().decide(object(), 0, ("A",))
