"""Synthetic fixtures: deterministic, valid bars, a raw split jump and a step rate."""

from __future__ import annotations

from datetime import date
from itertools import pairwise

import pytest

from btforensics.data.market import CLOSE_MIN, Market
from btforensics.data.synthetic import gbm, regime_switch, with_split_and_dividend, with_step_rate

SYMBOLS = ("AAA", "BBB", "CCC")


def test_gbm_is_deterministic_per_seed() -> None:
    a = gbm(120, SYMBOLS, seed=7)
    b = gbm(120, SYMBOLS, seed=7)
    c = gbm(120, SYMBOLS, seed=8)
    assert a == b
    assert a != c
    assert len(a) == 120
    assert a.symbols == SYMBOLS


def test_gbm_does_not_touch_global_random_state() -> None:
    import random

    random.seed(123)
    expected = random.random()
    random.seed(123)
    gbm(50, SYMBOLS, seed=1)
    regime_switch(50, SYMBOLS, seed=1)
    assert random.random() == expected


def test_regime_switch_is_deterministic_per_seed() -> None:
    assert regime_switch(200, SYMBOLS, seed=3) == regime_switch(200, SYMBOLS, seed=3)
    assert regime_switch(200, SYMBOLS, seed=3) != regime_switch(200, SYMBOLS, seed=4)


@pytest.mark.parametrize("seed", range(10))
def test_fixtures_produce_valid_bars(seed: int) -> None:
    for market in (gbm(300, SYMBOLS, seed=seed), regime_switch(300, SYMBOLS, seed=seed)):
        market.validate()
        for sym in SYMBOLS:
            bars = market.bars_of(sym)
            # The open sits near the previous close: no overnight gap beyond 20%.
            for prev, nxt in zip(bars.close, bars.open[1:], strict=False):
                assert 0.8 < nxt / prev < 1.25


def test_dates_are_business_days_from_start() -> None:
    m = gbm(15, ("AAA",), seed=0, start=date(2021, 1, 2))  # a Saturday
    assert m.dates[0] == date(2021, 1, 4)
    assert all(d.weekday() < 5 for d in m.dates)
    assert all(a < b for a, b in pairwise(m.dates))
    assert len(set(m.dates)) == 15


@pytest.mark.parametrize("n", [0, -3])
def test_gbm_rejects_empty_length(n: int) -> None:
    with pytest.raises(ValueError):
        gbm(n, SYMBOLS, seed=0)


def test_gbm_rejects_no_symbols() -> None:
    with pytest.raises(ValueError):
        gbm(10, (), seed=0)


def test_split_fixture_has_raw_jump_of_ratio() -> None:
    base = gbm(100, SYMBOLS, seed=11)
    m = with_split_and_dividend(base, "BBB", split_at=40, ratio=2.0, div_at=70, amount=4.0)
    m.validate()
    raw, orig = m.bars_of("BBB"), base.bars_of("BBB")
    for field in ("open", "high", "low", "close"):
        before, after = getattr(raw, field), getattr(orig, field)
        assert before[:40] == after[:40]
        assert before[40:] == tuple(x / 2.0 for x in after[40:])
    assert raw.volume[:40] == orig.volume[:40]
    assert raw.volume[40:] == tuple(v * 2.0 for v in orig.volume[40:])
    # Other symbols are untouched.
    assert m.bars_of("AAA") == base.bars_of("AAA")
    split, div = m.actions
    assert (split.symbol, split.kind, split.ex_index, split.announce_index, split.value) == (
        "BBB",
        "split",
        40,
        35,
        2.0,
    )
    assert (div.symbol, div.kind, div.ex_index, div.announce_index, div.value) == (
        "BBB",
        "dividend",
        70,
        65,
        4.0,
    )
    assert m.print_time(("action", "0", "value", 0)) == (35, CLOSE_MIN)


def test_split_announcement_clamps_at_zero() -> None:
    m = with_split_and_dividend(
        gbm(30, SYMBOLS, seed=1), "AAA", split_at=2, ratio=5.0, div_at=4, amount=1.0
    )
    assert [a.announce_index for a in m.actions] == [0, 0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"symbol": "ZZZ"},
        {"split_at": 30},
        {"split_at": -1},
        {"div_at": 30},
        {"ratio": 0.0},
        {"amount": -1.0},
    ],
)
def test_split_fixture_rejects_bad_arguments(kwargs: dict[str, object]) -> None:
    args: dict[str, object] = {
        "symbol": "AAA",
        "split_at": 10,
        "ratio": 2.0,
        "div_at": 20,
        "amount": 1.0,
    }
    args.update(kwargs)
    with pytest.raises((ValueError, KeyError)):
        with_split_and_dividend(gbm(30, SYMBOLS, seed=1), **args)  # type: ignore[arg-type]


def test_step_rate_known_after_close_of_auction_bar() -> None:
    base = gbm(60, SYMBOLS, seed=2)
    m = with_step_rate(base, levels=((0, 0.065), (20, 0.0625), (45, 0.06)))
    (rf,) = m.aux
    assert rf.name == "rf"
    assert rf.values[:20] == (0.065,) * 20
    assert rf.values[20:45] == (0.0625,) * 25
    assert rf.values[45:] == (0.06,) * 15
    assert rf.known_at[:20] == ((0, CLOSE_MIN + 60),) * 20
    assert rf.known_at[20:45] == ((20, 990),) * 25
    assert rf.known_at[45:] == ((45, 990),) * 15
    # The new level is stamped on the auction bar itself but prints after that bar's
    # close, so the first bar that can legitimately use it is bar 21 at the open.
    assert m.print_time(("aux", "rf", "value", 20)) > m.print_time(("bar", "AAA", "close", 20))
    assert m.print_time(("aux", "rf", "value", 20)) < m.print_time(("bar", "AAA", "open", 21))
    assert m.bars == base.bars


def test_step_rate_lag_and_name() -> None:
    m = with_step_rate(gbm(10, SYMBOLS, seed=2), name="repo", publish_lag_minutes=15)
    assert m.aux[0].name == "repo"
    assert m.aux[0].known_at[5] == (0, CLOSE_MIN + 15)
    assert m.aux[0].values == (0.065,) * 10


@pytest.mark.parametrize(
    "kwargs",
    [
        {"levels": ()},
        {"levels": ((1, 0.06),)},
        {"levels": ((0, 0.06), (5, 0.05), (5, 0.04))},
        {"levels": ((0, 0.06), (10, 0.05))},
        {"publish_lag_minutes": 0},
        {"publish_lag_minutes": 24 * 60},
        {"name": "rf_dup"},
    ],
)
def test_step_rate_rejects_bad_arguments(kwargs: dict[str, object]) -> None:
    base: Market = gbm(10, SYMBOLS, seed=2)
    if kwargs.get("name") == "rf_dup":
        base = with_step_rate(base)
        kwargs = {}
    with pytest.raises(ValueError):
        with_step_rate(base, **kwargs)  # type: ignore[arg-type]
