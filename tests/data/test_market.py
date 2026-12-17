"""Market snapshot: truncation, print times, immutable edits and bar validity."""

from __future__ import annotations

import math
from datetime import date, timedelta

import pytest

from btforensics.data.market import (
    CLOSE_MIN,
    FIELDS,
    OPEN_MIN,
    PRINT_MIN,
    AuxSeries,
    Bars,
    CorporateAction,
    Market,
)


def _bars(n: int, base: float = 100.0) -> Bars:
    opens = tuple(base + i for i in range(n))
    closes = tuple(o + 0.5 for o in opens)
    return Bars(
        open=opens,
        high=tuple(c + 1.0 for c in closes),
        low=tuple(o - 1.0 for o in opens),
        close=closes,
        volume=tuple(1000.0 for _ in range(n)),
    )


def _market(n: int = 6) -> Market:
    dates = tuple(date(2020, 1, 1) + timedelta(days=i) for i in range(n))
    return Market(
        dates=dates,
        symbols=("AAA", "BBB"),
        bars=(_bars(n), _bars(n, 50.0)),
        actions=(
            CorporateAction("AAA", "split", ex_index=4, announce_index=2, value=2.0),
            CorporateAction("BBB", "dividend", ex_index=5, announce_index=4, value=3.0),
        ),
        aux=(
            AuxSeries(
                "rf",
                values=tuple(0.065 for _ in range(n)),
                known_at=tuple((i, CLOSE_MIN + 60) for i in range(n)),
            ),
        ),
    )


def test_truncate_drops_future_bars_and_unannounced_actions() -> None:
    m = _market(6)
    t = m.truncate(3)
    assert len(t) == 3
    assert t.dates == m.dates[:3]
    assert t.bars_of("AAA").close == m.bars_of("AAA").close[:3]
    assert t.bars_of("BBB").volume == m.bars_of("BBB").volume[:3]
    # The split is announced at the close of bar 2, inside the prefix, though it goes ex
    # at bar 4; the dividend is announced at bar 4 and must not be visible.
    assert t.actions == (m.actions[0],)
    assert t.aux[0].values == m.aux[0].values[:3]
    assert t.aux[0].known_at == m.aux[0].known_at[:3]
    assert len(m) == 6
    assert m.truncate(6) == m
    assert len(m.truncate(0)) == 0


@pytest.mark.parametrize("n", [-1, 7])
def test_truncate_rejects_out_of_range(n: int) -> None:
    with pytest.raises(ValueError):
        _market(6).truncate(n)


def test_print_time_orders_open_before_close() -> None:
    m = _market()
    assert m.print_time(("bar", "AAA", "open", 2)) == (2, OPEN_MIN)
    assert m.print_time(("bar", "AAA", "close", 2)) == (2, CLOSE_MIN)
    assert m.print_time(("bar", "AAA", "open", 2)) < m.print_time(("bar", "AAA", "close", 2))
    assert m.print_time(("bar", "AAA", "close", 2)) < m.print_time(("bar", "AAA", "open", 3))
    for field in FIELDS:
        assert m.print_time(("bar", "BBB", field, 1)) == (1, PRINT_MIN[field])
    assert m.print_time(("aux", "rf", "value", 3)) == (3, CLOSE_MIN + 60)
    assert m.print_time(("action", "0", "value", 0)) == (2, CLOSE_MIN)
    assert m.print_time(("action", "1", "announce_index", 0)) == (4, CLOSE_MIN)


@pytest.mark.parametrize(
    "cell",
    [
        ("tick", "AAA", "open", 0),
        ("bar", "ZZZ", "open", 0),
        ("bar", "AAA", "vwap", 0),
        ("bar", "AAA", "open", 6),
        ("bar", "AAA", "open", -1),
        ("aux", "repo", "value", 0),
        ("aux", "rf", "known_at", 0),
        ("aux", "rf", "value", 6),
        ("action", "2", "value", 0),
        ("action", "x", "value", 0),
        ("action", "-1", "value", 0),
        ("action", "0", "ex_index", 0),
        ("action", "0", "value", 1),
    ],
)
def test_unknown_cell_is_rejected(cell: tuple[str, str, str, int]) -> None:
    m = _market()
    with pytest.raises(ValueError):
        m.print_time(cell)
    with pytest.raises(ValueError):
        m.with_values({cell: 1.0})


def test_with_values_returns_new_market_and_leaves_original() -> None:
    m = _market()
    before = (m.bars_of("AAA").close, m.aux[0].values, m.actions)
    new = m.with_values(
        {
            ("bar", "AAA", "close", 3): 999.0,
            ("bar", "AAA", "close", 5): 0.0,
            ("bar", "AAA", "high", 3): 1000.0,
            ("bar", "BBB", "volume", 0): math.nan,
            ("aux", "rf", "value", 2): 0.0,
            ("aux", "rf", "value", 4): math.nan,
            ("action", "0", "value", 0): 5.0,
            ("action", "1", "announce_index", 0): 5.0,
        }
    )
    assert new is not m
    assert (m.bars_of("AAA").close, m.aux[0].values, m.actions) == before
    assert new.bars_of("AAA").close[3] == 999.0
    assert new.bars_of("AAA").close[5] == 0.0
    assert new.bars_of("AAA").close[4] == m.bars_of("AAA").close[4]
    assert new.bars_of("AAA").high[3] == 1000.0
    assert new.bars_of("AAA").close[:3] == m.bars_of("AAA").close[:3]
    assert new.bars_of("AAA").open == m.bars_of("AAA").open
    assert math.isnan(new.bars_of("BBB").volume[0])
    assert new.aux[0].values[2] == 0.0
    assert math.isnan(new.aux[0].values[4])
    assert new.aux[0].known_at == m.aux[0].known_at
    assert new.actions[0].value == 5.0
    assert new.actions[1].announce_index == 5
    assert isinstance(new.actions[1].announce_index, int)
    assert new.print_time(("action", "1", "value", 0)) == (5, CLOSE_MIN)
    assert m.with_values({}) == m


def test_with_values_can_move_announcement_past_ex_date() -> None:
    new = _market().with_values({("action", "0", "announce_index", 0): 5.0})
    assert new.actions[0].announce_index == 5
    assert new.actions[0].ex_index == 4


@pytest.mark.parametrize("bad", [2.5, math.nan, -1.0])
def test_with_values_rejects_bad_announce_index(bad: float) -> None:
    with pytest.raises(ValueError):
        _market().with_values({("action", "0", "announce_index", 0): bad})


def test_validate_accepts_clean_market_and_zero_volume() -> None:
    m = _market()
    m.validate()
    m.with_values({("bar", "AAA", "volume", 2): 0.0}).validate()


def test_validate_rejects_high_below_close() -> None:
    m = _market()
    close = m.bars_of("AAA").close[2]
    with pytest.raises(ValueError, match="high"):
        m.with_values({("bar", "AAA", "high", 2): close - 0.01}).validate()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("low", 1e6),
        ("open", math.nan),
        ("close", math.inf),
        ("low", 0.0),
        ("low", -1.0),
        ("volume", -1.0),
        ("volume", math.nan),
    ],
)
def test_validate_rejects_invalid_bar(field: str, value: float) -> None:
    with pytest.raises(ValueError):
        _market().with_values({("bar", "BBB", field, 1): value}).validate()


def test_post_init_rejects_inconsistent_lengths() -> None:
    m = _market(4)
    short = Bars(open=(1.0,), high=(1.0,), low=(1.0,), close=(1.0,), volume=(1.0,))
    ragged = Bars(
        open=(1.0,) * 4, high=(1.0,) * 4, low=(1.0,) * 4, close=(1.0,) * 3, volume=(1.0,) * 4
    )
    with pytest.raises(ValueError):
        Market(dates=m.dates, symbols=("AAA",), bars=(short,))
    with pytest.raises(ValueError):
        Market(dates=m.dates, symbols=("AAA",), bars=(ragged,))
    with pytest.raises(ValueError):
        Market(dates=m.dates, symbols=("AAA", "BBB"), bars=(m.bars[0],))
    with pytest.raises(ValueError):
        Market(dates=m.dates, symbols=("AAA", "AAA"), bars=m.bars)
    with pytest.raises(ValueError):
        Market(
            dates=m.dates,
            symbols=m.symbols,
            bars=m.bars,
            aux=(AuxSeries("rf", values=(0.1,) * 4, known_at=((0, OPEN_MIN),) * 3),),
        )
    with pytest.raises(ValueError):
        Market(dates=m.dates, symbols=m.symbols, bars=m.bars, aux=(m.aux[0], m.aux[0]))
    with pytest.raises(ValueError):
        Market(
            dates=m.dates,
            symbols=m.symbols,
            bars=m.bars,
            actions=(CorporateAction("ZZZ", "split", 1, 0, 2.0),),
        )


def test_post_init_does_not_check_prices() -> None:
    m = _market(3)
    bad = Bars(
        open=(-1.0,) * 3, high=(math.nan,) * 3, low=(5.0,) * 3, close=(0.0,) * 3, volume=(-3.0,) * 3
    )
    corrupted = Market(dates=m.dates, symbols=("AAA",), bars=(bad,))
    with pytest.raises(ValueError):
        corrupted.validate()


def test_bars_of_unknown_symbol_raises_key_error() -> None:
    with pytest.raises(KeyError):
        _market().bars_of("ZZZ")
