"""Loader: undo vendor split adjustment, verify hashes, refuse vendor-adjusted series."""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

import pytest

from btforensics.data.loader import (
    Action,
    DataError,
    Row,
    check_raw,
    load,
    raw_dividend,
    reconstruct_raw,
    sha256,
    split_factor_after,
)
from btforensics.data.market import CLOSE_MIN
from btforensics.engine.fixtures import fixture_split
from btforensics.mutants.catalogue import vendor_adjusted

SPLIT = Action("AAA", "split", date(2024, 1, 3), 2.0)


def _vendor_rows() -> tuple[Row, ...]:
    # The vendor shows 50 before a 1:2 split on 3 Jan, i.e. a raw price of 100.
    return (
        Row(date(2024, 1, 1), 50.0, 51.0, 49.0, 50.0, 2000.0),
        Row(date(2024, 1, 2), 50.0, 51.0, 49.0, 50.0, 2000.0),
        Row(date(2024, 1, 3), 50.0, 51.0, 49.0, 50.0, 2000.0),
    )


def test_reconstruct_multiplies_prices_and_divides_volume_before_the_ex_date() -> None:
    raw = reconstruct_raw(_vendor_rows(), [SPLIT])
    assert [r.close for r in raw] == [100.0, 100.0, 50.0]
    assert [r.volume for r in raw] == [1000.0, 1000.0, 2000.0]


def test_split_factor_compounds_later_splits_only() -> None:
    later = Action("AAA", "split", date(2024, 6, 1), 5.0)
    assert split_factor_after(date(2024, 1, 1), [SPLIT, later]) == 10.0
    assert split_factor_after(date(2024, 3, 1), [SPLIT, later]) == 5.0
    assert split_factor_after(date(2024, 7, 1), [SPLIT, later]) == 1.0


def test_zero_ratio_split_is_rejected() -> None:
    with pytest.raises(DataError, match="ratio"):
        split_factor_after(date(2024, 1, 1), [Action("AAA", "split", date(2024, 2, 1), 0.0)])


def test_dividend_before_split_is_scaled_back_to_raw() -> None:
    div = Action("AAA", "dividend", date(2024, 1, 2), 1.5)
    assert raw_dividend(div, [SPLIT]).value == 3.0


def test_check_raw_passes_a_raw_series_and_fails_the_vendor_adjusted_one() -> None:
    check_raw(fixture_split())
    k1 = vendor_adjusted()
    # K1 drops its actions, so give the check the split it should have seen.
    split = next(a for a in fixture_split().actions if a.kind == "split")
    from dataclasses import replace

    with pytest.raises(DataError, match="vendor-adjusted"):
        check_raw(replace(k1, actions=(split,)))


def _write(root: Path, rows: dict[str, tuple[Row, ...]], actions: list[Action]) -> Path:
    raw = root / "raw"
    raw.mkdir()
    by_symbol = {}
    for sym, rs in rows.items():
        name = f"raw/{sym}.csv"
        by_symbol[sym] = name
        with (root / name).open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["date", "open", "high", "low", "close", "volume"])
            for r in rs:
                w.writerow([r.day.isoformat(), r.open, r.high, r.low, r.close, r.volume])
    with (raw / "actions.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["symbol", "kind", "date", "value"])
        for a in actions:
            w.writerow([a.symbol, a.kind, a.day.isoformat(), a.value])
    names = [*by_symbol.values(), "raw/actions.csv"]
    manifest = {
        "symbols": [s for s in rows if not s.startswith("^")],
        "index": next((s for s in rows if s.startswith("^")), None),
        "by_symbol": by_symbol,
        "actions": "raw/actions.csv",
        "files": {n: {"sha256": sha256(root / n)} for n in names},
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _raw_rows() -> tuple[Row, ...]:
    return reconstruct_raw(_vendor_rows(), [SPLIT])


def test_load_builds_market_with_split_action_and_index_as_aux(tmp_path: Path) -> None:
    index = tuple(Row(r.day, 2e4, 2e4, 2e4, 2e4, 0.0) for r in _vendor_rows())
    path = _write(tmp_path, {"AAA": _raw_rows(), "^NSEI": index}, [SPLIT])
    m = load(path)
    assert m.symbols == ("AAA",)
    assert m.actions[0].kind == "split" and m.actions[0].ex_index == 2
    assert m.actions[0].announce_index == 1
    assert m.aux[0].name == "index_close" and m.aux[0].values == (2e4, 2e4, 2e4)


def test_a_gap_in_the_index_never_drops_a_traded_day(tmp_path: Path) -> None:
    # Yahoo's ^NSEI misses days the stocks traded (HDFCBANK's 5:1 split day among them).
    # The index is not traded, so it must not set the calendar: the gap carries the last
    # index print forward, stamped with the time it really printed.
    days = [r.day for r in _vendor_rows()]
    index = (Row(days[0], 1e4, 1e4, 1e4, 1e4, 0.0), Row(days[2], 3e4, 3e4, 3e4, 3e4, 0.0))
    path = _write(tmp_path, {"AAA": _raw_rows(), "^NSEI": index}, [SPLIT])
    m = load(path)
    assert m.dates == tuple(days)
    assert m.actions[0].ex_index == 2
    assert m.aux[0].values == (1e4, 1e4, 3e4)
    assert m.aux[0].known_at == ((0, CLOSE_MIN), (0, CLOSE_MIN), (2, CLOSE_MIN))


def test_an_index_that_starts_after_the_stocks_is_rejected(tmp_path: Path) -> None:
    days = [r.day for r in _vendor_rows()]
    index = tuple(Row(d, 1e4, 1e4, 1e4, 1e4, 0.0) for d in days[1:])
    path = _write(tmp_path, {"AAA": _raw_rows(), "^NSEI": index}, [SPLIT])
    with pytest.raises(DataError, match="index"):
        load(path)


def test_load_rejects_a_tampered_file(tmp_path: Path) -> None:
    path = _write(tmp_path, {"AAA": _raw_rows()}, [SPLIT])
    with (tmp_path / "raw/AAA.csv").open("a") as fh:
        fh.write("2024-01-04,50,51,49,50,2000\n")
    with pytest.raises(DataError, match="SHA-256"):
        load(path)


def test_load_rejects_vendor_adjusted_rows(tmp_path: Path) -> None:
    path = _write(tmp_path, {"AAA": _vendor_rows()}, [SPLIT])
    with pytest.raises(DataError, match="vendor-adjusted"):
        load(path)


def test_load_keeps_in_range_dividends_and_skips_out_of_range_actions(tmp_path: Path) -> None:
    actions = [
        SPLIT,
        Action("AAA", "dividend", date(2024, 1, 2), 3.0),
        Action("AAA", "dividend", date(2023, 6, 1), 1.0),  # before the data
        Action("AAA", "dividend", date(2024, 1, 1), 1.0),  # on the first bar: no prior close
        Action("ZZZ", "dividend", date(2024, 1, 2), 1.0),  # not traded
    ]
    m = load(_write(tmp_path, {"AAA": _raw_rows()}, actions))
    assert [(a.kind, a.ex_index, a.value) for a in m.actions] == [
        ("split", 2, 2.0),
        ("dividend", 1, 3.0),
    ]


def test_load_rejects_unknown_action_kind(tmp_path: Path) -> None:
    bad = Action("AAA", "merger", date(2024, 1, 2), 1.0)
    with pytest.raises(DataError, match="unknown action kind"):
        load(_write(tmp_path, {"AAA": _raw_rows()}, [SPLIT, bad]))


def test_load_needs_two_shared_dates(tmp_path: Path) -> None:
    one = (_raw_rows()[0],)
    other = (Row(date(2024, 1, 2), 1.0, 1.0, 1.0, 1.0, 1.0),)
    with pytest.raises(DataError, match="fewer than 2 dates"):
        load(_write(tmp_path, {"AAA": one, "BBB": other}, []))
