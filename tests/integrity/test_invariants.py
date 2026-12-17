"""Ledger and metric invariants, checked on one baseline record."""

from __future__ import annotations

import dataclasses
from datetime import date, timedelta

import pytest

from btforensics.data import Market
from btforensics.engine import ExecutionConfig, RunRecord, ZMeanReversion, make_backtest
from btforensics.engine.fixtures import fixture_gbm, fixture_rate, fixture_split
from btforensics.integrity.invariants import (
    INVARIANTS,
    check_invariants,
    published_rf,
    recompute_metrics,
    true_ann_factor,
)
from btforensics.integrity.probes import ProbeResult


def _run(market: Market, **cfg: object) -> RunRecord:
    return make_backtest(ZMeanReversion(), ExecutionConfig(**cfg))(market)  # type: ignore[arg-type]


def _by_name(results: tuple[ProbeResult, ...]) -> dict[str, ProbeResult]:
    return {p.probe: p for p in results}


@pytest.mark.parametrize("fixture", [fixture_gbm, fixture_rate, fixture_split])
def test_clean_record_passes_every_invariant(fixture: object) -> None:
    market = fixture()  # type: ignore[operator]
    res = _by_name(check_invariants(_run(market), market))
    assert tuple(res) == INVARIANTS
    for name, r in res.items():
        assert r.verdict == "PASS", (name, r.detail)


def test_invariant_detects_undebited_fees() -> None:
    market = fixture_gbm()
    rec = _run(market, debit_fees=False)
    res = _by_name(check_invariants(rec, market))
    assert res["L1-cash"].verdict == "FAIL"
    assert res["L1-cash"].first_bar == rec.fills[0].bar
    assert {n for n, r in res.items() if r.verdict == "FAIL"} == {"L1-cash"}


def test_negative_cash_breaks_solvency_unless_leverage_is_allowed() -> None:
    market = fixture_gbm()
    rec = _run(market)
    k = 50
    row = rec.ledger[k]
    broke = dataclasses.replace(
        rec,
        ledger=(*rec.ledger[:k], dataclasses.replace(row, cash=-5.0), *rec.ledger[k + 1 :]),
    )
    res = _by_name(check_invariants(broke, market))
    assert res["L3-solvency"].verdict == "FAIL"
    assert res["L3-solvency"].first_bar == k
    levered = _by_name(check_invariants(dataclasses.replace(broke, leverage_allowed=True), market))
    assert levered["L3-solvency"].verdict == "N/A"


def test_price_outside_the_bar_breaks_range() -> None:
    market = fixture_gbm()
    rec = _run(market)
    k = 10
    fill = rec.fills[k]
    high = market.bars_of(fill.symbol).high[fill.bar]
    moved = dataclasses.replace(fill, price=high * 1.01, ref_price=high * 1.01)
    res = _by_name(
        check_invariants(
            dataclasses.replace(rec, fills=(*rec.fills[:k], moved, *rec.fills[k + 1 :])), market
        )
    )
    assert res["L4-range"].verdict == "FAIL"
    assert res["L4-range"].first_bar == fill.bar
    assert res["L4-range"].detected == 1


def test_fill_on_a_bar_outside_the_market_breaks_range() -> None:
    market = fixture_gbm()
    rec = _run(market)
    moved = dataclasses.replace(rec.fills[0], bar=len(market) + 5)
    res = _by_name(check_invariants(dataclasses.replace(rec, fills=(moved,)), market))
    assert res["L4-range"].verdict == "FAIL"


def test_position_drift_breaks_position() -> None:
    market = fixture_gbm()
    rec = _run(market, position_from_ordered_qty=True)
    res = _by_name(check_invariants(rec, market))
    assert res["L5-position"].verdict == "FAIL"


@dataclasses.dataclass(frozen=True)
class HoldAAA:
    """Half the book in AAA at every bar, so a position runs through the split."""

    name: str = "hold_aaa"

    def prepare(self, adj_close: object, cfg: ExecutionConfig) -> object:
        return None

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        return {s: (0.5 if s == "AAA" else 0.0) for s in symbols}


def test_position_follows_a_split() -> None:
    market = fixture_split()
    rec = make_backtest(HoldAAA())(market)
    before, after = dict(rec.ledger[149].positions)["AAA"], dict(rec.ledger[150].positions)["AAA"]
    assert after > 4 * before  # the 1:5 split, then the open rebalance trims a little
    assert _by_name(check_invariants(rec, market))["L5-position"].verdict == "PASS"


def test_favourable_slippage_breaks_adverse() -> None:
    market = fixture_gbm()
    rec = _run(market, slippage_sign_bug=True)
    res = _by_name(check_invariants(rec, market))
    assert res["L6-adverse"].verdict == "FAIL"
    sells = [f for f in rec.fills if f.side == -1]
    assert res["L6-adverse"].first_bar == sells[0].bar


def test_wrong_annualisation_breaks_recompute() -> None:
    market = fixture_gbm()
    res = _by_name(check_invariants(_run(market, ann_factor=365.0), market))
    assert res["M-recompute"].verdict == "FAIL"
    assert "ann_factor" in res["M-recompute"].detail


def test_recompute_matches_the_clean_engine_exactly() -> None:
    market = fixture_rate()
    rec = _run(market)
    again = recompute_metrics(rec, market)
    for key in ("total_return", "cagr", "sharpe", "max_drawdown", "ann_factor"):
        assert again[key] == rec.metrics[key], key


def test_nothing_to_check_is_no_evidence() -> None:
    market = fixture_gbm()
    rec = _run(market)
    empty = dataclasses.replace(rec, fills=(), ledger=(), dividends=(), interest=())
    res = _by_name(check_invariants(empty, market))
    for name in INVARIANTS:
        assert res[name].verdict == "NO-EVIDENCE", name


def _dates(step_days: int, n: int = 30) -> tuple[date, ...]:
    return tuple(date(2020, 1, 1) + timedelta(days=step_days * i) for i in range(n))


@pytest.mark.parametrize(("step", "ann"), [(1, 252.0), (3, 252.0), (7, 52.0), (30, 12.0)])
def test_true_ann_factor_from_calendar_gaps(step: int, ann: float) -> None:
    assert true_ann_factor(_dates(step)) == ann


def test_true_ann_factor_of_one_date_is_daily() -> None:
    assert true_ann_factor(_dates(1, 1)) == 252.0


def test_published_rf_waits_for_publication() -> None:
    market = fixture_rate()
    rf = published_rf(market)
    assert rf is not None
    assert rf[0] == 0.0  # the bar-0 level prints at 16:30, after the close
    assert rf[1] == 0.065
    assert rf[60] == 0.065 and rf[61] == 0.070
    assert published_rf(fixture_gbm()) is None
