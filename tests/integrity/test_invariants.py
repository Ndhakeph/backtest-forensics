"""Ledger and metric invariants, checked on one baseline record."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from datetime import date, timedelta
from decimal import Decimal

import pytest

from btforensics.costs import BrokerageOnly, CostModel, FlatBps, IndiaDelivery
from btforensics.data import CLOSE_MIN, OPEN_MIN, Market
from btforensics.engine import ExecutionConfig, RunRecord, ZMeanReversion, make_backtest
from btforensics.engine.fixtures import (
    STOPS_CONFIG,
    fixture_gbm,
    fixture_rate,
    fixture_split,
    fixture_stops,
)
from btforensics.engine.record import LedgerRow
from btforensics.integrity.invariants import (
    FILL_RULES,
    INVARIANTS,
    check_invariants,
    published_rf,
    recompute_metrics,
    true_ann_factor,
)
from btforensics.integrity.probes import ProbeResult
from btforensics.mutants.catalogue import ConstantWeights


def _run(market: Market, **cfg: object) -> RunRecord:
    return make_backtest(ZMeanReversion(), ExecutionConfig(**cfg))(market)  # type: ignore[arg-type]


STOPS = {"stop_pct": STOPS_CONFIG.stop_pct, "target_pct": STOPS_CONFIG.target_pct}


class _Idle:
    name = "idle"

    def prepare(self, adj_close: Mapping[str, tuple[float, ...]], cfg: ExecutionConfig) -> object:
        return None

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> Mapping[str, float]:
        return {}


def _by_name(results: tuple[ProbeResult, ...]) -> dict[str, ProbeResult]:
    return {p.probe: p for p in results}


@pytest.mark.parametrize("fixture", [fixture_gbm, fixture_rate, fixture_split])
def test_clean_record_passes_every_invariant(fixture: object) -> None:
    market = fixture()  # type: ignore[operator]
    res = _by_name(check_invariants(_run(market), market))
    assert tuple(res) == INVARIANTS
    for name, r in res.items():
        assert r.verdict in ("PASS", "N/A"), (name, r.detail)
        assert r.verdict == "PASS" or name == "L7-income", (name, r.detail)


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
    assert "sharpe" in res["M-recompute"].detail


def test_recompute_matches_the_clean_engine_within_tolerance() -> None:
    """A different route to the same definitions: equal to rounding, not bit for bit."""
    market = fixture_rate()
    rec = _run(market)
    again = recompute_metrics(rec, market)
    for key in ("total_return", "cagr", "sharpe", "max_drawdown", "ann_factor"):
        assert math.isclose(again[key], rec.metrics[key], rel_tol=1e-9, abs_tol=1e-12), key


NAN, INF = math.nan, math.inf


@pytest.mark.parametrize(
    ("equity", "want"),
    [
        # returns 0.01, -2/101, 3/99, 0: mean 0.00512526, population sd 0.0180640
        ([101.0, 99.0, 102.0, 102.0], (0.02, 1.02**63 - 1, 4.503893214633518, 2 / 101)),
        ([101.0, -5.0], (-1.05, -1.0, -15.57484890096279, 1 + 5 / 101)),  # total loss
        ([101.0, NAN, 102.0], (0.02, 1.02**84 - 1, NAN, 0.0)),  # NaN rows hold no drawdown
        ([101.0, INF, 102.0], (0.02, 1.02**84 - 1, NAN, 1.0)),
        ([101.0, INF], (INF, INF, NAN, 0.0)),
    ],
)
def test_recompute_by_hand(equity: list[float], want: tuple[float, float, float, float]) -> None:
    """Equity after 100 of initial cash, daily dates, no rate: the four path metrics."""
    market = fixture_gbm()
    rows = tuple(LedgerRow(i, 0.0, (), e) for i, e in enumerate(equity))
    rec = dataclasses.replace(_run(market), ledger=rows, initial_cash=100.0)
    got = recompute_metrics(rec, market)
    keys = ("total_return", "cagr", "sharpe", "max_drawdown")
    for key, value in zip(keys, want, strict=True):
        if math.isfinite(value):
            assert math.isclose(got[key], value, rel_tol=1e-12, abs_tol=1e-15), key
        else:
            assert got[key].hex() == value.hex(), key
    assert got["ann_factor"] == 252.0


def test_flat_equity_leaves_sharpe_undefined_and_no_drawdown() -> None:
    market = fixture_gbm()
    rows = tuple(LedgerRow(i, 0.0, (), 100.0) for i in range(3))
    rec = dataclasses.replace(_run(market), ledger=rows, initial_cash=100.0)
    got = recompute_metrics(rec, market)
    assert "sharpe" not in got
    assert (got["total_return"], got["cagr"], got["max_drawdown"]) == (0.0, 0.0, 0.0)


def test_a_strategy_that_never_trades_passes_recompute_on_a_rate() -> None:
    """All-cash equity compounds at the rate: excess returns are rounding noise, whose
    Sharpe ratio the engine reports but the certifier does not compare."""
    market = fixture_rate()
    rec = make_backtest(_Idle(), ExecutionConfig())(market)
    assert not rec.fills
    res = _by_name(check_invariants(rec, market))["M-recompute"]
    assert res.verdict == "PASS", res.detail
    assert res.live == 4 and "sharpe not compared" in res.detail


def test_nothing_to_check_is_no_evidence() -> None:
    market = fixture_gbm()
    rec = _run(market)
    empty = dataclasses.replace(rec, fills=(), ledger=(), dividends=(), interest=())
    res = _by_name(check_invariants(empty, market))
    for name in INVARIANTS:
        want = "N/A" if name in ("L2-fees", "L7-income") else "NO-EVIDENCE"
        assert res[name].verdict == want, name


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


# ---------------------------------------------------------------- declared fill rules


def _redeclare(rec: RunRecord, **fields: object) -> RunRecord:
    return dataclasses.replace(
        rec,
        fills=tuple(dataclasses.replace(f, **fields) for f in rec.fills),  # type: ignore[arg-type]
    )


def test_fill_rule_table_is_the_certifiers_own() -> None:
    table = dict(FILL_RULES)
    assert table == {
        "open": (OPEN_MIN, frozenset({"open"})),
        "close": (CLOSE_MIN, frozenset({"close"})),
        "stop": (OPEN_MIN, frozenset({"open", "high", "low"})),
        "target": (OPEN_MIN, frozenset({"open", "high", "low"})),
    }


def test_engine_fills_match_the_table_on_every_fill_rule() -> None:
    market = fixture_stops()
    rules: set[str] = set()
    for cfg in ({}, {"fill_timing": "same_close"}, STOPS, {"target_pct": 0.02}):
        rec = _run(market, **cfg)
        res = _by_name(check_invariants(rec, market))["D-declared"]
        assert res.verdict == "PASS" and res.live == len(rec.fills), (cfg, res.detail)
        rules |= {f.rule for f in rec.fills}
    assert rules == set(FILL_RULES)


@pytest.mark.parametrize(
    "fields",
    [
        {"inputs": ("open", "volume")},  # claims to read volume, which prints at the close
        {"inputs": ()},  # claims to read nothing
        {"exec_time": (999, 555)},  # stamped on another bar
        {"rule": "vwap"},  # a rule the certifier has no entry for
    ],
)
def test_a_fill_that_misdeclares_itself_fails_d_declared(fields: dict[str, object]) -> None:
    market = fixture_gbm()
    rec = _redeclare(_run(market), **fields)
    res = _by_name(check_invariants(rec, market))["D-declared"]
    assert res.verdict == "FAIL" and res.detected == len(rec.fills), res.detail
    assert res.first_bar == rec.fills[0].bar


def test_a_late_stamp_on_the_same_bar_fails_d_declared() -> None:
    market = fixture_gbm()
    rec = _run(market)
    late = dataclasses.replace(
        rec, fills=tuple(dataclasses.replace(f, exec_time=(f.bar, CLOSE_MIN)) for f in rec.fills)
    )
    res = _by_name(check_invariants(late, market))["D-declared"]
    assert res.verdict == "FAIL" and "open" in res.detail


def test_an_order_relabelled_as_a_stop_fails_d_declared() -> None:
    """Only a stop or target that closes the whole position needs no decision behind it.

    Relabelling ordinary open fills as stops (with the stop's inputs) would otherwise use
    the intrabar exemption to read high and low with nothing declared.
    """
    market = fixture_gbm()
    rec = _run(market)
    stop_inputs = tuple(sorted(FILL_RULES["stop"][1]))
    relabelled = dataclasses.replace(
        rec,
        decisions=(),
        fills=tuple(dataclasses.replace(f, rule="stop", inputs=stop_inputs) for f in rec.fills),
    )
    res = _by_name(check_invariants(relabelled, market))["D-declared"]
    assert res.verdict == "FAIL" and "no decision" in res.detail, res.detail
    assert res.detected >= sum(1 for f in rec.fills if f.side == 1)


def test_d_declared_fails_when_open_or_close_fill_lacks_prior_decision() -> None:
    market = fixture_gbm()
    for cfg in ({}, {"fill_timing": "same_close"}):
        rec = _run(market, **cfg)
        no_dec = dataclasses.replace(rec, decisions=())
        res = _by_name(check_invariants(no_dec, market))["D-declared"]
        assert res.verdict == "FAIL" and res.detected == len(rec.fills), res.detail
        assert "no decision" in res.detail
        late_dec = dataclasses.replace(
            rec,
            decisions=tuple(
                dataclasses.replace(d, exec_time=(d.bar + 1000, CLOSE_MIN)) for d in rec.decisions
            ),
        )
        res_late = _by_name(check_invariants(late_dec, market))["D-declared"]
        assert res_late.verdict == "FAIL" and res_late.detected == len(rec.fills), res_late.detail


def test_equity_invariant_detects_mark_at_high_and_out_of_range_bar() -> None:
    market = fixture_gbm()
    rec = _run(market, mark_at="high")
    res = _by_name(check_invariants(rec, market))
    assert res["L-equity"].verdict == "FAIL"
    assert res["L-equity"].first_bar is not None
    assert {n for n, r in res.items() if r.verdict == "FAIL"} == {"L-equity"}
    bad_row = dataclasses.replace(rec.ledger[0], bar=len(market) + 5)
    bad = dataclasses.replace(rec, ledger=(bad_row,))
    assert _by_name(check_invariants(bad, market))["L-equity"].verdict == "FAIL"


def test_recompute_accepts_ddof1_sharpe_and_initial_cash_drawdown_peak() -> None:
    market = fixture_gbm()
    rec = _run(market, sharpe_ddof=1)
    assert not math.isclose(
        rec.metrics["sharpe"], recompute_metrics(rec, market)["sharpe"], rel_tol=0, abs_tol=1e-6
    )
    assert _by_name(check_invariants(rec, market))["M-recompute"].verdict == "PASS"

    rows = tuple(LedgerRow(i, e, (), e) for i, e in enumerate([80.0, 85.0, 90.0, 95.0]))
    base = dataclasses.replace(_run(market), ledger=rows, initial_cash=100.0)
    again = recompute_metrics(base, market)
    assert again["max_drawdown"] == 0.0
    m_cash = dataclasses.replace(
        base.metrics,
        total_return=again["total_return"],
        cagr=again["cagr"],
        sharpe=again["sharpe"],
        max_drawdown=0.2,
        ann_factor=again["ann_factor"],
    )
    ok = dataclasses.replace(base, metrics=m_cash)
    assert _by_name(check_invariants(ok, market))["M-recompute"].verdict == "PASS"
    wrong = dataclasses.replace(base, metrics=dataclasses.replace(m_cash, max_drawdown=0.1))
    res_wrong = _by_name(check_invariants(wrong, market))["M-recompute"]
    assert res_wrong.verdict == "FAIL" and "max_drawdown" in res_wrong.detail


# ---------------------------------------------------------------- fees, slippage and income


def _verdict(rec: RunRecord, market: Market, name: str) -> ProbeResult:
    return _by_name(check_invariants(rec, market))[name]


def test_fee_lines_must_sum_to_the_fee_charged() -> None:
    market = fixture_gbm()
    rec = _run(market)
    k = 3
    short = dataclasses.replace(rec.fills[k], fees=rec.fills[k].fees[1:-1])
    broken = dataclasses.replace(rec, fills=(*rec.fills[:k], short, *rec.fills[k + 1 :]))
    res = _verdict(broken, market, "L2-fees")
    assert res.verdict == "FAIL" and res.detected == 1 and "lines sum to" in res.detail
    clean = _verdict(rec, market, "L2-fees")
    assert clean.verdict == "PASS" and "fee levels not verified" in clean.detail


def test_fees_without_lines_or_a_schedule_are_not_applicable() -> None:
    market = fixture_gbm()
    rec = make_backtest(ZMeanReversion(), costs=FlatBps(0.0))(market)
    res = _verdict(rec, market, "L2-fees")
    assert res.verdict == "N/A" and "not verified" in res.detail


def test_a_negative_fee_fails_with_or_without_a_schedule() -> None:
    market = fixture_gbm()
    rec = _run(market)
    rebate = dataclasses.replace(rec.fills[0], fees=(), fee_total=-5.0)
    broken = dataclasses.replace(rec, fills=(rebate, *rec.fills[1:]))
    assert _verdict(broken, market, "L2-fees").verdict == "FAIL"


def test_the_schedule_is_a_floor_not_an_exact_match() -> None:
    market = fixture_gbm()

    def against(costs: CostModel) -> ProbeResult:
        rec = make_backtest(ZMeanReversion(), costs=costs)(market)
        return _by_name(check_invariants(rec, market, IndiaDelivery()))["L2-fees"]

    assert against(IndiaDelivery()).verdict == "PASS"
    assert against(IndiaDelivery(brokerage_per_order=Decimal(20))).verdict == "PASS"
    under = against(BrokerageOnly(Decimal(20)))
    assert under.verdict == "FAIL" and "the schedule asks" in under.detail


def test_declared_slippage_must_be_paid_and_paying_more_is_fine() -> None:
    market = fixture_gbm()
    rec = _run(market, slippage_bps=5.0)
    assert _verdict(dataclasses.replace(rec, slippage_bps=6.0), market, "L6-adverse").detected == (
        len(rec.fills)
    )
    assert _verdict(dataclasses.replace(rec, slippage_bps=4.0), market, "L6-adverse").verdict == (
        "PASS"
    )


def test_an_open_fill_referenced_to_yesterdays_close_breaks_range() -> None:
    """A stale price is usually still inside the bar, so the range alone would miss it."""
    market = fixture_gbm()
    rec = _run(market)
    inside = 0
    for k, f in enumerate(rec.fills):
        bars = market.bars_of(f.symbol)
        stale = bars.close[f.bar - 1]
        if not bars.low[f.bar] < stale < bars.high[f.bar]:
            continue
        inside += 1
        moved = dataclasses.replace(f, ref_price=stale, price=stale)
        res = _verdict(
            dataclasses.replace(rec, fills=(*rec.fills[:k], moved, *rec.fills[k + 1 :])),
            market,
            "L4-range",
        )
        assert res.verdict == "FAIL" and res.detected == 1 and "printed" in res.detail
        if inside == 3:
            return
    raise AssertionError("no stale price fell inside its bar")


def test_income_is_checked_against_the_market_not_the_record() -> None:
    market = fixture_split()
    rec = make_backtest(ConstantWeights())(market)
    assert rec.dividends
    clean = _verdict(rec, market, "L7-income")
    assert clean.verdict == "PASS" and clean.live == 1
    (bar, sym, amount), *rest = rec.dividends
    assert not rest
    for wrong in (((bar, sym, 2 * amount),), (), ((bar, sym, amount), (bar + 1, sym, amount))):
        res = _verdict(dataclasses.replace(rec, dividends=wrong), market, "L7-income")
        assert res.verdict == "FAIL" and "dividend credited" in res.detail, wrong


def test_interest_has_a_ceiling_and_needs_a_published_rate() -> None:
    market = fixture_rate()
    rec = _run(market)
    assert rec.interest and _verdict(rec, market, "L7-income").verdict == "PASS"
    lower = dataclasses.replace(rec, interest=tuple((b, a * 252 / 365) for b, a in rec.interest))
    assert _verdict(lower, market, "L7-income").verdict == "PASS"
    double = dataclasses.replace(rec, interest=tuple((b, a * 2) for b, a in rec.interest))
    res = _verdict(double, market, "L7-income")
    assert res.verdict == "FAIL" and "the published rate allows" in res.detail
    no_rate = _verdict(rec, fixture_gbm(), "L7-income")
    assert no_rate.detected == len(rec.interest) and "no published rate" in no_rate.detail


# ---------------------------------------------------------------- fills follow decisions


@pytest.mark.parametrize("weight", [0.0, 0.2, 1.0])
def test_constant_dummy_decisions_do_not_explain_real_fills(weight: float) -> None:
    market = fixture_gbm()
    for timing in ("same_close", "next_open"):
        rec = _run(market, fill_timing=timing)
        dummy = dataclasses.replace(
            rec, decisions=tuple(dataclasses.replace(d, weight=weight) for d in rec.decisions)
        )
        res = _verdict(dummy, market, "D-declared")
        assert res.verdict == "FAIL" and "the decision in force" in res.detail, (timing, weight)
        assert _verdict(rec, market, "D-declared").verdict == "PASS"


def test_a_non_finite_decision_weight_explains_no_fill() -> None:
    market = fixture_gbm()
    rec = _run(market)
    broken = dataclasses.replace(
        rec, decisions=tuple(dataclasses.replace(d, weight=NAN) for d in rec.decisions)
    )
    assert _verdict(broken, market, "D-declared").detected == len(rec.fills)


def test_decision_targets_follow_a_split() -> None:
    """On the ex-date the held count jumps 1:5 and the previous close is on the old scale."""
    market = fixture_split()
    rec = make_backtest(ConstantWeights())(market)
    assert any(f.bar == 150 and f.symbol == "AAA" for f in rec.fills)
    assert _verdict(rec, market, "D-declared").verdict == "PASS"
