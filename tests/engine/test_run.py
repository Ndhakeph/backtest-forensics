"""The event loop: fills, ledger, stops, actions, cash yield, metrics and every config toggle."""

from __future__ import annotations

import dataclasses
import math
import statistics
from collections.abc import Callable, Mapping
from datetime import date, timedelta
from decimal import Decimal

import pytest

from btforensics.costs import FeeLine, FlatBps
from btforensics.data import AuxSeries, Bars, CorporateAction, Market
from btforensics.engine import (
    REFERENCE,
    ExecutionConfig,
    RunRecord,
    ZMeanReversion,
    make_backtest,
)
from btforensics.engine.fixtures import (
    STOPS_CONFIG,
    fixture_gbm,
    fixture_rate,
    fixture_regime,
    fixture_split,
    fixture_stops,
    stops_gap,
)

SLIP = 1.0 + 5.0 / 1e4
SLIP_DOWN = 1.0 - 5.0 / 1e4


# ---------------------------------------------------------------- helpers


@dataclasses.dataclass(frozen=True)
class Fixed:
    """A test strategy whose target weights are a function of the bar only."""

    weights: Callable[[int], Mapping[str, float]]
    name: str = "fixed"

    def prepare(self, adj_close: Mapping[str, tuple[float, ...]], cfg: ExecutionConfig) -> object:
        return None

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> Mapping[str, float]:
        w = self.weights(t)
        return {s: w.get(s, 0.0) for s in symbols}


def always(**w: float) -> Fixed:
    return Fixed(lambda t: w)


def _bars(
    opens: list[float],
    closes: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    volume: float | list[float] = 1e6,
) -> Bars:
    cl = closes if closes is not None else opens
    hi = highs if highs is not None else [max(o, c) * 1.01 for o, c in zip(opens, cl, strict=True)]
    lo = lows if lows is not None else [min(o, c) * 0.99 for o, c in zip(opens, cl, strict=True)]
    vol = volume if isinstance(volume, list) else [volume] * len(opens)
    return Bars(tuple(opens), tuple(hi), tuple(lo), tuple(cl), tuple(vol))


def _market(
    bars: dict[str, Bars],
    actions: tuple[CorporateAction, ...] = (),
    aux: tuple[AuxSeries, ...] = (),
) -> Market:
    n = len(next(iter(bars.values())).open)
    dates = tuple(date(2021, 1, 4) + timedelta(days=i) for i in range(n))
    return Market(dates, tuple(bars), tuple(bars.values()), actions, aux)


def _ramp(n: int, start: float = 100.0, step: float = 1.0) -> list[float]:
    return [start + step * i for i in range(n)]


def _run(market: Market, strategy: object = None, **cfg: object) -> RunRecord:
    strat = strategy if strategy is not None else ZMeanReversion()
    return make_backtest(strat, ExecutionConfig(**cfg))(market)  # type: ignore[arg-type]


def _cash_from_flows(rec: RunRecord, upto: int, with_fees: bool = True) -> float:
    cash = rec.initial_cash
    for f in rec.fills:
        if f.bar <= upto:
            fee = f.fee_total if with_fees else 0.0
            cash += f.qty * f.price - fee if f.side == -1 else -(f.qty * f.price + fee)
    cash += sum(c for b, _, c in rec.dividends if b <= upto)
    cash += sum(c for b, c in rec.interest if b <= upto)
    return cash


def _positions_from_fills(rec: RunRecord, upto: int) -> dict[str, int]:
    pos: dict[str, int] = {}
    for f in rec.fills:
        if f.bar <= upto:
            pos[f.symbol] = pos.get(f.symbol, 0) + f.side * f.qty
    return {s: q for s, q in pos.items() if q}


# ---------------------------------------------------------------- the plan's tests


@pytest.mark.parametrize("fixture", [fixture_gbm, fixture_regime, fixture_split, fixture_rate])
def test_clean_run_conserves_cash_identity(fixture: Callable[[], Market]) -> None:
    rec = make_backtest(ZMeanReversion())(fixture())
    assert rec.fills, "the reference strategy must trade on every fixture"
    for row in rec.ledger:
        assert math.isclose(row.cash, _cash_from_flows(rec, row.bar), rel_tol=0, abs_tol=1e-6)
        assert row.cash >= 0.0
    if fixture is fixture_rate:
        assert rec.interest


def test_next_open_fill_uses_open_of_next_bar() -> None:
    m = _market({"AAA": _bars(_ramp(30))})
    rec = _run(m, always(AAA=0.5))
    first = rec.fills[0]
    bars = m.bars_of("AAA")
    assert (first.bar, first.symbol, first.side, first.rule) == (1, "AAA", 1, "open")
    assert first.ref_price == bars.open[1]
    assert first.price == bars.open[1] * SLIP
    assert first.qty == math.floor(0.5 * 1_000_000.0 / bars.open[1])
    assert first.exec_time == (1, 555)
    assert first.inputs == ("open",)
    assert first.fee_total == float(sum(f.amount for f in first.fees))
    assert rec.decisions[0].exec_time == (1, 555)


def test_gap_through_stop_fills_at_open() -> None:
    b, sym = stops_gap()
    m = fixture_stops()
    bars = m.bars_of(sym)
    assert bars.open[b] == bars.high[b] == 0.90 * bars.close[b - 1]
    rec = make_backtest(ZMeanReversion(), STOPS_CONFIG)(m)
    stops = [f for f in rec.fills if f.bar == b and f.symbol == sym and f.rule == "stop"]
    assert len(stops) == 1
    stop = stops[0]
    assert stop.ref_price == bars.open[b]
    assert stop.price == bars.open[b] * SLIP_DOWN
    assert (stop.side, stop.exec_time, stop.inputs) == (-1, (b, 555), ("open", "high", "low"))
    assert dict(rec.ledger[b].positions).get(sym, 0) == 0


def test_gap_stop_exits_before_any_buy_of_that_symbol() -> None:
    """A stop resting through a gap fills at the open before new orders: no top-up first."""
    b, sym = stops_gap()
    rec = make_backtest(ZMeanReversion(), STOPS_CONFIG)(fixture_stops())
    at_gap = [(f.rule, f.side) for f in rec.fills if f.bar == b and f.symbol == sym]
    assert at_gap == [("stop", -1)]


def test_gap_stop_blocks_reentry_at_the_same_open_only() -> None:
    rec = _run(_stop_market(100.5, 85.0, open10=90.0), always(AAA=0.5), stop_pct=0.03)
    assert [(f.rule, f.side) for f in rec.fills if f.bar == 10] == [("stop", -1)]
    assert [(f.rule, f.side) for f in rec.fills if f.bar == 11] == [("open", 1)]


def test_intrabar_stop_still_follows_the_open_rebalance() -> None:
    """Without a gap the open trades first; the stop prints later in the day."""
    weights = Fixed(lambda t: {"AAA": 0.5} if t < 9 else {"AAA": 0.25})
    rec = _run(_stop_market(100.5, 90.0), weights, stop_pct=0.03)
    on10 = [(f.rule, f.side) for f in rec.fills if f.bar == 10]
    assert on10 == [("open", -1), ("stop", -1)]


def test_at_stop_fills_outside_the_bar_on_a_gap() -> None:
    b, sym = stops_gap()
    m = fixture_stops()
    cfg = dataclasses.replace(STOPS_CONFIG, stop_fill="at_stop")
    rec = make_backtest(ZMeanReversion(), cfg)(m)
    stop = next(f for f in rec.fills if f.bar == b and f.symbol == sym and f.rule == "stop")
    assert stop.ref_price > m.bars_of(sym).open[b]
    assert stop.price > m.bars_of(sym).high[b]


def test_zero_volume_history_gives_no_fill() -> None:
    m = _market({"AAA": _bars(_ramp(30), volume=0.0)})
    rec = _run(m, always(AAA=0.5))
    assert rec.fills == ()
    assert all(row.cash == 1_000_000.0 for row in rec.ledger)


def test_first_bar_has_no_trailing_volume_so_same_open_cannot_fill() -> None:
    m = _market({"AAA": _bars(_ramp(5))})
    rec = _run(m, always(AAA=0.5), fill_timing="same_open")
    assert rec.fills[0].bar == 1


def test_dividend_credited_on_ex_date() -> None:
    div = CorporateAction("AAA", "dividend", ex_index=10, announce_index=5, value=2.0)
    m = _market({"AAA": _bars(_ramp(20))}, actions=(div,))
    rec = _run(m, always(AAA=0.5))
    held = dict(rec.ledger[9].positions)["AAA"]
    assert rec.dividends == ((10, "AAA", held * 2.0),)
    for row in rec.ledger:
        assert math.isclose(row.cash, _cash_from_flows(rec, row.bar), abs_tol=1e-6)


def test_config_defaults_are_the_reference() -> None:
    rec = make_backtest(ZMeanReversion())(fixture_gbm())
    ref = make_backtest(ZMeanReversion(), REFERENCE)(fixture_gbm())
    assert rec == ref
    assert (rec.initial_cash, rec.leverage_allowed, rec.slippage_bps) == (1e6, False, 5.0)


def test_run_is_bit_identical_on_repeat() -> None:
    m = fixture_rate()
    assert make_backtest(ZMeanReversion())(m) == make_backtest(ZMeanReversion())(m)


CORRUPTIONS: dict[str, Callable[[float], float]] = {
    "nan": lambda x: math.nan,
    "zero": lambda x: 0.0,
    "x100": lambda x: x * 100.0,
    "inf": lambda x: math.inf,
    "neg": lambda x: -x,
}

STRESS_CONFIGS = [
    REFERENCE,
    ExecutionConfig(fill_timing="same_open", fill_price="bar_best"),
    ExecutionConfig(fill_timing="same_close", stop_pct=0.03, target_pct=0.06),
    ExecutionConfig(adjustment="full_sample_back", fill_series="adjusted", rf_from="auction_date"),
    ExecutionConfig(zscore="full_sample", cap_volume="same_bar", size_with_costs=False),
    ExecutionConfig(position_from_ordered_qty=True, clamp_cash_at_zero=True, signal_shift=-1),
]


@pytest.mark.parametrize("mode", sorted(CORRUPTIONS))
def test_nan_suffix_does_not_raise_before_suffix(mode: str) -> None:
    from btforensics.data.synthetic import with_step_rate

    base = with_step_rate(fixture_split(), levels=((0, 0.065), (100, 0.07)))
    cut = 160
    fn = CORRUPTIONS[mode]
    changes = {
        ("bar", s, f, i): fn(getattr(base.bars_of(s), f)[i])
        for s in base.symbols
        for f in ("open", "high", "low", "close", "volume")
        for i in range(cut + 1, len(base))
    }
    bad = base.with_values(changes)
    for cfg in STRESS_CONFIGS:
        clean = make_backtest(ZMeanReversion(), cfg)(base)
        rec = make_backtest(ZMeanReversion(), cfg)(bad)  # must not raise
        if cfg in (REFERENCE, STRESS_CONFIGS[2]):
            assert [d for d in rec.decisions if d.bar <= cut] == [
                d for d in clean.decisions if d.bar <= cut
            ]
            assert [f for f in rec.fills if f.bar <= cut] == [
                f for f in clean.fills if f.bar <= cut
            ]
            assert rec.ledger[: cut + 1] == clean.ledger[: cut + 1]


# ---------------------------------------------------------------- defect toggles and cash yield


def test_l4_config_keeps_cash_nonnegative_but_breaks_identity() -> None:
    rec = make_backtest(
        ZMeanReversion(), ExecutionConfig(size_with_costs=False, clamp_cash_at_zero=True)
    )(fixture_gbm())
    assert all(row.cash >= 0.0 for row in rec.ledger)
    gaps = [abs(row.cash - _cash_from_flows(rec, row.bar)) for row in rec.ledger]
    assert max(gaps) > 1.0


def test_l3_sizing_without_costs_goes_negative() -> None:
    rec = make_backtest(ZMeanReversion(), ExecutionConfig(size_with_costs=False))(fixture_gbm())
    assert min(row.cash for row in rec.ledger) < 0.0
    for row in rec.ledger:
        assert math.isclose(row.cash, _cash_from_flows(rec, row.bar), abs_tol=1e-6)


def test_cash_yield_uses_published_rate_only() -> None:
    m = fixture_rate()
    idle = always()
    rec = _run(m, idle)
    cash = [row.cash for row in rec.ledger]
    assert cash[0] == 1_000_000.0  # bar 0's rate is published after the close of bar 0
    assert rec.interest[0][0] == 1
    assert math.isclose(cash[60] / cash[59], 1 + 0.065 / 252.0, rel_tol=1e-14)
    assert math.isclose(cash[61] / cash[60], 1 + 0.070 / 252.0, rel_tol=1e-14)
    leaky = _run(m, idle, rf_from="auction_date")
    lcash = [row.cash for row in leaky.ledger]
    assert math.isclose(lcash[60] / lcash[59], 1 + 0.070 / 252.0, rel_tol=1e-14)
    assert math.isclose(lcash[0], 1_000_000.0 * (1 + 0.065 / 252.0), rel_tol=1e-14)
    off = _run(m, idle, cash_yield=False)
    assert off.interest == ()
    assert all(row.cash == 1_000_000.0 for row in off.ledger)


def test_x5_same_bar_cap_reads_volume_t() -> None:
    vol = [1e6] * 12
    vol[5] = 10.0
    m = _market({"AAA": _bars(_ramp(12), volume=vol)})
    late = Fixed(lambda t: {"AAA": 0.5} if t >= 4 else {})
    trailing = _run(m, late)
    same = _run(m, late, cap_volume="same_bar")
    assert trailing.fills[0].bar == 5 and trailing.fills[0].qty > 1000
    assert same.fills[0].bar == 5 and same.fills[0].qty == 1


def test_record_is_hashable_and_comparable() -> None:
    m = fixture_split()
    a = make_backtest(ZMeanReversion())(m)
    b = make_backtest(ZMeanReversion())(m)
    assert a == b
    assert hash(a) == hash(b)
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.initial_cash = 0.0  # type: ignore[misc]
    assert isinstance(a.ledger, tuple) and isinstance(a.fills, tuple)
    assert set(a.metrics) == {"total_return", "cagr", "sharpe", "max_drawdown", "ann_factor"}
    assert a.metrics["ann_factor"] == 252.0
    with pytest.raises(KeyError):
        a.metrics["sortino"]


# ---------------------------------------------------------------- timing modes


def test_every_mode_records_one_decision_per_symbol_per_bar() -> None:
    m = fixture_gbm()
    for timing, exec_min, offset in (
        ("next_open", 555, 1),
        ("same_open", 555, 0),
        ("same_close", 930, 0),
    ):
        rec = _run(m, fill_timing=timing)
        assert len(rec.decisions) == len(m) * len(m.symbols)
        assert all(d.exec_time == (d.bar + offset, exec_min) for d in rec.decisions)


def test_last_decision_is_recorded_but_never_executed() -> None:
    m = _market({"AAA": _bars(_ramp(6))})
    rec = _run(m, Fixed(lambda t: {"AAA": 0.5} if t == 5 else {}))
    assert rec.decisions[-1].weight == 0.5
    assert rec.fills == ()


def test_same_open_executes_the_same_bar_at_open() -> None:
    m = _market({"AAA": _bars(_ramp(6))})
    rec = _run(m, Fixed(lambda t: {"AAA": 0.5} if t >= 2 else {}), fill_timing="same_open")
    first = rec.fills[0]
    assert (first.bar, first.rule, first.exec_time, first.ref_price) == (2, "open", (2, 555), 102.0)


def test_same_close_executes_at_close() -> None:
    m = _market({"AAA": _bars(_ramp(6), closes=_ramp(6, 100.5))})
    rec = _run(m, Fixed(lambda t: {"AAA": 0.5} if t >= 2 else {}), fill_timing="same_close")
    first = rec.fills[0]
    assert (first.bar, first.rule, first.exec_time, first.inputs) == (
        2,
        "close",
        (2, 930),
        ("close",),
    )
    assert first.ref_price == 102.5
    assert first.price == 102.5 * SLIP


def test_sells_execute_before_buys_and_rebalance_to_target() -> None:
    m = _market({"AAA": _bars(_ramp(8)), "BBB": _bars(_ramp(8, 50.0))})
    rec = _run(m, Fixed(lambda t: {"AAA": 0.9} if t < 3 else {"BBB": 0.9}))
    bar4 = [f for f in rec.fills if f.bar == 4]
    assert [(f.symbol, f.side) for f in bar4] == [("AAA", -1), ("BBB", 1)]
    assert dict(rec.ledger[4].positions) == {"BBB": bar4[1].qty}
    assert _positions_from_fills(rec, 7) == dict(rec.ledger[7].positions)


# ---------------------------------------------------------------- stops and targets


def _stop_market(highs10: float, lows10: float, open10: float = 100.0) -> Market:
    n = 14
    opens = [100.0] * n
    closes = [100.0] * n
    highs = [100.5] * n
    lows = [99.5] * n
    opens[10] = open10
    highs[10] = max(highs10, open10)
    lows[10] = min(lows10, open10)
    return _market({"AAA": _bars(opens, closes, highs, lows)})


def _entry(rec: RunRecord) -> float:
    return rec.fills[0].price


def test_stop_wins_when_both_levels_are_touched() -> None:
    rec = _run(_stop_market(110.0, 90.0), always(AAA=0.5), stop_pct=0.03, target_pct=0.06)
    exits = [f for f in rec.fills if f.rule in ("stop", "target")]
    assert [(f.bar, f.rule) for f in exits] == [(10, "stop")]
    assert exits[0].ref_price == _entry(rec) * (1 - 0.03)


def test_target_fills_at_level_inside_the_bar() -> None:
    rec = _run(_stop_market(110.0, 99.0), always(AAA=0.5), stop_pct=0.03, target_pct=0.06)
    exit_ = next(f for f in rec.fills if f.rule == "target")
    assert exit_.ref_price == _entry(rec) * (1 + 0.06)
    assert exit_.price == exit_.ref_price * SLIP_DOWN


def test_target_gap_fills_at_open() -> None:
    rec = _run(_stop_market(120.0, 99.0, open10=115.0), always(AAA=0.5), target_pct=0.06)
    exit_ = next(f for f in rec.fills if f.rule == "target")
    assert (exit_.bar, exit_.ref_price) == (10, 115.0)


def test_stop_only_inside_the_bar_fills_at_level() -> None:
    rec = _run(_stop_market(100.5, 90.0), always(AAA=0.5), stop_pct=0.03)
    exit_ = next(f for f in rec.fills if f.rule == "stop")
    assert exit_.ref_price == _entry(rec) * (1 - 0.03)


def test_stopped_position_reenters_on_a_later_bar_only() -> None:
    rec = _run(_stop_market(100.5, 90.0), always(AAA=0.5), fill_timing="same_close", stop_pct=0.03)
    on10 = [(f.rule, f.side) for f in rec.fills if f.bar == 10]
    assert on10 == [("stop", -1)]
    assert [(f.rule, f.side) for f in rec.fills if f.bar == 11] == [("close", 1)]


def test_position_entered_this_bar_is_not_checked_this_bar() -> None:
    m = _stop_market(100.5, 90.0)
    rec = _run(m, Fixed(lambda t: {"AAA": 0.5} if t >= 9 else {}), stop_pct=0.03)
    assert [f.rule for f in rec.fills if f.bar == 10] == ["open"]


def test_split_scales_held_shares_and_stop_entry() -> None:
    n = 20
    opens = [100.0] * 10 + [50.0] * 10
    split = CorporateAction("AAA", "split", ex_index=10, announce_index=5, value=2.0)
    m = _market({"AAA": _bars(opens)}, actions=(split,))
    rec = _run(m, always(AAA=0.5), stop_pct=0.03)
    held9 = dict(rec.ledger[9].positions)["AAA"]
    held10 = dict(rec.ledger[10].positions)["AAA"]
    assert abs(held10 - 2 * held9) <= 2
    assert not [f for f in rec.fills if f.rule == "stop"]
    assert rec.ledger[10].equity > 0.99 * rec.ledger[9].equity
    assert len(rec.ledger) == n


# ---------------------------------------------------------------- the defect toggles


def test_slippage_is_adverse_and_sign_bug_flips_sells() -> None:
    m = fixture_gbm()
    clean = _run(m)
    assert all(
        f.price >= f.ref_price if f.side == 1 else f.price <= f.ref_price for f in clean.fills
    )
    bug = _run(m, slippage_sign_bug=True)
    sells = [f for f in bug.fills if f.side == -1]
    assert sells and all(f.price == f.ref_price * SLIP for f in sells)


def test_bar_best_fills_at_low_and_high_with_open_as_reference() -> None:
    m = fixture_gbm()
    rec = _run(m, fill_price="bar_best")
    for f in rec.fills:
        bars = m.bars_of(f.symbol)
        assert f.ref_price == bars.open[f.bar]
        assert f.price == (bars.low[f.bar] if f.side == 1 else bars.high[f.bar])
        assert f.inputs == ("open",)


def test_undebited_fees_are_recorded_but_cash_moves_by_notional_only() -> None:
    rec = _run(fixture_gbm(), debit_fees=False)
    assert any(f.fee_total > 0 for f in rec.fills)
    last = rec.ledger[-1]
    assert math.isclose(last.cash, _cash_from_flows(rec, last.bar, with_fees=False), abs_tol=1e-6)
    assert abs(last.cash - _cash_from_flows(rec, last.bar)) > 1.0


def test_position_from_ordered_qty_diverges_from_fills_when_capped() -> None:
    m = _market({"AAA": _bars(_ramp(10), volume=1000.0)})
    clean = _run(m, always(AAA=0.5))
    assert clean.fills[0].qty == 100
    assert _positions_from_fills(clean, 9) == dict(clean.ledger[9].positions)
    bug = _run(m, always(AAA=0.5), position_from_ordered_qty=True)
    assert bug.fills[0].qty == 100
    assert dict(bug.ledger[1].positions)["AAA"] > 100


def test_x3_fills_on_the_adjusted_open() -> None:
    m = fixture_split()
    bars = m.bars_of("AAA")
    fwd = _run(m, always(AAA=0.3), fill_series="adjusted")
    after = next(f for f in fwd.fills if f.symbol == "AAA" and f.bar > 150)
    assert after.ref_price == bars.open[after.bar] * 5.0
    back = _run(m, always(AAA=0.3), fill_series="adjusted", adjustment="full_sample_back")
    first = back.fills[0]
    assert first.ref_price < bars.open[first.bar]


def test_full_sample_back_changes_pre_announcement_decisions() -> None:
    m = fixture_split()
    clean = _run(m)
    leaky = _run(m, adjustment="full_sample_back")
    before = [(d.symbol, d.weight) for d in clean.decisions if d.bar < 145]
    after = [(d.symbol, d.weight) for d in leaky.decisions if d.bar < 145]
    assert before != after


def test_cost_sizing_steps_down_for_a_non_monotone_cost_model() -> None:
    @dataclasses.dataclass(frozen=True)
    class Cliff:
        threshold: float
        fee: Decimal

        def fees(self, day: date, side: str, notional: float) -> tuple[FeeLine, ...]:
            amount = self.fee if notional < self.threshold else Decimal("0")
            return (FeeLine("brokerage", amount),)

    m = _market({"AAA": _bars([100.0] * 4)})
    one_step = make_backtest(always(AAA=1.0), costs=Cliff(999_999.9, Decimal("10")))(m)
    assert one_step.fills[0].qty == 9994
    stuck = make_backtest(always(AAA=1.0), costs=Cliff(1_000_000.0, Decimal("1000000")))(m)
    assert stuck.fills == ()


def test_custom_costs_and_cash_reach_the_record() -> None:
    m = _market({"AAA": _bars(_ramp(5))})
    rec = make_backtest(always(AAA=0.5), costs=FlatBps(10.0), initial_cash=50_000.0)(m)
    assert rec.initial_cash == 50_000.0
    f = rec.fills[0]
    assert f.fees == FlatBps(10.0).fees(m.dates[f.bar], "buy", f.qty * f.price)


# ---------------------------------------------------------------- metrics


def _expected_metrics(
    rec: RunRecord, rf: list[float], ann: float, excess: bool
) -> dict[str, float]:
    eq = [rec.initial_cash] + [row.equity for row in rec.ledger]
    r = [eq[i] / eq[i - 1] - 1 for i in range(1, len(eq))]
    x = [ri - rfi / ann for ri, rfi in zip(r, rf, strict=True)] if excess else r
    peak, mdd = eq[1], 0.0
    for e in eq[1:]:
        peak = max(peak, e)
        mdd = max(mdd, 1 - e / peak)
    return {
        "total_return": eq[-1] / eq[0] - 1,
        "cagr": (eq[-1] / eq[0]) ** (ann / len(r)) - 1,
        "sharpe": statistics.fmean(x) / statistics.pstdev(x) * math.sqrt(ann),
        "max_drawdown": mdd,
        "ann_factor": ann,
    }


def _published_rf(m: Market) -> list[float]:
    rf = m.aux[0]
    out = []
    for t in range(len(m)):
        known = [i for i in range(t + 1) if rf.known_at[i] <= (t, 930)]
        out.append(rf.values[known[-1]] if known else 0.0)
    return out


@pytest.mark.parametrize(("ann", "excess"), [(252.0, True), (365.0, True), (252.0, False)])
def test_metrics_match_an_independent_recomputation(ann: float, excess: bool) -> None:
    m = fixture_rate()
    rec = _run(m, ann_factor=ann, sharpe_on_excess=excess)
    want = _expected_metrics(rec, _published_rf(m), ann, excess)
    for key, value in want.items():
        assert math.isclose(rec.metrics[key], value, rel_tol=1e-9), key


def test_m2_total_return_sharpe_differs_when_rf_is_nonzero() -> None:
    m = fixture_rate()
    assert _run(m).metrics["sharpe"] != _run(m, sharpe_on_excess=False).metrics["sharpe"]


def test_flat_equity_has_zero_sharpe_and_drawdown() -> None:
    rec = _run(_market({"AAA": _bars(_ramp(5))}), always())
    assert rec.metrics["sharpe"] == 0.0
    assert rec.metrics["max_drawdown"] == 0.0
    assert rec.metrics["total_return"] == 0.0


def test_empty_market_is_rejected_with_value_error() -> None:
    m = _market({"AAA": _bars(_ramp(5))}).truncate(0)
    with pytest.raises(ValueError):
        _run(m)


def test_negative_or_nan_weights_are_rejected() -> None:
    m = _market({"AAA": _bars(_ramp(5))})
    with pytest.raises(ValueError):
        _run(m, always(AAA=-0.1))
    with pytest.raises(ValueError):
        _run(m, always(AAA=math.nan))


def test_truncated_run_equals_prefix_of_full_run() -> None:
    from btforensics.data.synthetic import with_step_rate

    m = with_step_rate(fixture_split(), levels=((0, 0.065), (100, 0.07), (200, 0.06)))
    full = make_backtest(ZMeanReversion(), STOPS_CONFIG)(m)
    for k in (40, 151, 221):
        part = make_backtest(ZMeanReversion(), STOPS_CONFIG)(m.truncate(k))
        assert part.decisions == full.decisions[: k * len(m.symbols)]
        assert part.fills == tuple(f for f in full.fills if f.bar < k)
        assert part.ledger == full.ledger[:k]
        assert part.dividends == tuple(d for d in full.dividends if d[0] < k)
        assert part.interest == tuple(i for i in full.interest if i[0] < k)


@pytest.mark.parametrize("mode", sorted(CORRUPTIONS))
def test_corrupt_rates_and_actions_do_not_raise(mode: str) -> None:
    from btforensics.data.synthetic import with_step_rate

    base = with_step_rate(fixture_split(), levels=((0, 0.065), (100, 0.07)))
    fn = CORRUPTIONS[mode]
    changes = {("aux", "rf", "value", i): fn(base.aux[0].values[i]) for i in range(161, len(base))}
    for k, action in enumerate(base.actions):
        changes[("action", str(k), "value", 0)] = fn(action.value)
    bad = base.with_values(changes)
    for cfg in STRESS_CONFIGS:
        make_backtest(ZMeanReversion(), cfg)(bad)  # must not raise


def test_stop_trigger_close_confirmed_requires_close_below_stop() -> None:
    whipsaw = _stop_market(100.5, 90.0)
    intrabar = _run(whipsaw, always(AAA=0.5), stop_pct=0.03)
    confirmed = _run(whipsaw, always(AAA=0.5), stop_pct=0.03, stop_trigger="close_confirmed")
    assert [f.bar for f in intrabar.fills if f.rule == "stop"] == [10]
    assert [f.bar for f in confirmed.fills if f.rule == "stop"] == []
    closed_below = whipsaw.with_values({("bar", "AAA", "close", 10): 95.0})
    fired = _run(closed_below, always(AAA=0.5), stop_pct=0.03, stop_trigger="close_confirmed")
    assert [f.bar for f in fired.fills if f.rule == "stop"] == [10]


def test_mark_at_high_marks_positions_at_bar_high() -> None:
    m = fixture_gbm()
    clean = _run(m)
    inflated = _run(m, mark_at="high")
    for row in inflated.ledger:
        want = row.cash + sum(q * m.bars_of(s).high[row.bar] for s, q in row.positions)
        assert math.isclose(row.equity, want, rel_tol=1e-12, abs_tol=1e-9)
    assert inflated.metrics["total_return"] != clean.metrics["total_return"]


def test_sharpe_ddof_one_uses_sample_sd_without_changing_book() -> None:
    m = fixture_gbm()
    clean = _run(m)
    sample = _run(m, sharpe_ddof=1)
    assert sample.decisions == clean.decisions
    assert sample.fills == clean.fills
    assert sample.ledger == clean.ledger
    n = len(clean.ledger)
    assert math.isclose(
        sample.metrics["sharpe"],
        clean.metrics["sharpe"] * math.sqrt((n - 1) / n),
        rel_tol=1e-12,
    )


def test_dd_peak_initial_cash_counts_bar_zero_drawdown() -> None:
    bars = _bars(
        opens=[100.0, 50.0, 52.0, 54.0, 56.0],
        closes=[50.0, 52.0, 54.0, 56.0, 58.0],
        highs=[101.0, 53.0, 55.0, 57.0, 59.0],
        lows=[49.0, 49.0, 51.0, 53.0, 55.0],
    )
    m = _market({"AAA": bars})
    first_eq = _run(m, always(AAA=0.5), fill_timing="same_open", cap_volume="same_bar")
    init_cash = _run(
        m, always(AAA=0.5), fill_timing="same_open", cap_volume="same_bar", dd_peak="initial_cash"
    )
    assert first_eq.ledger == init_cash.ledger
    assert first_eq.metrics["max_drawdown"] == 0.0
    want = 1.0 - init_cash.ledger[0].equity / init_cash.initial_cash
    assert want > 0.2
    assert math.isclose(init_cash.metrics["max_drawdown"], want, rel_tol=1e-12)
