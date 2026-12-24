"""Reproductions of the adversarial review of commit 89894a6 (24 Dec 2026).

One section per finding, F-01 to F-10, plus the false alarms found by running the
certifier on Backtesting.py and the misses of the second blind test. Each test asserts the
correct behaviour, so it failed before the fix. The reproductions are written from the
findings' descriptions on this repository's own engine. F-10 is a convention rather than
an error, and its test pins the convention.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from btforensics.costs import FlatBps, IndiaDelivery
from btforensics.data import CLOSE_MIN, OPEN_MIN, AuxSeries, Bars, Market
from btforensics.data.synthetic import gbm
from btforensics.engine import (
    Backtest,
    Decision,
    ExecutionConfig,
    Fill,
    LedgerRow,
    Metrics,
    RunRecord,
    ZMeanReversion,
    make_backtest,
)
from btforensics.engine.fixtures import (
    STOPS_CONFIG,
    fixture_gbm,
    fixture_rate,
    fixture_regime,
    fixture_stops,
)
from btforensics.engine.strategies import RSIReversion
from btforensics.engine.strategy import Series
from btforensics.integrity import certify
from btforensics.integrity.invariants import check_invariants, recompute_metrics
from btforensics.integrity.probes import FILL_RULES, ProbeResult
from btforensics.mutants import catalogue
from btforensics.stats import pbo_cscv

RSI = RSIReversion(30, 60)


def _with_own_metrics(rec: RunRecord, market: Market) -> RunRecord:
    m = recompute_metrics(rec, market)
    sharpe = m.get("sharpe", 0.0)
    metrics = Metrics(m["total_return"], m["cagr"], sharpe, m["max_drawdown"], m["ann_factor"])
    return replace(rec, metrics=metrics)


def _checks(rec: RunRecord, market: Market) -> dict[str, ProbeResult]:
    return {p.probe: p for p in check_invariants(rec, market)}


# ------------------------------------------------------------ F-01: leaks before the first fill


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1])
def test_f01_a_leak_before_the_first_fill_is_caught(seed: int) -> None:
    backtest = make_backtest(catalogue.BurnInFilter())
    market = fixture_regime()
    base = backtest(market)
    first = min(f.bar for f in base.fills)
    # Changing bars 60 on moves decisions made before bar 60: the leak is real.
    edited = market.with_values(
        {
            ("bar", s, f, b): getattr(market.bars_of(s), f)[b] * 3
            for s in market.symbols
            for f in ("open", "high", "low", "close")
            for b in range(60, len(market))
        }
    )
    early = [d.weight for d in base.decisions if d.bar < 59]
    assert first >= 100
    assert early != [d.weight for d in backtest(edited).decisions if d.bar < 59]
    assert certify(backtest, market, seed=seed).verdict == "FAIL"


# ------------------------------------------------------------ F-02: stops lifted by today's high

TRAIL = ExecutionConfig(stop_pct=0.01, stop_trail="same_bar_high")


@pytest.mark.slow
def test_f02_a_stop_lifted_by_the_same_bars_high_is_caught() -> None:
    assert certify(make_backtest(RSI, TRAIL), fixture_gbm(), sweep=40).verdict == "FAIL"


@pytest.mark.slow
@pytest.mark.parametrize("fixture", [fixture_gbm, fixture_stops])
def test_f02_a_trailing_stop_on_earlier_highs_passes(fixture: object) -> None:
    assert callable(fixture)
    cfg = replace(TRAIL, stop_trail="prior_high", target_pct=0.04)
    for order in ("stop_first", "target_first"):
        backtest = make_backtest(RSI, replace(cfg, intrabar=order))
        assert certify(backtest, fixture(), sweep=40).verdict == "PASS"


def test_f02_a_stop_cannot_sell_above_the_open_nor_a_target_below_it() -> None:
    """A level known before the bar fills at the open on a gap, else on the far side of it."""
    market = fixture_gbm()
    rec = make_backtest(RSI, STOPS_CONFIG)(market)
    assert _checks(rec, market)["L4-range"].verdict == "PASS"
    for rule in ("stop", "target"):
        i, f = next((i, f) for i, f in enumerate(rec.fills) if f.rule == rule)
        b = market.bars_of(f.symbol)
        ref = b.high[f.bar] if rule == "stop" else b.low[f.bar]
        assert ref != b.open[f.bar]
        wrong = replace(f, ref_price=ref, price=ref * (1 - rec.slippage_bps / 1e4))
        fills = (*rec.fills[:i], wrong, *rec.fills[i + 1 :])
        got = _checks(replace(rec, fills=fills), market)["L4-range"]
        assert got.verdict == "FAIL" and "open" in got.detail


# ------------------------------------------------------------ F-03, F-04: missing ledger rows


def test_f03_a_ledger_with_gaps_fails() -> None:
    market = fixture_gbm()
    rec = catalogue.sparse_ledger()(market)
    assert rec.metrics.cagr > 5 * recompute_metrics(make_backtest(RSI)(market), market)["cagr"]
    got = _checks(rec, market)
    assert got["M-recompute"].verdict == "PASS"  # consistent with its own wrong ledger
    assert got["L-equity"].verdict == "FAIL"


def test_f03_a_ledger_may_start_when_trading_does_but_not_later() -> None:
    market = fixture_gbm()
    rec = make_backtest(RSI)(market)
    first = min(f.bar for f in rec.fills)

    def starting(bar: int) -> str:
        cut = replace(
            rec,
            ledger=rec.ledger[bar:],
            decisions=tuple(d for d in rec.decisions if d.bar >= first - 1),
        )
        return _checks(cut, market)["L-equity"].verdict

    assert starting(first - 1) == starting(first) == "PASS"
    assert starting(first + 1) == "FAIL"
    short = replace(rec, ledger=rec.ledger[:-1])
    assert _checks(short, market)["L-equity"].verdict == "FAIL"
    twice = replace(rec, ledger=(rec.ledger[0], *rec.ledger))
    assert _checks(twice, market)["L-equity"].verdict == "FAIL"


def test_f04_fills_on_bars_the_ledger_leaves_out_fail_d_declared() -> None:
    market = fixture_gbm()
    got = _checks(catalogue.hidden_fill_bars()(market), market)
    assert got["D-declared"].verdict == "FAIL"
    assert got["L-equity"].verdict == "FAIL"


# ------------------------------------------------------------ F-05: interest credited per symbol


def test_f05_interest_is_capped_per_bar_not_per_credit() -> None:
    market = fixture_rate()
    clean = make_backtest(RSI)(market)
    five = make_backtest(RSI, ExecutionConfig(yield_per_symbol=True))(market)
    assert sum(x for _, x in five.interest) > 4 * sum(x for _, x in clean.interest)
    assert _checks(clean, market)["L7-income"].verdict == "PASS"
    assert _checks(five, market)["L7-income"].verdict == "FAIL"
    # Splitting an honest credit over several lines is fine.
    halves = tuple((b, x / 2) for b, x in clean.interest for _ in range(2))
    assert _checks(replace(clean, interest=halves), market)["L7-income"].verdict == "PASS"


# ------------------------------------------------------------ F-06: overdrawn inside the day


def test_f06_cash_below_zero_inside_the_day_fails_solvency() -> None:
    market = fixture_gbm()
    rec = catalogue.intraday(1.0)(market)
    assert min(row.cash for row in rec.ledger) > 0  # every close looks solvent
    assert _checks(rec, market)["L3-solvency"].verdict == "FAIL"
    allowed = replace(rec, leverage_allowed=True)
    assert _checks(allowed, market)["L3-solvency"].verdict == "N/A"
    assert _checks(catalogue.intraday(0.19)(market), market)["L3-solvency"].verdict == "PASS"


# ------------------------------------------------------------ F-07: close fills with stops


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_f07_close_fills_after_an_intrabar_stop_are_not_a_leak(seed: int) -> None:
    cfg = ExecutionConfig(fill_timing="next_close", stop_pct=0.03, target_pct=0.06)
    cert = certify(make_backtest(RSI, cfg), fixture_gbm(), seed=seed, sweep=40)
    assert cert.verdict == "PASS", cert.failing()


@pytest.mark.slow
def test_f07_a_close_fill_sized_by_its_own_volume_is_still_caught_with_stops() -> None:
    cfg = ExecutionConfig(
        fill_timing="next_close", stop_pct=0.03, target_pct=0.06, cap_volume="same_bar"
    )
    cert = certify(make_backtest(RSI, cfg, initial_cash=5e9), fixture_gbm(), sweep=40)
    assert "F-samebar" in cert.failing()


# ------------------------------------------------------------ F-08: no decision past the last bar


def _bounded(inner: Backtest) -> Backtest:
    def backtest(market: Market) -> RunRecord:
        rec = inner(market)
        kept = tuple(d for d in rec.decisions if d.exec_time[0] < len(market))
        return replace(rec, decisions=kept)

    return backtest


@pytest.mark.slow
def test_f08_an_engine_that_drops_the_unfillable_last_decision_passes() -> None:
    cert = certify(_bounded(make_backtest(RSI)), fixture_gbm(), sweep=40)
    assert cert.verdict == "PASS", cert.failing()


@pytest.mark.slow
def test_f08_the_same_engine_still_fails_when_it_leaks() -> None:
    leaky = make_backtest(ZMeanReversion(), ExecutionConfig(signal_shift=-1))
    assert "F-future" in certify(_bounded(leaky), fixture_gbm(), sweep=40).failing()


# ------------------------------------------------------------ F-09: float noise in statutory fees


@pytest.mark.parametrize(
    ("day", "qty", "price", "line", "due"),
    [
        (date(2019, 6, 3), 25_000, 4.40, "stamp", "11.00"),  # Rs 1,10,000 exactly
        (date(2021, 6, 1), 3_125, 18.40, "stt", "58.00"),  # Rs 57,500 exactly: half goes up
    ],
)
def test_f09_fees_ignore_float_noise_in_the_notional(
    day: date, qty: int, price: float, line: str, due: str
) -> None:
    assert Decimal(str(qty * price)) != qty * Decimal(str(price))  # the noise is there
    fees = {x.name: x.amount for x in IndiaDelivery().fees(day, "buy", qty * price)}
    assert fees[line] == Decimal(due)


def test_f09_every_tick_price_gives_the_exact_fee() -> None:
    """All seven lines on 5-paisa ticks, against the same schedule fed exact notionals."""
    model = IndiaDelivery()
    for day in (date(2019, 6, 3), date(2021, 6, 1)):
        for qty in (125, 3_125, 25_000):
            for ticks in range(20, 2_000, 7):
                exact = float(Decimal(qty * ticks * 5) / 100)
                assert model.fees(day, "buy", qty * (ticks * 0.05)) == model.fees(day, "buy", exact)
    assert FlatBps(10).fees(date(2021, 6, 1), "buy", 3_125 * 18.4)[0].amount == Decimal("57.50")


# ------------------------------------------------------------ F-10: ties at the median rank


def test_f10_a_winner_at_the_median_counts_as_overfit() -> None:
    """The published convention, lambda <= 0, kept on purpose: it errs against the backtest."""
    res = pbo_cscv(np.zeros((100, 5)), s=10)
    assert res.pbo == 1.0 and res.pbo_ties_split == 0.5
    rng = np.random.default_rng(1)
    noise = [pbo_cscv(rng.standard_normal((200, 3)), s=10) for _ in range(300)]
    assert np.mean([x.pbo for x in noise]) == pytest.approx(2 / 3, abs=0.03)
    assert np.mean([x.pbo_ties_split for x in noise]) == pytest.approx(1 / 2, abs=0.03)


# ------------------------------------------------------------ a real engine: Backtesting.py


def _library_metrics(equity: list[float], days: int) -> tuple[float, float]:
    """Sharpe and CAGR the way Backtesting.py 0.6.6 defines them, at a zero rate."""
    r = np.diff(equity) / np.array(equity[:-1])
    g = math.exp(float(np.mean(np.log1p(r))))
    var = float(np.var(r, ddof=1))
    vol = math.sqrt((var + g**2) ** 252 - g ** (2 * 252))
    cagr = (equity[-1] / equity[0]) ** (365.25 / days) - 1
    return (g**252 - 1) / vol, cagr


def _library_style(market: Market, conventions: tuple[str, ...]) -> RunRecord:
    rec = make_backtest(RSI)(market)
    sharpe, cagr = _library_metrics(
        [x.equity for x in rec.ledger], (market.dates[-1] - market.dates[0]).days
    )
    return replace(
        rec, metrics=replace(rec.metrics, sharpe=sharpe, cagr=cagr), conventions=conventions
    )


BOTH = ("sharpe:compounded", "cagr:calendar")


def test_declared_metric_conventions_are_accepted() -> None:
    market = fixture_gbm()
    assert _checks(_library_style(market, BOTH), market)["M-recompute"].verdict == "PASS"
    for declared in ((), BOTH[:1], BOTH[1:]):
        got = _checks(_library_style(market, declared), market)["M-recompute"]
        assert got.verdict == "FAIL" and got.detected == 2 - len(declared)


def test_a_declared_convention_replaces_the_default_and_excuses_nothing_else() -> None:
    market = fixture_gbm()
    plain = replace(make_backtest(RSI)(market), conventions=BOTH)
    assert _checks(plain, market)["M-recompute"].detected == 2  # says one thing, reports another
    m1 = make_backtest(RSI, ExecutionConfig(ann_factor=365.0))(market)
    assert _checks(replace(m1, conventions=BOTH), market)["M-recompute"].verdict == "FAIL"
    unknown = _checks(replace(plain, conventions=("sharpe:mine",)), market)["M-recompute"]
    assert unknown.verdict == "FAIL" and "sharpe:mine" in unknown.detail


def test_a_reentry_at_the_close_after_a_stop_is_a_full_exit() -> None:
    """The stop sells everything; the same bar's close buys back. Both fills are honest."""
    market = _whipsaw()
    rec = _stop_then_rebuy(market)
    assert [(f.bar, f.rule, f.side) for f in rec.fills] == [
        (1, "close", 1),
        (2, "stop", -1),
        (2, "close", 1),
    ]
    got = _checks(rec, market)
    assert {k for k, v in got.items() if v.verdict == "FAIL"} == set()
    partial = replace(rec.fills[1], qty=rec.fills[1].qty - 5)
    bad = replace(rec, fills=(rec.fills[0], partial, rec.fills[2]))
    assert _checks(bad, market)["D-declared"].verdict == "FAIL"


def _whipsaw() -> Market:
    flat = (100.0,) * 4
    bars = Bars(flat, (101.0,) * 4, (99.0, 99.0, 90.0, 99.0), flat, (1e6,) * 4)
    return Market(fixture_gbm().dates[:4], ("AAA",), (bars,))


@dataclass(frozen=True)
class _Half:
    name: str = "half"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> None:
        return None

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        return dict.fromkeys(symbols, 0.5)


def _stop_then_rebuy(market: Market) -> RunRecord:
    """The engine blocks same-bar re-entry, so the rebuy is spliced in from its own rules."""
    cfg = ExecutionConfig(fill_timing="next_close", stop_pct=0.03, slippage_bps=0.0)
    rec = make_backtest(_Half(), cfg, costs=FlatBps(0))(market)
    buy, stop = rec.fills[0], rec.fills[1]
    cash = rec.initial_cash - buy.qty * buy.price + stop.qty * stop.price
    qty = math.floor(0.5 * rec.ledger[1].equity / 100.0)
    rebuy = replace(buy, bar=2, qty=qty, exec_time=(2, buy.exec_time[1]))
    cash -= qty * rebuy.price
    rows = tuple(
        replace(x, cash=cash, positions=(("AAA", qty),), equity=cash + qty * 100.0)
        for x in rec.ledger[2:]
    )
    out = replace(rec, fills=(buy, stop, rebuy), ledger=(*rec.ledger[:2], *rows))
    return _with_own_metrics(out, market)


def _trade_on_close(market: Market, *, peek: bool = False) -> RunRecord:
    """Every fifth close, if flat, buys at that close with a stop 2% under it.

    Backtesting.py's trade_on_close mode: whether it is flat depends on whether the day's
    low touched the stop, and a close fill is booked only on moving to the next bar, so
    data that end at a close show no fill there. ``peek`` is a leak: it skips the buy when
    the next close is lower.
    """
    symbol, b, n = market.symbols[0], market.bars[0], len(market)
    cash, held, stop, start = 1e6, 0, 0.0, 1e6
    decisions, fills, ledger = [], [], []

    def fill(t: int, side: int, qty: int, price: float, rule: str) -> Fill:
        minute, reads = FILL_RULES[rule]
        when, inputs = (t, minute), tuple(sorted(reads))
        return Fill(t, symbol, side, qty, price, price, (), 0.0, rule, when, inputs)

    for t in range(n):
        if held and b.low[t] <= stop:
            price = min(b.open[t], stop)
            fills.append(fill(t, -1, held, price, "stop"))
            cash, held = cash + held * price, 0
        c = b.close[t]
        if not held and t % 5 == 4 and not (peek and t + 1 < n and b.close[t + 1] < c):
            decisions.append(Decision(t, symbol, 0.5, (t, CLOSE_MIN)))
            if t + 1 < n:
                held, stop = int(cash * 0.5 / c), c * 0.98
                fills.append(fill(t, 1, held, c, "close"))
                cash -= held * c
        ledger.append(LedgerRow(t, cash, ((symbol, held),) if held else (), cash + held * c))
    rec = make_backtest(RSI)(market)
    out = replace(
        rec,
        decisions=tuple(decisions),
        fills=tuple(fills),
        ledger=tuple(ledger),
        initial_cash=start,
        slippage_bps=0.0,
    )
    return _with_own_metrics(out, market)


@pytest.mark.slow
def test_trading_on_the_close_after_a_stop_is_not_a_leak() -> None:
    market = gbm(200, ("AAA",), seed=0)
    cert = certify(_trade_on_close, market, r=32)
    assert cert.failing() == frozenset()
    leak = certify(lambda m: _trade_on_close(m, peek=True), market, r=32)
    assert {"F-future", "F-truncate", "F-sweep"} <= leak.failing()


# ------------------------------------------------------------ second blind test (heldout2.py)


@dataclass(frozen=True)
class _AuxSign:
    """Holds everything while a series is above zero; ``lag`` 0 reads it a day early."""

    signs: tuple[float, ...]
    lag: int
    name: str = "aux_sign"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> None:
        return None

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        on = t >= self.lag and self.signs[t - self.lag] > 0
        return dict.fromkeys(symbols, 0.2 if on else 0.0)


def _flows() -> Market:
    m = fixture_gbm()
    rng = np.random.default_rng(3)
    values = tuple(float(x) for x in rng.standard_normal(len(m)))
    known = tuple((i + 1, 600) for i in range(len(m)))  # published 10:00 the next morning
    return replace(m, aux=(AuxSeries("flow", values, known),))


def _on_flow(lag: int) -> Backtest:
    return lambda m: make_backtest(_AuxSign(m.aux[0].values, lag))(m)


@pytest.mark.slow
def test_b21_a_rule_that_reads_only_the_sign_of_a_series_is_tested() -> None:
    late = {p.probe: p for p in certify(_on_flow(2), _flows(), sweep=0).results}
    early = {p.probe: p for p in certify(_on_flow(0), _flows(), sweep=0).results}
    assert late["F-aux"].verdict == "PASS"
    assert early["F-aux"].verdict == "FAIL"


def test_b20_a_fill_larger_than_the_bars_volume_fails() -> None:
    market = fixture_gbm()
    rec = make_backtest(RSI)(market)
    f = rec.fills[0]
    volumes = list(market.bars_of(f.symbol).volume)
    for volume, verdict in ((float(f.qty), "PASS"), (f.qty - 1.0, "FAIL"), (0.0, "PASS")):
        volumes[f.bar] = volume
        thin = market.with_values({("bar", f.symbol, "volume", f.bar): volume})
        assert _checks(rec, thin)["L4-range"].verdict == verdict


@pytest.mark.slow
def test_b30_a_target_filled_at_the_days_high_is_caught() -> None:
    honest = ExecutionConfig(stop_pct=0.06, target_pct=0.02)
    greedy = replace(honest, target_fill="at_high")
    assert certify(make_backtest(RSI, honest), fixture_gbm(), sweep=40).verdict == "PASS"
    assert "F-samebar" in certify(make_backtest(RSI, greedy), fixture_gbm(), sweep=40).failing()


def _breakout(market: Market, *, at_open: bool = False) -> RunRecord:
    """A resting buy stop at the 10-day high; sells at the open once the close weakens.

    ``at_open`` is the leak: it buys at the open on days whose high will reach the level.
    """
    cash, held, slip = 1_000_000.0, 0, 5.0 / 1e4
    b = market.bars[0]
    sym = market.symbols[0]
    decisions, fills, rows = [], [], []
    level, want = math.inf, 0
    equity = cash
    for t in range(len(market)):
        o, h = b.open[t], b.high[t]
        ref, rule, side = math.nan, "open", 1
        if held and not want:
            ref, side = o, -1
        elif want and not held and h >= level:
            ref, rule = (o if at_open else max(o, level)), "stop"
        if ref > 0 and math.isfinite(ref):
            qty = held if side == -1 else want
            price = ref * (1 + side * slip)
            cash -= side * qty * price
            held += side * qty
            entry = FILL_RULES[rule]
            fills.append(
                Fill(
                    *(t, sym, side, qty, ref, price, (), 0.0),
                    rule,
                    (t, entry[0]),
                    tuple(sorted(entry[1])),
                )
            )
        equity = cash + held * b.close[t]
        rows.append(LedgerRow(t, cash, ((sym, held),) if held else (), equity))
        level = max(b.high[max(0, t - 9) : t + 1])
        stay = t >= 10 and (not held or b.close[t] > min(b.close[t - 5 : t]))
        px = b.close[t]
        want = int(0.5 * equity / px) if stay and px > 0 and math.isfinite(equity / px) else 0
        decisions.append(Decision(t, sym, 0.5 if want else 0.0, (t + 1, OPEN_MIN)))
    zero = Metrics(0.0, 0.0, 0.0, 0.0, 252.0)
    rec = RunRecord(
        *(tuple(decisions), tuple(fills), tuple(rows), zero, 1_000_000.0, False, 5.0, (), ())
    )
    return _with_own_metrics(rec, market)


@pytest.mark.slow
def test_c11_a_resting_buy_stop_is_an_honest_entry() -> None:
    market = fixture_gbm()
    assert sum(f.rule == "stop" for f in _breakout(market).fills) > 5
    cert = certify(_breakout, market)
    assert cert.verdict == "PASS", cert.failing()


@pytest.mark.slow
def test_c11_a_buy_at_the_open_because_the_high_will_break_out_is_caught() -> None:
    cert = certify(lambda m: _breakout(m, at_open=True), fixture_gbm(), sweep=0)
    assert cert.failing() == {"F-samebar"}


def test_c11_a_buy_labelled_stop_still_needs_a_decision_and_a_fair_price() -> None:
    market = fixture_gbm()
    rec = _breakout(market)
    silent = replace(rec, decisions=())
    assert _checks(silent, market)["D-declared"].verdict == "FAIL"
    i, f = next((i, f) for i, f in enumerate(rec.fills) if f.rule == "stop")
    ref = market.bars[0].low[f.bar]
    cheap = replace(f, ref_price=ref, price=ref * (1 + 5e-4))
    fills = (*rec.fills[:i], cheap, *rec.fills[i + 1 :])
    assert _checks(replace(rec, fills=fills), market)["L4-range"].verdict == "FAIL"


@pytest.mark.slow
def test_c13_buy_and_hold_with_one_decision_is_tested_where_it_acts() -> None:
    def once(market: Market) -> RunRecord:
        rec = make_backtest(_Half())(replace(market, bars=market.bars[:1], symbols=("AAA",)))
        keep = tuple(d for d in rec.decisions if d.bar == 0)
        fills = rec.fills[:1]
        return _held_from(replace(rec, decisions=keep, fills=fills), market)

    cert = certify(once, replace(fixture_gbm(), bars=fixture_gbm().bars[:1], symbols=("AAA",)))
    assert cert.verdict == "PASS", cert.failing()


def _held_from(rec: RunRecord, market: Market) -> RunRecord:
    """The record of holding the first fill to the end."""
    f = rec.fills[0]
    cash = rec.initial_cash - f.qty * f.price - f.fee_total
    close = market.bars[0].close
    rows = (
        rec.ledger[0],
        *(
            LedgerRow(t, cash, ((f.symbol, f.qty),), cash + f.qty * close[t])
            for t in range(1, len(market))
        ),
    )
    out = replace(rec, ledger=rows)
    return _with_own_metrics(out, market)
