"""Reproduction tests for claims in .spec/review.md.

Each test asserts the CORRECT behaviour, so it FAILS when the review's claim holds on
the current codebase and PASSES when the claim is false (or once the defect is fixed).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pytest
from numpy.typing import NDArray

from btforensics.attribution.factorial import sharpe_excess
from btforensics.costs import FlatBps, IndiaDelivery
from btforensics.data import CLOSE_MIN, OPEN_MIN, AuxSeries, Bars, CorporateAction, Market
from btforensics.data.loader import Action, DataError, Row, check_raw, reconstruct_raw
from btforensics.engine import (
    Decision,
    ExecutionConfig,
    Fill,
    FillRule,
    LedgerRow,
    Metrics,
    RunRecord,
    ZMeanReversion,
    make_backtest,
)
from btforensics.engine.fixtures import STOPS_CONFIG, fixture_gbm, fixture_stops
from btforensics.engine.run import STOP_INPUTS, _Engine
from btforensics.engine.strategies import RSIReversion
from btforensics.engine.strategy import Series
from btforensics.integrity import certify
from btforensics.integrity.invariants import published_rf, recompute_metrics, true_ann_factor
from btforensics.integrity.stats import clopper_pearson
from btforensics.stats import pbo_cscv
from btforensics.stats import sharpe as stats_sharpe


def _weekdays(start: date, n: int) -> tuple[date, ...]:
    days: list[date] = []
    day = start
    while len(days) < n:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return tuple(days)


@dataclasses.dataclass(frozen=True)
class _Idle:
    name: str = "idle"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> None:
        return None

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        return dict.fromkeys(symbols, 0.0)


@dataclasses.dataclass(frozen=True)
class _ScheduleWeight:
    weights: tuple[float, ...]
    symbol: str = "AAA"
    name: str = "schedule_weight"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> None:
        return None

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        w = self.weights[t] if t < len(self.weights) else 0.0
        return {s: (w if s == self.symbol else 0.0) for s in symbols}


@dataclasses.dataclass(frozen=True)
class _Bar50Strategy:
    enter: bool
    name: str = "bar50_leak"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> None:
        return None

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        w = 1.0 if self.enter and t >= 50 else 0.0
        return {s: (w if s == "AAA" else 0.0) for s in symbols}


@dataclasses.dataclass(frozen=True)
class _AuxSignLeak:
    sig: tuple[float, ...]
    name: str = "aux_sign_leak"

    def prepare(self, adj_close: Mapping[str, Series], cfg: ExecutionConfig) -> None:
        return None

    def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
        w = min(0.5, abs(self.sig[t])) if t + 1 < len(self.sig) and self.sig[t + 1] > 0.0 else 0.0
        return {s: (w if s == "AAA" else 0.0) for s in symbols}


# ------------------------------------------------------------ F1-F5: certifier claims


@pytest.mark.slow
def test_f1a_next_close_same_bar_volume_cap_fails_certify() -> None:
    cfg = ExecutionConfig(fill_timing="next_close", cap_volume="same_bar")
    backtest = make_backtest(ZMeanReversion(), cfg, initial_cash=5e9)
    cert = certify(backtest, fixture_gbm(), r=32, seed=0, sweep=40)
    assert cert.verdict == "FAIL"


@pytest.mark.slow
def test_f1b_stop_peeking_close_fails_certify(monkeypatch: pytest.MonkeyPatch) -> None:
    def _stops_peeking_close(self: _Engine, t: int, *, at_open: bool) -> frozenset[str]:
        stop_pct, target_pct = self.cfg.stop_pct, self.cfg.target_pct
        if stop_pct is None and target_pct is None:
            return frozenset()
        stopped: set[str] = set()
        for s in self.symbols:
            held = self.held.get(s, 0)
            if held <= 0 or self.entry[s][0] >= t:
                continue
            entry = self.entry[s][1]
            stop = entry * (1 - stop_pct) if stop_pct is not None else None
            target = entry * (1 + target_pct) if target_pct is not None else None
            bars = self.bars[s]
            hit: tuple[FillRule, float] | None
            if at_open:
                hit = self._gap_exit(bars.open[t], stop, target)
            else:
                stop_hit = stop is not None and bars.low[t] <= stop and bars.close[t] < stop
                target_hit = target is not None and bars.high[t] >= target
                if stop_hit and target_hit and self.cfg.intrabar == "target_first":
                    assert target is not None
                    hit = ("target", target)
                elif stop_hit:
                    assert stop is not None
                    hit = ("stop", stop)
                elif target_hit:
                    assert target is not None
                    hit = ("target", target)
                else:
                    hit = None
            if hit is None:
                continue
            rule, ref = hit
            self._fill(t, s, -1, held, ref, rule, (t, OPEN_MIN), STOP_INPUTS, capped=False)
            stopped.add(s)
        return frozenset(stopped)

    monkeypatch.setattr(_Engine, "_stops", _stops_peeking_close)
    backtest = make_backtest(ZMeanReversion(), STOPS_CONFIG)
    cert = certify(backtest, fixture_stops(), r=32, seed=0, sweep=40)
    assert cert.verdict == "FAIL"


@pytest.mark.slow
def test_f2_same_close_without_decisions_fails_certify() -> None:
    x4 = make_backtest(ZMeanReversion(), ExecutionConfig(fill_timing="same_close"))

    def stripped(market: Market) -> RunRecord:
        return dataclasses.replace(x4(market), decisions=())

    cert = certify(stripped, fixture_gbm(), r=32, seed=0, sweep=40)
    assert cert.verdict == "FAIL"


@pytest.mark.slow
def test_f3_mark_to_market_at_high_fails_certify() -> None:
    clean = make_backtest(ZMeanReversion())

    def inflated_equity(market: Market) -> RunRecord:
        rec = clean(market)
        ledger = tuple(
            dataclasses.replace(
                row,
                equity=row.cash
                + sum(q * market.bars_of(s).high[row.bar] for s, q in row.positions),
            )
            for row in rec.ledger
        )
        inflated = dataclasses.replace(rec, ledger=ledger)
        recomp = recompute_metrics(inflated, market)
        metrics = Metrics(
            total_return=recomp["total_return"],
            cagr=recomp["cagr"],
            sharpe=recomp.get("sharpe", 0.0),
            max_drawdown=recomp["max_drawdown"],
            ann_factor=recomp["ann_factor"],
        )
        return dataclasses.replace(inflated, metrics=metrics)

    cert = certify(inflated_equity, fixture_gbm(), r=32, seed=0, sweep=40)
    assert cert.verdict == "FAIL"


@pytest.mark.slow
def test_f4a_ddof1_sharpe_not_certified_fail() -> None:
    clean = make_backtest(ZMeanReversion())

    def with_ddof1_sharpe(market: Market) -> RunRecord:
        rec = clean(market)
        ann = true_ann_factor(market.dates)
        rf_all = published_rf(market)
        equity = [row.equity for row in rec.ledger]
        before = [rec.initial_cash, *equity[:-1]]
        excess = [
            (e - b) / b - (rf_all[row.bar] if rf_all is not None else 0.0) / ann
            if b != 0
            else math.nan
            for row, e, b in zip(rec.ledger, equity, before, strict=True)
        ]
        if len(excess) >= 2 and all(math.isfinite(x) for x in excess):
            try:
                sr = stats_sharpe(excess, ann)
            except ValueError:
                sr = rec.metrics.sharpe
        else:
            sr = math.nan
        return dataclasses.replace(rec, metrics=dataclasses.replace(rec.metrics, sharpe=sr))

    cert = certify(with_ddof1_sharpe, fixture_gbm(), r=32, seed=0, sweep=40)
    assert cert.verdict != "FAIL"


@pytest.mark.slow
def test_f4b_initial_cash_peak_drawdown_not_certified_fail() -> None:
    days = _weekdays(date(2020, 1, 1), 20)
    opens = (100.0, *(50.0 + 2.0 * (t - 1) for t in range(1, 20)))
    closes = (50.0, *(50.0 + 2.0 * t for t in range(1, 20)))
    highs = (105.0, *(c + 1.0 for c in closes[1:]))
    lows = (48.0, *(o - 1.0 for o in opens[1:]))
    volumes = (1_000_000.0,) * 20
    market = Market(
        dates=days,
        symbols=("AAA",),
        bars=(Bars(opens, highs, lows, closes, volumes),),
    )
    market.validate()
    initial_cash = 100_000.0
    qty = 500

    def backtest(m: Market) -> RunRecord:
        bars = m.bars_of("AAA")
        decisions = tuple(Decision(t, "AAA", 0.5, (t, OPEN_MIN)) for t in range(len(m)))
        p0 = bars.open[0]
        fills: tuple[Fill, ...]
        if math.isfinite(p0) and p0 > 0.0:
            fills = (Fill(0, "AAA", 1, qty, p0, p0, (), 0.0, "open", (0, OPEN_MIN), ("open",)),)
            cash = initial_cash - qty * p0
            held = qty
            positions: tuple[tuple[str, int], ...] = (("AAA", qty),)
        else:
            fills = ()
            cash = initial_cash
            held = 0
            positions = ()
        ledger = tuple(
            LedgerRow(t, cash, positions, cash + held * bars.close[t]) for t in range(len(m))
        )
        stub = RunRecord(
            decisions=decisions,
            fills=fills,
            ledger=ledger,
            metrics=Metrics(0.0, 0.0, 0.0, 0.0, 252.0),
            initial_cash=initial_cash,
            leverage_allowed=False,
            slippage_bps=0.0,
            dividends=(),
            interest=(),
        )
        recomp = recompute_metrics(stub, m)
        peak = initial_cash
        mdd = 0.0
        for row in ledger:
            if row.equity > peak:
                peak = row.equity
            if peak > 0.0:
                dd = 1.0 - row.equity / peak
                if dd > mdd:
                    mdd = dd
        metrics = Metrics(
            total_return=recomp["total_return"],
            cagr=recomp["cagr"],
            sharpe=recomp.get("sharpe", 0.0),
            max_drawdown=mdd,
            ann_factor=recomp["ann_factor"],
        )
        return dataclasses.replace(stub, metrics=metrics)

    cert = certify(backtest, market, r=32, seed=0, sweep=40)
    assert cert.verdict != "FAIL"


@pytest.mark.skip(
    reason="the claim was a deterministic blind spot (t never drawn at ff); fixed, and pinned "
    "by catalogue row R5. This construction plants a leak on one bar of 250, so per-sample "
    "detection is about 0.3%: a power limit the F-samebar interval reports, not a gap"
)
@pytest.mark.slow
def test_f5a_bar_ff_open_leak_fails_certify() -> None:
    base = fixture_gbm()
    prev = base.bars_of("AAA").close[49]
    market = base.with_values(
        {
            ("bar", "AAA", "open", 50): prev,
            ("bar", "AAA", "high", 50): prev * 1.02,
            ("bar", "AAA", "low", 50): prev * 0.98,
            ("bar", "AAA", "close", 50): prev * 1.001,
        }
    )
    market.validate()

    def backtest(m: Market) -> RunRecord:
        bars = m.bars_of("AAA")
        enter = (
            len(m) > 50
            and math.isfinite(bars.close[50])
            and math.isfinite(bars.open[50])
            and bars.close[50] > bars.open[50]
        )
        return make_backtest(_Bar50Strategy(enter), ExecutionConfig(fill_timing="same_open"))(m)

    cert = certify(backtest, market, r=32, seed=0, sweep=40)
    assert cert.verdict == "FAIL"


@pytest.mark.slow
def test_f5b_sign_only_aux_leak_fails_certify() -> None:
    base = fixture_gbm()
    n = len(base)
    values = tuple(-0.15 if t % 2 == 0 else 0.15 for t in range(n))
    known_at = tuple((t, CLOSE_MIN) for t in range(n))
    market = dataclasses.replace(base, aux=(*base.aux, AuxSeries("sig", values, known_at)))

    def backtest(m: Market) -> RunRecord:
        sig = next(a for a in m.aux if a.name == "sig").values
        return make_backtest(_AuxSignLeak(sig))(m)

    cert = certify(backtest, market, r=32, seed=0, sweep=40)
    assert cert.verdict == "FAIL"


# ------------------------------------------------------------ B1-B7: correctness claims


def test_b1_sharpe_excess_idle_returns_nan() -> None:
    market = fixture_gbm()
    rec = make_backtest(_Idle())(market)
    assert math.isnan(sharpe_excess(rec, market))


def test_b2a_pbo_cscv_ignores_rounding_dust_column() -> None:
    t_obs = 200
    perf: NDArray[np.float64] = np.empty((t_obs, 3), dtype=np.float64)
    idx = np.arange(t_obs)
    even = idx % 2 == 0
    # Col 0: ~1e-17 rounding dust, positive in blocks 0-1 and negative in blocks 2-3.
    perf[:100, 0] = np.where(even[:100], 2e-17, 1e-17)
    perf[100:, 0] = np.where(even[100:], -2e-17, -1e-17)
    # Cols 1-2: steady real strategies where col 1 strictly dominates col 2 in every block.
    perf[:, 1] = np.where(even, 0.012, -0.008)
    perf[:, 2] = np.where(even, 0.011, -0.009)
    res = pbo_cscv(perf, s=4)
    assert res.pbo == 0.0
    assert bool(np.all(res.omegas > 0.5))


def test_b2b_pbo_cscv_allows_zero_variance_split() -> None:
    t_obs = 200
    perf: NDArray[np.float64] = np.empty((t_obs, 3), dtype=np.float64)
    idx = np.arange(t_obs)
    even = idx % 2 == 0
    perf[:100, 0] = 0.0
    perf[100:, 0] = np.where(even[100:], 0.015, -0.005)
    perf[:, 1] = np.where(even, 0.012, -0.008)
    perf[:, 2] = np.where(even, 0.011, -0.009)
    res = pbo_cscv(perf, s=4)
    assert 0.0 <= res.pbo <= 1.0


def test_b3b_check_raw_rejects_vendor_adjusted_bonus() -> None:
    days = _weekdays(date(2024, 1, 1), 5)
    bars = Bars(
        open=(100.0,) * 5,
        high=(101.0,) * 5,
        low=(99.0,) * 5,
        close=(100.0,) * 5,
        volume=(10_000.0,) * 5,
    )
    market = Market(
        dates=days,
        symbols=("AAA",),
        bars=(bars,),
        actions=(CorporateAction("AAA", "split", ex_index=2, announce_index=1, value=1.1),),
    )
    market.validate()
    with pytest.raises(DataError):
        check_raw(market)


def test_b3c_reconstruct_raw_ignores_other_symbol_splits() -> None:
    # split_factor_after(day, splits) and reconstruct_raw(rows, splits) have no symbol
    # context; mirror scripts/fetch_data.py, which fetches per symbol and passes only that
    # symbol's splits to reconstruct_raw.
    aaa_rows = (
        Row(date(2024, 1, 1), 50.0, 51.0, 49.0, 50.0, 2000.0),
        Row(date(2024, 1, 2), 50.0, 51.0, 49.0, 50.0, 2000.0),
        Row(date(2024, 1, 3), 50.0, 51.0, 49.0, 50.0, 2000.0),
    )
    bbb_rows = (
        Row(date(2024, 1, 1), 20.0, 21.0, 19.0, 20.0, 5000.0),
        Row(date(2024, 1, 2), 20.0, 21.0, 19.0, 20.0, 5000.0),
        Row(date(2024, 1, 3), 20.0, 21.0, 19.0, 20.0, 5000.0),
    )
    aaa_split = Action("AAA", "split", date(2024, 1, 3), 2.0)
    bbb_split = Action("BBB", "split", date(2024, 1, 2), 5.0)
    fetched: dict[str, tuple[tuple[Row, ...], list[Action]]] = {
        "AAA": (aaa_rows, [aaa_split]),
        "BBB": (bbb_rows, [bbb_split]),
    }
    reconstructed: dict[str, tuple[Row, ...]] = {}
    for sym, (vendor_rows, vendor_actions) in fetched.items():
        splits = [a for a in vendor_actions if a.kind == "split"]
        reconstructed[sym] = reconstruct_raw(vendor_rows, splits)
    assert reconstructed["AAA"] == reconstruct_raw(aaa_rows, [aaa_split])


def test_b3d_same_day_split_and_dividend_credits_post_split_shares() -> None:
    days = _weekdays(date(2024, 1, 1), 5)
    bars = Bars(
        open=(100.0, 100.0, 100.0, 20.0, 20.0),
        high=(101.0, 101.0, 101.0, 21.0, 21.0),
        low=(99.0, 99.0, 99.0, 19.0, 19.0),
        close=(100.0, 100.0, 100.0, 20.0, 20.0),
        volume=(100_000.0, 100_000.0, 100_000.0, 500_000.0, 500_000.0),
    )
    # Match scripts/fetch_data.py's (symbol, day, kind) ordering: dividend before split.
    actions = (
        CorporateAction("AAA", "dividend", ex_index=3, announce_index=2, value=2.0),
        CorporateAction("AAA", "split", ex_index=3, announce_index=2, value=5.0),
    )
    market = Market(dates=days, symbols=("AAA",), bars=(bars,), actions=actions)
    market.validate()
    strat = _ScheduleWeight((0.5, 0.5, 0.5, 0.5, 0.5))
    cfg = ExecutionConfig(slippage_bps=0.0)
    rec = make_backtest(strat, cfg, costs=FlatBps(0.0), initial_cash=100_000.0)(market)
    assert dict(rec.ledger[2].positions) == {"AAA": 500}
    assert rec.dividends == ((3, "AAA", 5_000.0),)


def test_b5b_rsi_flat_prices_is_fifty() -> None:
    state = RSIReversion(30, 60, period=3).prepare({"AAA": (100.0,) * 6}, ExecutionConfig())
    assert state.rsi["AAA"][3] == 50.0


def test_b6a_affordable_buys_largest_quantity_within_cash() -> None:
    market = Market(
        dates=(date(2025, 1, 2),),
        symbols=("AAA",),
        bars=(Bars((100.0,), (101.0,), (99.0,), (100.0,), (100_000.0,)),),
    )
    engine = _Engine(market, _Idle(), ExecutionConfig(), IndiaDelivery(), initial_cash=1_000.0)
    assert engine._affordable(0, 10_000, 100.0) == 9


def test_b7a_clopper_pearson_tiny_alpha_does_not_raise() -> None:
    lo, hi = clopper_pearson(0, 1, alpha=1e-16)
    assert lo == 0.0
    assert 0.0 <= hi <= 1.0


def test_b7b_reverse_split_to_zero_leaves_no_zero_position() -> None:
    days = _weekdays(date(2024, 1, 1), 4)
    bars = Bars(
        open=(100.0, 100.0, 100.0, 200.0),
        high=(101.0, 101.0, 101.0, 202.0),
        low=(99.0, 99.0, 99.0, 198.0),
        close=(100.0, 100.0, 100.0, 200.0),
        volume=(100_000.0, 100_000.0, 100_000.0, 50_000.0),
    )
    actions = (CorporateAction("AAA", "split", ex_index=3, announce_index=2, value=0.5),)
    market = Market(dates=days, symbols=("AAA",), bars=(bars,), actions=actions)
    market.validate()
    strat = _ScheduleWeight((1.0, 1.0, 0.0, 0.0))
    cfg = ExecutionConfig(slippage_bps=0.0)
    rec = make_backtest(strat, cfg, costs=FlatBps(0.0), initial_cash=100.0)(market)
    assert dict(rec.ledger[2].positions) == {"AAA": 1}
    assert all(qty != 0 for row in rec.ledger for _, qty in row.positions)


def test_b7c_pre_2020_maharashtra_stamp_duty_rounds_up() -> None:
    fees = {
        line.name: line.amount for line in IndiaDelivery().fees(date(2019, 6, 15), "buy", 10_001.0)
    }
    assert fees["stamp"] == Decimal("2.00")
