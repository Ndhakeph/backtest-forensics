"""Probe building blocks: canonical records, projections, perturbations, single probes."""

from __future__ import annotations

import dataclasses
import math
import random
from collections.abc import Mapping

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from btforensics.data import CLOSE_MIN, FIELDS, OPEN_MIN, Bars, Market
from btforensics.engine import (
    Decision,
    ExecutionConfig,
    Fill,
    LedgerRow,
    Metrics,
    RunRecord,
    ZMeanReversion,
    make_backtest,
)
from btforensics.engine.fixtures import fixture_gbm, fixture_rate, fixture_split
from btforensics.integrity.probes import (
    MODES,
    ProbeResult,
    _samebar,
    canonical,
    corrupt_suffix,
    first_diff,
    perturb_bar,
    probe_result,
    run_probes,
)

CLEAN = make_backtest(ZMeanReversion())


def _rec(market: Market) -> RunRecord:
    return CLEAN(market)


# ---------------------------------------------------------------- canonical records


def test_canonical_is_nan_safe_and_repeatable() -> None:
    market = fixture_gbm()
    rec = _rec(market)
    nan_rec = dataclasses.replace(rec, metrics=dataclasses.replace(rec.metrics, sharpe=math.nan))
    assert canonical(nan_rec).full == canonical(nan_rec).full
    assert canonical(nan_rec).full != canonical(rec).full


def test_canonical_items_carry_exec_time_and_bar() -> None:
    rec = _rec(fixture_gbm())
    can = canonical(rec)
    assert len(can.decisions) == len(rec.decisions)
    assert can.decisions[0].time == rec.decisions[0].exec_time
    assert can.fills[0].bar == rec.fills[0].bar
    assert can.fills[0].inputs == frozenset(rec.fills[0].inputs)
    assert can.ledger[3].time == (3, 930)


def test_first_diff_reports_bar_of_first_differing_item() -> None:
    rec = _rec(fixture_gbm())
    can = canonical(rec)
    k = 40
    moved = rec.fills[k]
    other = dataclasses.replace(
        rec,
        fills=(*rec.fills[:k], dataclasses.replace(moved, qty=moved.qty + 1), *rec.fills[k + 1 :]),
    )
    assert first_diff(can.fills, canonical(other).fills) == moved.bar
    assert first_diff(can.fills, can.fills) is None
    assert first_diff(can.fills, can.fills[:-1]) == rec.fills[-1].bar
    assert first_diff(can.fills[:-1], can.fills) == rec.fills[-1].bar


# ---------------------------------------------------------------- suffix corruption


@pytest.mark.parametrize("mode", MODES)
def test_corrupt_suffix_keeps_prefix_and_changes_suffix(mode: str) -> None:
    market = fixture_gbm()
    c = 200
    out = corrupt_suffix(market, c, mode, random.Random(1))
    assert len(out) == len(market)
    for old, new in zip(market.bars, out.bars, strict=True):
        for field in FIELDS:
            assert getattr(new, field)[: c + 1] == getattr(old, field)[: c + 1]
            suffix_old = getattr(old, field)[c + 1 :]
            suffix_new = getattr(new, field)[c + 1 :]
            assert [x.hex() for x in suffix_new] != [x.hex() for x in suffix_old]


def test_shuffle_and_reverse_keep_each_bar_together() -> None:
    market = fixture_gbm()
    c = 250
    for mode in ("shuffle", "reverse"):
        out = corrupt_suffix(market, c, mode, random.Random(3))
        for old, new in zip(market.bars, out.bars, strict=True):
            old_rows = {
                tuple(getattr(old, f)[i] for f in FIELDS) for i in range(c + 1, len(market))
            }
            new_rows = {
                tuple(getattr(new, f)[i] for f in FIELDS) for i in range(c + 1, len(market))
            }
            assert old_rows == new_rows


def test_corrupt_suffix_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="mode"):
        corrupt_suffix(fixture_gbm(), 10, "sideways", random.Random(0))


# ---------------------------------------------------------------- one-bar perturbation

_price = st.floats(min_value=1.0, max_value=1e5, allow_nan=False, allow_infinity=False)
_unit = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)


@st.composite
def _valid_bar(draw: st.DrawFn) -> tuple[float, float, float, float, float]:
    o, c = draw(_price), draw(_price)
    hi = max(o, c) * (1 + draw(st.floats(min_value=0.0, max_value=0.2)))
    lo = min(o, c) * (1 - draw(st.floats(min_value=0.0, max_value=0.5)))
    v = draw(st.floats(min_value=0.0, max_value=1e9, allow_nan=False))
    return o, hi, lo, c, v


@settings(max_examples=400, deadline=None)
@given(
    bar=_valid_bar(),
    fields=st.frozensets(st.sampled_from(FIELDS)),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
)
def test_perturbation_keeps_bars_valid(
    bar: tuple[float, float, float, float, float], fields: frozenset[str], seed: int
) -> None:
    new = perturb_bar(bar, fields, random.Random(seed))
    one = Market(
        dates=fixture_gbm().dates[:1],
        symbols=("X",),
        bars=(Bars(*((x,) for x in new)),),
    )
    one.validate()
    for field, old_x, new_x in zip(FIELDS, bar, new, strict=True):
        if field not in fields:
            assert new_x == old_x


def test_perturbation_moves_every_perturbed_price() -> None:
    bar = (100.0, 104.0, 97.0, 101.0, 1e6)
    new = perturb_bar(bar, frozenset(FIELDS), random.Random(5))
    assert all(a != b for a, b in zip(bar, new, strict=True))


def test_volume_factor_spans_the_log_uniform_range() -> None:
    rng = random.Random(9)
    ratios = [
        perturb_bar((100.0, 104.0, 97.0, 101.0, 1e6), frozenset({"volume"}), rng)[4] / 1e6
        for _ in range(2000)
    ]
    assert 0.02 <= min(ratios) < 0.03
    assert 1.8 < max(ratios) <= 2.0


# ---------------------------------------------------------------- results and verdicts


def test_probe_result_verdicts_and_interval() -> None:
    fail = probe_result("P", samples=10, live=8, detected=2, errors=1, first_bar=7, detail="")
    assert fail.verdict == "FAIL"
    assert fail.ci is not None and fail.ci[0] > 0
    ok = probe_result("P", samples=10, live=8, detected=0, errors=0, first_bar=None, detail="")
    assert ok.verdict == "PASS"
    none = probe_result("P", samples=10, live=0, detected=0, errors=10, first_bar=None, detail="")
    assert none.verdict == "NO-EVIDENCE" and none.ci is None
    na = probe_result("P", 0, 0, 0, 0, None, "absent", not_applicable=True)
    assert na.verdict == "N/A"
    assert isinstance(na, ProbeResult)


def _by_name(results: tuple[ProbeResult, ...]) -> dict[str, ProbeResult]:
    return {p.probe: p for p in results}


def test_probes_are_not_applicable_without_aux_or_actions() -> None:
    market = fixture_gbm()
    res = _by_name(run_probes(CLEAN, market, CLEAN(market), r=2, seed=0))
    assert res["F-aux"].verdict == "N/A"
    assert res["F-actions"].verdict == "N/A"
    assert set(res) == {"F-future", "F-truncate", "F-samebar", "F-aux", "F-actions"}


def test_probes_are_no_evidence_without_fills() -> None:
    @dataclasses.dataclass(frozen=True)
    class Idle:
        name: str = "idle"

        def prepare(self, adj_close: object, cfg: ExecutionConfig) -> object:
            return None

        def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
            return dict.fromkeys(symbols, 0.0)

    idle = make_backtest(Idle())
    market = fixture_rate()
    res = _by_name(run_probes(idle, market, idle(market), r=4, seed=0))
    for name in ("F-future", "F-truncate", "F-samebar", "F-aux"):
        assert res[name].verdict == "NO-EVIDENCE", res[name]
        assert res[name].live == 0


def test_a_signal_reading_next_close_is_caught_by_future_corruption() -> None:
    leaky = make_backtest(ZMeanReversion(), ExecutionConfig(signal_shift=-1))
    market = fixture_gbm()
    res = _by_name(run_probes(leaky, market, leaky(market), r=8, seed=0))
    assert res["F-future"].verdict == "FAIL"
    assert res["F-future"].first_bar is not None


def test_actions_probe_is_live_on_the_split_fixture() -> None:
    market = fixture_split()
    res = _by_name(run_probes(CLEAN, market, CLEAN(market), r=8, seed=0))
    assert res["F-actions"].live > 0
    assert res["F-actions"].verdict == "PASS"


def test_samebar_theta_is_open_for_next_open_fills() -> None:
    rec = _rec(fixture_gbm())
    taus = {f.exec_time for f in rec.fills}
    assert all(t[1] == OPEN_MIN for t in taus)


def test_samebar_includes_first_fill_bar() -> None:
    dates = fixture_gbm().dates[:4]
    bars = Bars(
        open=(100.0, 100.0, 100.0, 100.0),
        high=(102.0, 102.0, 100.2, 102.0),
        low=(98.0, 98.0, 90.0, 98.0),
        close=(100.0, 100.0, 100.1, 100.0),
        volume=(1e6, 1e6, 1e6, 1e6),
    )
    market = Market(dates=dates, symbols=("AAA",), bars=(bars,))
    market.validate()

    @dataclasses.dataclass(frozen=True)
    class EnterAtBarTwo:
        name: str = "enter_bar_two"

        def prepare(self, adj_close: Mapping[str, tuple[float, ...]], cfg: ExecutionConfig) -> bool:
            s = adj_close["AAA"]
            return len(s) > 2 and math.isfinite(s[2]) and s[2] > s[1]

        def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
            return {"AAA": 1.0 if bool(state) and t >= 2 else 0.0}

    bt = make_backtest(EnterAtBarTwo(), ExecutionConfig(fill_timing="same_open"))
    base = bt(market)
    assert min(f.bar for f in base.fills) == 2
    res = _by_name(run_probes(bt, market, base, r=16, seed=0))
    assert res["F-samebar"].verdict == "FAIL"
    assert res["F-samebar"].first_bar == 2
    assert res["F-future"].verdict == "PASS"
    assert res["F-truncate"].verdict == "PASS"


@pytest.mark.slow
def test_samebar_perturbation_c_catches_close_fill_volume_leak() -> None:
    cfg = ExecutionConfig(fill_timing="next_close", cap_volume="same_bar")
    bt = make_backtest(ZMeanReversion(), cfg, initial_cash=5e9)
    market = fixture_gbm()
    res = _by_name(run_probes(bt, market, bt(market), r=16, seed=0))
    assert res["F-samebar"].verdict == "FAIL"
    assert "c " in res["F-samebar"].detail
    assert res["F-future"].verdict == "PASS"
    assert res["F-truncate"].verdict == "PASS"


def test_samebar_perturbation_c_catches_appearing_stop_fill() -> None:
    dates = fixture_gbm().dates[:4]
    bars = Bars(
        open=(100.0, 100.0, 100.0, 100.0),
        high=(101.0, 101.0, 101.0, 101.0),
        low=(99.0, 99.0, 90.0, 90.0),
        close=(100.0, 100.0, 100.0, 100.0),
        volume=(1e6, 1e6, 1e6, 1e6),
    )
    market = Market(dates=dates, symbols=("AAA",), bars=(bars,))
    market.validate()

    @dataclasses.dataclass(frozen=True)
    class HoldHalf:
        name: str = "hold_half"

        def prepare(self, adj_close: object, cfg: ExecutionConfig) -> None:
            return None

        def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
            return {"AAA": 0.5}

    cfg = ExecutionConfig(stop_pct=0.03, stop_trigger="close_confirmed")
    bt = make_backtest(HoldHalf(), cfg)
    base = bt(market)
    assert not any(f.rule == "stop" for f in base.fills)
    res = _by_name(run_probes(bt, market, base, r=16, seed=0))
    assert res["F-samebar"].verdict == "FAIL"
    assert "c " in res["F-samebar"].detail


def test_samebar_keeps_earlier_tau_hit_when_later_tau_raises() -> None:
    dates = fixture_gbm().dates[:3]
    bars = Bars(
        open=(100.0, 100.0, 100.0),
        high=(102.0, 102.0, 102.0),
        low=(98.0, 98.0, 98.0),
        close=(100.0, 100.0, 100.0),
        volume=(1e6, 1e6, 1e6),
    )
    market = Market(dates=dates, symbols=("AAA",), bars=(bars,))
    decisions = (
        Decision(1, "AAA", 1.0, (1, OPEN_MIN)),
        Decision(1, "AAA", 1.0, (1, CLOSE_MIN)),
        Decision(2, "AAA", 1.0, (2, OPEN_MIN)),
        Decision(2, "AAA", 1.0, (2, CLOSE_MIN)),
    )
    fills = (
        Fill(1, "AAA", 1, 10, 100.0, 100.0, (), 0.0, "open", (1, OPEN_MIN), ("open",)),
        Fill(2, "AAA", 1, 10, 100.0, 100.0, (), 0.0, "open", (2, OPEN_MIN), ("open",)),
    )
    ledger = tuple(LedgerRow(i, 1000.0, (), 1000.0) for i in range(3))
    base_rec = RunRecord(
        decisions=decisions,
        fills=fills,
        ledger=ledger,
        metrics=Metrics(0.0, 0.0, 0.0, 0.0, 252.0),
        initial_cash=1000.0,
        leverage_allowed=False,
        slippage_bps=0.0,
        dividends=(),
        interest=(),
    )
    calls = 0

    def backtest(m: Market) -> RunRecord:
        nonlocal calls
        calls += 1
        if calls == 1:
            flipped = tuple(
                dataclasses.replace(d, weight=0.0) if d.exec_time[1] == OPEN_MIN else d
                for d in base_rec.decisions
            )
            return dataclasses.replace(base_rec, decisions=flipped)
        if calls == 3:
            raise RuntimeError("later tau failure")
        return base_rec

    tally = _samebar(backtest, market, canonical(base_rec), 1, random.Random(0))
    res = tally.result("F-samebar")
    assert res.verdict == "FAIL"
    assert res.detected == 1
    assert res.live == 1
    assert res.errors == 1
    assert res.samples == 1  # one draw is one sample, even when it hits and raises
    assert res.first_bar in (1, 2)
    assert "RuntimeError" in res.detail


def test_samebar_looks_for_withheld_stops_where_no_stop_filled() -> None:
    """A leak can veto a fill. The baseline's one stop is a gap exit, which reads no close;
    the vetoed stop sits on a bar that carries a position but no stop fill."""
    n = 12
    px = [100.0] * n
    opens, lows, closes, highs = px.copy(), [99.0] * n, px.copy(), [101.0] * n
    opens[4], lows[4], closes[4], highs[4] = 90.0, 89.0, 90.0, 91.0  # gaps through the stop
    for t in range(5, n):
        opens[t], lows[t], closes[t], highs[t] = 90.0, 89.5, 90.0, 90.5
    lows[8] = 80.0  # touches the stop, recovers by the close: vetoed
    bars = Bars(tuple(opens), tuple(highs), tuple(lows), tuple(closes), (1e6,) * n)
    market = Market(dates=fixture_gbm().dates[:n], symbols=("AAA",), bars=(bars,))
    market.validate()

    @dataclasses.dataclass(frozen=True)
    class HoldHalf:
        name: str = "hold_half"

        def prepare(self, adj_close: object, cfg: ExecutionConfig) -> None:
            return None

        def decide(self, state: object, t: int, symbols: tuple[str, ...]) -> dict[str, float]:
            return {"AAA": 0.5}

    bt = make_backtest(HoldHalf(), ExecutionConfig(stop_pct=0.03, stop_trigger="close_confirmed"))
    base = bt(market)
    assert [f.bar for f in base.fills if f.rule == "stop"] == [4]
    # A baseline-stop bar shows nothing: perturbing only bar 4 leaves its gap exit in place.
    gap_only = bt(market.with_values({("bar", "AAA", "close", 4): 90.7}))
    assert [f for f in gap_only.fills if f.bar == 4] == [f for f in base.fills if f.bar == 4]
    res = _by_name(run_probes(bt, market, base, r=64, seed=0))["F-samebar"]
    assert res.verdict == "FAIL" and res.first_bar == 8, res.detail


def test_samebar_c_is_live_only_when_there_is_a_fill_to_compare() -> None:
    """An equity mark that moves with the close says nothing about stop or close fills."""
    market = fixture_gbm()
    bt = make_backtest(ZMeanReversion(), ExecutionConfig())  # open fills only
    res = _by_name(run_probes(bt, market, bt(market), r=8, seed=0))["F-samebar"]
    assert res.verdict == "PASS" and res.live > 0
    assert "c " not in res.detail, res.detail
