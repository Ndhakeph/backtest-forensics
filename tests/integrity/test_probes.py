"""Probe building blocks: canonical records, projections, perturbations, single probes."""

from __future__ import annotations

import dataclasses
import math
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from btforensics.data import FIELDS, OPEN_MIN, Bars, Market
from btforensics.engine import ExecutionConfig, RunRecord, ZMeanReversion, make_backtest
from btforensics.engine.fixtures import fixture_gbm, fixture_rate, fixture_split
from btforensics.integrity.probes import (
    MODES,
    ProbeResult,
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
